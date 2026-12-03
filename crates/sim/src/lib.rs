//! Replays routing traces against cache policies and computes bounds.
//!
//! Counting mode: a trace's decode micro-batches are replayed against a fast
//! tier of fixed capacity, and every expert request is counted as a hit or a
//! miss. Each layer of a micro-batch is one step that needs the union of the
//! experts its tokens selected; prefill is not replayed. The fast tier is
//! split into [`Pool`]s of equally sized experts, so a byte budget is a slot
//! count and Belady MIN is the exact optimum.
//!
//! Two miss semantics follow moe-speed-of-light's simulator:
//! [`Semantics::Fetch`] copies every miss into the fast tier,
//! [`Semantics::Bypass`] computes a miss where it lives and admits it only
//! by choice.

mod compare;
mod replay;
mod timed;

use std::collections::BTreeMap;
use std::ops::Range;
use std::str::FromStr;
use std::sync::Arc;

use hotset_model::ModelLayout;
use hotset_trace::{Phase, Trace};
use serde::{Deserialize, Serialize};

pub use compare::{Comparison, Hardware, Row, Settings, compare};
use replay::{Engine, IdCounts, Rule, StepCounts, Steps, replay};
pub use timed::{Tiers, Timing};

/// Why a replay could not be set up.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    /// The pools do not fit the trace.
    #[error("invalid pools: {0}")]
    Pools(String),
    /// A static pin set does not fit the pools.
    #[error("invalid pins: {0}")]
    Pins(String),
    /// The hardware cannot run the replay as asked.
    #[error("invalid hardware: {0}")]
    Hardware(String),
    /// A policy parameter is out of range.
    #[error("invalid policy: {0}")]
    Policy(String),
    /// A timed replay needs decode tokens and the trace has none.
    #[error("the trace has no decode tokens to time")]
    NoTokens,
}

/// What happens to an expert that is not resident when requested.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Semantics {
    /// The expert is copied into the fast tier and always admitted.
    Fetch,
    /// The expert is computed where it lives; admission is optional.
    Bypass,
}

impl Semantics {
    /// The name plan files and the CLI use.
    pub fn name(self) -> &'static str {
        match self {
            Self::Fetch => "fetch",
            Self::Bypass => "bypass",
        }
    }
}

impl FromStr for Semantics {
    type Err = UnknownName;

    fn from_str(name: &str) -> Result<Self, UnknownName> {
        UnknownName::find("semantics", name, [Self::Fetch, Self::Bypass], Self::name)
    }
}

/// A name that is none of the values of an enum.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("{kind} must be one of {expected}, not `{name}`")]
pub struct UnknownName {
    /// What was named.
    pub kind: &'static str,
    /// The name given.
    pub name: String,
    /// The valid names.
    pub expected: String,
}

impl UnknownName {
    /// The value of `values` called `name`.
    pub fn find<T: Copy, const N: usize>(
        kind: &'static str,
        name: &str,
        values: [T; N],
        name_of: fn(T) -> &'static str,
    ) -> Result<T, Self> {
        values
            .into_iter()
            .find(|&v| name_of(v) == name)
            .ok_or_else(|| Self {
                kind,
                name: name.to_owned(),
                expected: values.map(|v| format!("`{}`", name_of(v))).join(", "),
            })
    }
}

/// Which expert to evict, or which experts to keep.
#[derive(Debug, Clone, Copy)]
pub enum Policy<'a> {
    /// Least recently used.
    Lru,
    /// Least frequently used since the start, ties to least recent.
    Lfu,
    /// Lowest exponentially decayed request count, ties to least recent.
    DecayedLfu {
        /// Half-life in decode micro-batches.
        half_life: f64,
        /// Under bypass, a miss replaces the victim only if its decayed
        /// count is at least `admit` times the victim's; 0 admits every
        /// miss. Fetch always admits.
        admit: f64,
    },
    /// Belady MIN: the expert needed furthest in the future; under bypass
    /// also declines admissions that cannot pay off. The optimum.
    Min,
    /// A fixed resident set per trace layer, loaded before the first step
    /// at no cost; nothing is ever admitted, so misses pass through under
    /// either semantics. It can beat MIN under bypass by at most one hit per
    /// pin, and MIN under fetch by any margin.
    Static(&'a [Vec<u16>]),
}

impl Policy<'_> {
    /// The engine rule for a pool whose micro-batches are `steps` steps.
    fn rule(self, steps: usize) -> Result<Rule, Error> {
        Ok(match self {
            Policy::Lru => Rule::Lru,
            Policy::Lfu => Rule::Lfu,
            Policy::DecayedLfu { half_life, admit } => {
                if !(half_life.is_finite() && half_life > 0.0) {
                    return Err(Error::Policy(format!(
                        "decayed LFU half-life must be a positive number of micro-batches, not {half_life}"
                    )));
                }
                if !(admit.is_finite() && admit >= 0.0) {
                    return Err(Error::Policy(format!(
                        "decayed LFU admission ratio must be a finite number >= 0, not {admit}"
                    )));
                }
                #[expect(clippy::cast_precision_loss, reason = "a layer count")]
                Rule::DecayedLfu {
                    half_life: half_life * steps as f64,
                    admit: admit.ln(),
                }
            }
            Policy::Min => Rule::Min,
            Policy::Static(_) => {
                return Err(Error::Policy(
                    "a static pin set admits nothing and is not a cache".into(),
                ));
            }
        })
    }
}

/// The cache of one layer, served one step at a time by the engine that
/// counting mode replays, so a runtime makes the simulator's decisions.
pub struct Cache(Engine);

impl Cache {
    /// A cache of `slots` experts with ids `0..experts`, one step per
    /// micro-batch. MIN needs future requests and is refused, as is `Static`.
    pub fn new(
        experts: usize,
        slots: usize,
        policy: Policy<'_>,
        semantics: Semantics,
    ) -> Result<Self, Error> {
        if matches!(policy, Policy::Min) {
            return Err(Error::Policy(
                "MIN needs future requests and cannot run online".into(),
            ));
        }
        Ok(Self(Engine::new(
            experts,
            slots,
            policy.rule(1)?,
            semantics,
        )))
    }

    /// Serves one step of distinct ids and returns those that were not
    /// resident, in request order.
    ///
    /// # Panics
    ///
    /// If an id is not below the cache's `experts` or appears twice.
    pub fn step(&mut self, ids: &[u32]) -> &[u32] {
        self.0.step(ids, &[]);
        &self.0.missed
    }

    /// The last step's admissions, each with the id it evicted.
    pub fn admitted(&self) -> &[(u32, Option<u32>)] {
        &self.0.admitted
    }
}

/// Token ranges of `trace`'s decode micro-batches: consecutive decode
/// tokens with the same micro-batch, each one forward pass.
fn decode_micro_batches(trace: &Trace) -> Vec<Range<usize>> {
    let t = &trace.tokens;
    let mut out = Vec::new();
    let mut start = 0;
    while start < t.len() {
        let mut end = start + 1;
        while end < t.len() && t.ubatch[end] == t.ubatch[start] && t.phase[end] == t.phase[start] {
            end += 1;
        }
        if t.phase[start] == Phase::Decode {
            out.push(start..end);
        }
        start = end;
    }
    out
}

/// How the fast tier is divided between layers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Scope {
    /// Each layer gets an equal share of the budget.
    Layer,
    /// One pool per expert size class, shared by its layers.
    Global,
}

impl FromStr for Scope {
    type Err = UnknownName;

    fn from_str(name: &str) -> Result<Self, UnknownName> {
        UnknownName::find("scope", name, [Self::Layer, Self::Global], Self::name)
    }
}

impl Scope {
    /// The name the CLI uses.
    pub fn name(self) -> &'static str {
        match self {
            Self::Layer => "layer",
            Self::Global => "global",
        }
    }

    /// Splits `budget` bytes into pools for `model`'s MoE layers.
    ///
    /// Global pools share the budget in proportion to the bytes of all
    /// experts in each size class.
    pub fn pools(self, model: &ModelLayout, budget: u64) -> Vec<Pool> {
        let layers = &model.moe_layers;
        match self {
            Scope::Layer => {
                let share = budget / layers.len().max(1) as u64;
                layers
                    .iter()
                    .enumerate()
                    .map(|(i, l)| Pool {
                        layers: vec![i],
                        slots: slots(share, l.expert_bytes(), l.n_experts.into()),
                    })
                    .collect()
            }
            Scope::Global => {
                let mut classes: BTreeMap<u64, Vec<usize>> = BTreeMap::new();
                for (i, l) in layers.iter().enumerate() {
                    classes.entry(l.expert_bytes()).or_default().push(i);
                }
                let total = u128::from(model.expert_bytes()).max(1);
                classes
                    .into_iter()
                    .map(|(bytes, members)| {
                        let experts: u64 = members
                            .iter()
                            .map(|&i| u64::from(layers[i].n_experts))
                            .sum();
                        let share =
                            u128::from(budget) * u128::from(bytes) * u128::from(experts) / total;
                        Pool {
                            slots: slots(u64::try_from(share).unwrap_or(u64::MAX), bytes, experts),
                            layers: members,
                        }
                    })
                    .collect()
            }
        }
    }
}

/// Whole experts of `bytes` each that fit into `budget`, at most `experts`.
fn slots(budget: u64, bytes: u64, experts: u64) -> usize {
    let n = budget.checked_div(bytes).unwrap_or(experts).min(experts);
    usize::try_from(n).unwrap_or(usize::MAX)
}

/// Fast-tier slots shared by a set of layers whose experts have one size.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Pool {
    /// Trace layer indices.
    pub layers: Vec<usize>,
    /// Number of experts the pool holds.
    pub slots: usize,
}

/// Request counts of one trace layer.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct LayerCounts {
    /// Expert requests over all steps.
    pub requests: u64,
    /// Requests that found the expert resident.
    pub hits: u64,
    /// Experts copied into the fast tier.
    pub admissions: u64,
}

impl LayerCounts {
    /// Requests that did not find the expert resident.
    pub fn misses(&self) -> u64 {
        self.requests - self.hits
    }
}

/// A trace's decode steps prepared for replay against one set of pools.
#[derive(Debug, Clone)]
pub struct Replay {
    /// Steps are shared, so clones for parallel resizing copy only pools.
    pools: Vec<(Pool, Arc<Steps>)>,
    /// Experts per trace layer.
    experts: Vec<usize>,
    /// Decode micro-batches, each one forward pass.
    micro_batches: usize,
    /// Decode tokens in those micro-batches.
    tokens: u64,
}

impl Replay {
    /// Builds the request steps of `trace` for each pool.
    ///
    /// Consecutive decode tokens with the same micro-batch form one step per
    /// layer. Every trace layer must be in exactly one pool.
    // shortcut: all steps are held in memory (4 bytes per request); replay
    // chunk by chunk once traces outgrow RAM.
    pub fn new(trace: &Trace, pools: Vec<Pool>) -> Result<Self, Error> {
        let experts: Vec<usize> = trace
            .meta
            .layers
            .iter()
            .map(|l| l.experts as usize)
            .collect();
        let mut owner = vec![None; experts.len()];
        for (p, pool) in pools.iter().enumerate() {
            for &l in &pool.layers {
                let slot = owner.get_mut(l).ok_or_else(|| {
                    Error::Pools(format!(
                        "layer {l} is not in the trace ({} layers)",
                        experts.len()
                    ))
                })?;
                if slot.replace(p).is_some() {
                    return Err(Error::Pools(format!("layer {l} is in two pools")));
                }
            }
        }
        if let Some(l) = owner.iter().position(Option::is_none) {
            return Err(Error::Pools(format!("layer {l} is in no pool")));
        }

        let micro_batches = decode_micro_batches(trace);
        let tokens = micro_batches.iter().map(|m| m.len() as u64).sum();
        let pools = pools
            .into_iter()
            .map(|pool| {
                let bases = bases(&pool, &experts);
                let universe = pool.layers.iter().map(|&l| experts[l]).sum();
                let mut steps = Steps::new(universe);
                // Step that last requested each id, to form unions.
                let mut seen = vec![usize::MAX; universe];
                for tokens in &micro_batches {
                    for (&l, &base) in pool.layers.iter().zip(&bases) {
                        let step = steps.offsets.len();
                        for token in tokens.clone() {
                            for &e in trace.experts(l, token) {
                                let id = base + usize::from(e);
                                if std::mem::replace(&mut seen[id], step) != step {
                                    steps.ids.push(u32::try_from(id).expect("pool ids fit u32"));
                                }
                            }
                        }
                        steps.end_step();
                    }
                }
                (pool, Arc::new(steps))
            })
            .collect();
        Ok(Self {
            pools,
            experts,
            micro_batches: micro_batches.len(),
            tokens,
        })
    }

    /// The request steps of pool `pool`, one per decode micro-batch and
    /// pool layer in that order, each the distinct ids in first-request
    /// order. Ids count the experts of the pool's layers one after another.
    ///
    /// # Panics
    ///
    /// If `pool` is not below the number of pools.
    pub fn steps(&self, pool: usize) -> impl Iterator<Item = &[u32]> {
        self.pools[pool].1.iter()
    }

    /// Sets the slots of each pool, in the order the pools were given, so
    /// one prepared replay serves many budget splits.
    pub fn resize(&mut self, slots: &[usize]) -> Result<(), Error> {
        if slots.len() != self.pools.len() {
            return Err(Error::Pools(format!(
                "{} slot counts for {} pools",
                slots.len(),
                self.pools.len()
            )));
        }
        for ((pool, _), &s) in self.pools.iter_mut().zip(slots) {
            pool.slots = s;
        }
        Ok(())
    }

    /// Replays every pool under `policy` and returns counts per trace layer.
    pub fn run(&self, policy: Policy<'_>, semantics: Semantics) -> Result<Vec<LayerCounts>, Error> {
        let mut out = vec![LayerCounts::default(); self.experts.len()];
        for ((pool, _), (counts, _)) in self.pools.iter().zip(self.replay(policy, semantics)?) {
            let bases = bases(pool, &self.experts);
            for (&l, &base) in pool.layers.iter().zip(&bases) {
                let layer = &mut out[l];
                for c in &counts[base..base + self.experts[l]] {
                    layer.requests += c.requests;
                    layer.hits += c.hits;
                    layer.admissions += c.admissions;
                }
            }
        }
        Ok(out)
    }

    /// Counts per pool-local id and per step of every pool.
    fn replay(&self, policy: Policy<'_>, semantics: Semantics) -> Result<Vec<PoolCounts>, Error> {
        let mut out = Vec::with_capacity(self.pools.len());
        for (pool, steps) in &self.pools {
            out.push(match policy {
                // Pins hit on every request and nothing else is admitted, in
                // any order and under either semantics.
                Policy::Static(sets) => {
                    let bases = bases(pool, &self.experts);
                    let mut pinned = vec![false; steps.universe];
                    for id in self.pins(pool, &bases, steps.universe, sets)? {
                        pinned[id as usize] = true;
                    }
                    let mut counts = vec![IdCounts::default(); steps.universe];
                    let per_step = steps
                        .iter()
                        .map(|step| {
                            let mut misses = 0;
                            for &id in step {
                                let c = &mut counts[id as usize];
                                c.requests += 1;
                                if pinned[id as usize] {
                                    c.hits += 1;
                                } else {
                                    misses += 1;
                                }
                            }
                            StepCounts {
                                requests: u32::try_from(step.len())
                                    .expect("steps request fewer than u32::MAX ids"),
                                misses,
                                admissions: 0,
                            }
                        })
                        .collect();
                    (counts, per_step)
                }
                // Each micro-batch is one step per layer of the pool.
                Policy::Lru | Policy::Lfu | Policy::DecayedLfu { .. } | Policy::Min => replay(
                    steps,
                    pool.slots,
                    policy.rule(pool.layers.len())?,
                    semantics,
                ),
            });
        }
        Ok(out)
    }

    /// Per trace layer, the experts a static policy keeps: each pool's
    /// `slots` most requested experts, ties to the lower layer and id.
    pub fn top_requested(&self) -> Vec<Vec<u16>> {
        let requests = self.requests();
        let mut out = vec![Vec::new(); self.experts.len()];
        for (pool, _) in &self.pools {
            let mut ids: Vec<(usize, usize)> = pool
                .layers
                .iter()
                .flat_map(|&l| (0..self.experts[l]).map(move |e| (l, e)))
                .collect();
            // Stable sort: ties keep pool order, lower layer and id first.
            ids.sort_by_key(|&(l, e)| std::cmp::Reverse(requests[l][e]));
            for (l, e) in ids.into_iter().take(pool.slots) {
                out[l].push(u16::try_from(e).expect("expert ids are u16 in traces"));
            }
        }
        for set in &mut out {
            set.sort_unstable();
        }
        out
    }

    /// Per trace layer and expert, the steps that request it.
    pub fn requests(&self) -> Vec<Vec<u64>> {
        let mut out: Vec<Vec<u64>> = self.experts.iter().map(|&n| vec![0; n]).collect();
        for (pool, steps) in &self.pools {
            let bases = bases(pool, &self.experts);
            for &id in &steps.ids {
                let id = id as usize;
                let j = bases.partition_point(|&b| b <= id) - 1;
                out[pool.layers[j]][id - bases[j]] += 1;
            }
        }
        out
    }

    /// Pool-local ids of the pinned experts of `pool`.
    fn pins(
        &self,
        pool: &Pool,
        bases: &[usize],
        universe: usize,
        sets: &[Vec<u16>],
    ) -> Result<Vec<u32>, Error> {
        if sets.len() != self.experts.len() {
            return Err(Error::Pins(format!(
                "{} pin sets for {} trace layers",
                sets.len(),
                self.experts.len()
            )));
        }
        let mut ids = Vec::new();
        let mut taken = vec![false; universe];
        for (&l, &base) in pool.layers.iter().zip(bases) {
            for &e in &sets[l] {
                if usize::from(e) >= self.experts[l] {
                    return Err(Error::Pins(format!(
                        "layer {l}: expert {e} out of {}",
                        self.experts[l]
                    )));
                }
                let id = base + usize::from(e);
                if std::mem::replace(&mut taken[id], true) {
                    return Err(Error::Pins(format!("layer {l}: expert {e} pinned twice")));
                }
                ids.push(u32::try_from(id).expect("pool ids fit u32"));
            }
        }
        if ids.len() > pool.slots {
            return Err(Error::Pins(format!(
                "{} experts pinned in a pool of {} slots (layers {:?})",
                ids.len(),
                pool.slots,
                pool.layers
            )));
        }
        Ok(ids)
    }
}

/// Counts per pool-local id and per step of one pool.
type PoolCounts = (Vec<IdCounts>, Vec<StepCounts>);

/// First pool-local id of each of `pool`'s layers.
fn bases(pool: &Pool, experts: &[usize]) -> Vec<usize> {
    pool.layers
        .iter()
        .scan(0, |next, &l| {
            let base = *next;
            *next += experts[l];
            Some(base)
        })
        .collect()
}
