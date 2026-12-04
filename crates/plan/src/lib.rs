//! Plans expert placement across memory tiers and exports it to engines.
//!
//! A [`Plan`] pins experts in the fast tier for the whole run and is scored
//! with the simulator's timed replay of a static policy under the plan's
//! [`Semantics`]. Under bypass, the default, every other expert stays in
//! the slow tier and is computed there, as llama.cpp does for the experts
//! it keeps on the CPU: decode time is the dense reads plus, per step, the
//! pinned experts read from the fast tier and the others computed in the
//! slow tier. Under fetch, as hotset's runtime runs a plan, every other
//! expert is copied into the fast tier when requested, so a slow tier
//! without a compute speed, such as an SSD, can be planned for.
//!
//! Under either model a pinned expert saves time in proportion to the steps
//! that request it, so both planners rank by requests on the training
//! trace:
//!
//! - [`Planner::Greedy`] pins single experts, most requested first, while
//!   they fit the budget.
//! - [`Planner::Layers`] pins whole layers, as llama.cpp places a block's
//!   expert tensors together, and picks the set of layers with the most
//!   requested bytes that fits the budget, exactly.
//!
//! [`evolve`] searches the other kind of plan: a fast tier that caches
//! experts under decayed LFU with selective admission, with a slot count
//! per layer. Only a runtime that moves experts can run such a plan.

mod evolve;
mod export;

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::str::FromStr;

use hotset_hw::Profile;
use hotset_model::ModelLayout;
use hotset_sim::{Policy, Pool, Replay, Scope, Semantics, Tiers, UnknownName};
use hotset_trace::Trace;
use serde::{Deserialize, Serialize};

pub use evolve::{Evolution, Outcome, evolve};
pub use export::{PinEntry, llama_cpp, pin_list};

/// Why a plan could not be made or exported.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    /// The simulator refused the inputs.
    #[error(transparent)]
    Sim(#[from] hotset_sim::Error),
    /// A trace does not match the model.
    #[error(transparent)]
    Trace(#[from] hotset_trace::Error),
    /// A trace cannot score a plan.
    #[error("the {0} trace has no decode tokens to time")]
    NoTokens(&'static str),
    /// The plan was made for another model.
    #[error("the plan was made for model {plan}, this model is {model}")]
    Model {
        /// Fingerprint in the plan.
        plan: String,
        /// Fingerprint of the given model.
        model: String,
    },
    /// The plan file is of another format or its pins do not fit the model.
    #[error("invalid plan: {0}")]
    Invalid(String),
    /// The engine cannot express the plan.
    #[error("cannot export: {0}")]
    Export(String),
    /// A plan or trace file could not be read.
    #[error("reading {}: {source}", path.display())]
    File {
        /// The file.
        path: PathBuf,
        /// I/O, JSON or trace format error.
        source: Box<dyn std::error::Error + Send + Sync>,
    },
    /// Evolution judges promotion on a holdout trace.
    #[error("evolution needs a holdout trace to judge the child against its parent")]
    NoHoldout,
}

impl Error {
    /// Wraps an error reading `path`.
    fn file<E: Into<Box<dyn std::error::Error + Send + Sync>>>(path: &Path) -> impl Fn(E) -> Self {
        |source| Self::File {
            path: path.to_owned(),
            source: source.into(),
        }
    }
}

/// How experts are chosen for the fast tier.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Planner {
    /// Single experts, most requested first.
    Greedy,
    /// Whole layers, the most requested bytes that fit.
    Layers,
    /// A cache found by evolution.
    Evolved,
}

impl Planner {
    /// The name plan files and the CLI use.
    pub fn name(self) -> &'static str {
        match self {
            Self::Greedy => "greedy",
            Self::Layers => "layers",
            Self::Evolved => "evolved",
        }
    }
}

impl FromStr for Planner {
    type Err = UnknownName;

    fn from_str(name: &str) -> Result<Self, UnknownName> {
        let all = [Self::Greedy, Self::Layers, Self::Evolved];
        UnknownName::find("planner", name, all, Self::name)
    }
}

/// A placement with the inputs it was made from and its predicted speed.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Plan {
    /// Plan file format version.
    pub format: u32,
    /// 0 for a plan made from traces, parent's plus one for an evolved one.
    pub generation: u32,
    /// File of the plan this one was evolved from.
    pub parent: Option<String>,
    /// Planner that chose the pins.
    pub planner: Planner,
    /// Fingerprint of the model.
    pub model: String,
    /// Fingerprint of the hardware profile.
    pub hardware: String,
    /// Tier the pinned experts live in.
    pub fast: String,
    /// Tier every other expert lives in.
    pub slow: String,
    /// Expert bytes the fast tier may hold.
    pub budget: u64,
    /// How the plan was scored; absent in the file for bypass, so files
    /// from before fetch planning still read.
    #[serde(default = "bypass", skip_serializing_if = "is_bypass")]
    pub semantics: Semantics,
    /// Hashes of the traces the plan was made and checked on.
    pub traces: Traces,
    /// Pinned experts as `[block, expert]`, sorted; empty with a cache.
    pub pinned: Vec<(u32, u16)>,
    /// When set, the fast tier caches experts instead of pinning them.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache: Option<Cache>,
    /// Predicted speed of the plan and of the llama.cpp baseline.
    pub fitness: Fitness,
}

fn bypass() -> Semantics {
    Semantics::Bypass
}

#[expect(
    clippy::trivially_copy_pass_by_ref,
    reason = "serde passes a reference"
)]
fn is_bypass(s: &Semantics) -> bool {
    *s == Semantics::Bypass
}

/// A fast tier that caches experts under decayed LFU, one pool per layer.
///
/// Under bypass a miss is computed in the slow tier and replaces the least
/// valuable cached expert of its layer only if its decayed request count is
/// at least `admit` times that expert's; under fetch every miss is copied in.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Cache {
    /// Half-life of the request counts in decode micro-batches.
    pub half_life: f64,
    /// Admission ratio, at least 0.
    pub admit: f64,
    /// Experts each MoE layer may cache, in model order.
    pub slots: Vec<u32>,
}

/// Hashes of the trace files behind a plan.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Traces {
    /// Trace the pins were chosen on.
    pub train: String,
    /// Trace the plan was scored on but not chosen on.
    pub holdout: Option<String>,
}

impl Traces {
    /// The hash a plan records for a trace file with these bytes.
    pub fn hash(file: &[u8]) -> String {
        blake3::hash(file).to_hex()[..16].to_owned()
    }

    /// The `.hst` trace at `path` and the hash a plan records for it.
    pub fn read(path: &Path) -> Result<(Trace, String), Error> {
        let raw = std::fs::read(path).map_err(Error::file(path))?;
        let trace = hotset_trace::hst::read_bytes(&raw).map_err(Error::file(path))?;
        Ok((trace, Self::hash(&raw)))
    }
}

/// Predicted speeds of a plan and of the `--n-cpu-moe` baseline.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Fitness {
    /// The plan on the training trace.
    pub train: Score,
    /// The plan on the holdout trace.
    pub holdout: Option<Score>,
    /// The fewest leading blocks llama.cpp's `--n-cpu-moe` must keep on the
    /// slow tier to fit the budget.
    pub baseline: Baseline,
}

/// llama.cpp's `--n-cpu-moe N` scored like a plan, under the plan's
/// semantics: under fetch it is those blocks' experts fetched, not computed.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Baseline {
    /// The `N`: blocks 0 to N-1 keep their experts on the slow tier.
    pub n_cpu_moe: u32,
    /// On the training trace.
    pub train: Score,
    /// On the holdout trace.
    pub holdout: Option<Score>,
}

/// Predicted decode speed of a placement on one trace.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Score {
    /// Predicted decode tokens per second.
    pub tokens_per_second: f64,
    /// Share of expert requests served by the fast tier.
    pub hit_rate: f64,
    /// Speed-of-light seconds over predicted seconds.
    pub of_bound: f64,
    /// Predicted speed scaled by the lowest and highest calibration ratio.
    pub band: Option<[f64; 2]>,
}

/// What a plan is made from.
#[derive(Debug, Clone, Copy)]
pub struct Inputs<'a> {
    /// The model; trace layer `l` is `model.moe_layers[l]`.
    pub model: &'a ModelLayout,
    /// Hardware profile with its calibration runs.
    pub profile: &'a Profile,
    /// Fast and slow tier of `profile`.
    pub tiers: Tiers<'a>,
    /// Expert bytes the fast tier may hold.
    pub budget: u64,
    /// How a request for an expert outside the fast tier is served.
    pub semantics: Semantics,
    /// Trace the pins are chosen on.
    pub train: &'a Trace,
    /// Trace the plan is only scored on.
    pub holdout: Option<&'a Trace>,
}

/// Plan format written by this version.
pub const FORMAT: u32 = 1;

/// Chooses pins on the training trace and scores them, and the baseline,
/// on both traces. `traces` are the hashes recorded in the plan.
pub fn plan(planner: Planner, input: &Inputs<'_>, traces: Traces) -> Result<Plan, Error> {
    let model = input.model;
    if planner == Planner::Evolved {
        return Err(Error::Invalid(
            "evolved plans come from `evolve`, starting at a parent plan".into(),
        ));
    }
    let (requests, train_bound) = survey(input, input.train, "training")?;
    let holdout_bound = input
        .holdout
        .map(|t| survey(input, t, "holdout").map(|(_, b)| b))
        .transpose()?;
    let pins = if planner == Planner::Greedy {
        greedy(model, &requests, input.budget)
    } else {
        layers(model, &requests, input.budget)
    };
    let mut pinned: Vec<(u32, u16)> = pins
        .iter()
        .zip(&model.moe_layers)
        .flat_map(|(set, l)| set.iter().map(|&e| (l.block, e)))
        .collect();
    pinned.sort_unstable();
    let fitness = fitness(input, (train_bound, holdout_bound), &Placement::Pins(pins))?;
    Ok(Plan {
        format: FORMAT,
        generation: 0,
        parent: None,
        planner,
        model: model.fingerprint.to_string(),
        hardware: input.profile.fingerprint(),
        fast: input.tiers.fast.name.clone(),
        slow: input.tiers.slow.name.clone(),
        budget: input.budget,
        semantics: input.semantics,
        traces,
        pinned,
        cache: None,
        fitness,
    })
}

impl Cache {
    /// Bytes the cache's slots take on the fast tier for `model`.
    pub fn bytes(&self, model: &ModelLayout) -> u64 {
        model
            .moe_layers
            .iter()
            .zip(&self.slots)
            .map(|(l, &s)| u64::from(s) * l.expert_bytes())
            .sum()
    }
}

impl Plan {
    /// The plan in the JSON file at `path`.
    pub fn read(path: &Path) -> Result<Self, Error> {
        let text = std::fs::read_to_string(path).map_err(Error::file(path))?;
        serde_json::from_str(&text).map_err(Error::file(path))
    }

    /// What the plan keeps on the fast tier of `model`, checked against it.
    pub fn placement(&self, model: &ModelLayout) -> Result<Placement<'_>, Error> {
        Ok(match self.cache(model)? {
            Some(c) => Placement::Cache(c),
            None => Placement::Pins(self.pins(model)?),
        })
    }

    /// The plan's cache, checked against `model`; `None` for a pin plan.
    pub fn cache(&self, model: &ModelLayout) -> Result<Option<&Cache>, Error> {
        self.check_header(model)?;
        let Some(cache) = &self.cache else {
            return Ok(None);
        };
        if !self.pinned.is_empty() {
            return Err(Error::Invalid("a plan with a cache pins nothing".into()));
        }
        if cache.slots.len() != model.moe_layers.len() {
            return Err(Error::Invalid(format!(
                "the cache has slots for {} layers, the model has {} MoE layers",
                cache.slots.len(),
                model.moe_layers.len()
            )));
        }
        if let Some((l, s)) = model
            .moe_layers
            .iter()
            .zip(&cache.slots)
            .find(|&(l, &s)| s > l.n_experts)
        {
            return Err(Error::Invalid(format!(
                "block {} caches {s} of {} experts",
                l.block, l.n_experts
            )));
        }
        let used = cache.bytes(model);
        if used > self.budget {
            return Err(Error::Invalid(format!(
                "the cache needs {used} bytes, the budget is {}",
                self.budget
            )));
        }
        Ok(Some(cache))
    }

    /// The pinned experts per MoE layer of `model`, checked against it.
    ///
    /// A cache plan has no pins and is refused, so no caller mistakes it
    /// for a plan that keeps every expert on the slow tier.
    pub fn pins(&self, model: &ModelLayout) -> Result<Vec<Vec<u16>>, Error> {
        self.check_header(model)?;
        if self.cache.is_some() {
            return Err(Error::Invalid(
                "the plan caches experts; only a runtime that moves experts can run it".into(),
            ));
        }
        let mut pins = vec![Vec::new(); model.moe_layers.len()];
        for &(block, e) in &self.pinned {
            let l = model
                .moe_layers
                .iter()
                .position(|l| l.block == block)
                .ok_or_else(|| Error::Invalid(format!("block {block} has no experts")))?;
            if u32::from(e) >= model.moe_layers[l].n_experts {
                return Err(Error::Invalid(format!("block {block} has no expert {e}")));
            }
            pins[l].push(e);
        }
        for (set, l) in pins.iter_mut().zip(&model.moe_layers) {
            set.sort_unstable();
            if set.windows(2).any(|w| w[0] == w[1]) {
                return Err(Error::Invalid(format!(
                    "block {} pins an expert twice",
                    l.block
                )));
            }
        }
        Ok(pins)
    }

    fn check_header(&self, model: &ModelLayout) -> Result<(), Error> {
        if self.format != FORMAT {
            return Err(Error::Invalid(format!(
                "format {} is not supported, this version reads format {FORMAT}",
                self.format
            )));
        }
        let fingerprint = model.fingerprint.to_string();
        if self.model != fingerprint {
            return Err(Error::Model {
                plan: self.model.clone(),
                model: fingerprint,
            });
        }
        Ok(())
    }
}

/// Requests per layer and expert of `trace`, checked against the model, and
/// the speed-of-light seconds for the budget.
fn survey(
    input: &Inputs<'_>,
    trace: &Trace,
    name: &'static str,
) -> Result<(Vec<Vec<u64>>, f64), Error> {
    trace.check_model(input.model)?;
    // shortcut: with several expert sizes the bound assumes Scope::Global's
    // budget split; search the split once such models are planned.
    let replay = Replay::new(trace, Scope::Global.pools(input.model, input.budget))?;
    if replay.tokens() == 0 {
        return Err(Error::NoTokens(name));
    }
    Ok((replay.requests(), replay.bound(input.model, &input.tiers)?))
}

/// What the fast tier holds under a plan.
#[derive(Debug, Clone, PartialEq)]
pub enum Placement<'a> {
    /// The same experts per layer throughout.
    Pins(Vec<Vec<u16>>),
    /// Experts cached per layer.
    Cache(&'a Cache),
}

impl Placement<'_> {
    /// Slots per MoE layer.
    pub fn slots(&self) -> Vec<usize> {
        match self {
            Placement::Pins(pins) => pins.iter().map(Vec::len).collect(),
            Placement::Cache(c) => c.slots.iter().map(|&s| s as usize).collect(),
        }
    }

    /// One pool per layer, sized for this placement.
    fn pools(&self) -> Vec<Pool> {
        layer_pools(&self.slots())
    }

    /// The policy that fills the slots.
    pub fn policy(&self) -> Policy<'_> {
        match self {
            Placement::Pins(pins) => Policy::Static(pins),
            Placement::Cache(c) => Policy::DecayedLfu {
                half_life: c.half_life,
                admit: c.admit,
            },
        }
    }
}

/// One pool per trace layer with `slots[l]` slots.
fn layer_pools(slots: &[usize]) -> Vec<Pool> {
    slots
        .iter()
        .enumerate()
        .map(|(l, &slots)| Pool {
            layers: vec![l],
            slots,
        })
        .collect()
}

/// `placement` and the `--n-cpu-moe` baseline scored on both traces, whose
/// bounds are `bounds`.
fn fitness(
    input: &Inputs<'_>,
    bounds: (f64, Option<f64>),
    placement: &Placement<'_>,
) -> Result<Fitness, Error> {
    let both = |p: &Placement<'_>| -> Result<(Score, Option<Score>), Error> {
        Ok((
            score(input, input.train, bounds.0, p)?,
            input
                .holdout
                .zip(bounds.1)
                .map(|(t, b)| score(input, t, b, p))
                .transpose()?,
        ))
    };
    let model = input.model;
    let (train, holdout) = both(placement)?;
    let n = n_cpu_moe(model, input.budget);
    let pins = whole(model, |l| model.moe_layers[l].block >= n);
    let (base_train, base_holdout) = both(&Placement::Pins(pins))?;
    Ok(Fitness {
        train,
        holdout,
        baseline: Baseline {
            n_cpu_moe: n,
            train: base_train,
            holdout: base_holdout,
        },
    })
}

/// Timed replay of `placement` on `trace` under the input's semantics,
/// next to the trace's `bound`.
fn score(
    input: &Inputs<'_>,
    trace: &Trace,
    bound: f64,
    placement: &Placement<'_>,
) -> Result<Score, Error> {
    let model = input.model;
    let replay = Replay::new(trace, placement.pools())?;
    let policy = placement.policy();
    let timing = replay.timed(policy, input.semantics, model, &input.tiers)?;
    let counts = replay.run(policy, input.semantics)?;
    let (hits, requests) = counts
        .iter()
        .fold((0, 0), |(h, r), c| (h + c.hits, r + c.requests));
    let tps = timing.tokens_per_second();
    #[expect(clippy::cast_precision_loss, reason = "a share")]
    let hit_rate = if requests == 0 {
        0.0
    } else {
        hits as f64 / requests as f64
    };
    Ok(Score {
        tokens_per_second: tps,
        hit_rate,
        of_bound: bound / timing.seconds,
        band: input
            .profile
            .efficiency()
            .map(|e| [tps * e.low, tps * e.high]),
    })
}

/// Single experts by requests, most first, while they fit; experts never
/// requested are left out.
fn greedy(model: &ModelLayout, requests: &[Vec<u64>], budget: u64) -> Vec<Vec<u16>> {
    let mut order: Vec<(usize, u16)> = requests
        .iter()
        .enumerate()
        .flat_map(|(l, r)| {
            (0..r.len()).map(move |e| (l, u16::try_from(e).expect("expert ids are u16")))
        })
        .filter(|&(l, e)| requests[l][usize::from(e)] > 0)
        .collect();
    // Stable, so ties go to the lower layer and expert.
    order.sort_by_key(|&(l, e)| std::cmp::Reverse(requests[l][usize::from(e)]));
    let mut left = budget;
    let mut pins = vec![Vec::new(); requests.len()];
    for (l, e) in order {
        let bytes = model.moe_layers[l].expert_bytes();
        if bytes <= left {
            left -= bytes;
            pins[l].push(e);
        }
    }
    for set in &mut pins {
        set.sort_unstable();
    }
    pins
}

/// The layers with the most requested bytes whose experts fit the budget.
fn layers(model: &ModelLayout, requests: &[Vec<u64>], budget: u64) -> Vec<Vec<u16>> {
    // Layers of one bank size are interchangeable but for their value, so
    // the best choice takes the k most valuable of each size.
    let mut sizes: BTreeMap<u64, Vec<(u128, usize)>> = BTreeMap::new();
    for (l, (layer, r)) in model.moe_layers.iter().zip(requests).enumerate() {
        let value = u128::from(r.iter().sum::<u64>()) * u128::from(layer.expert_bytes());
        sizes.entry(bank(model, l)).or_default().push((value, l));
    }
    let mut sizes: Vec<(u64, Vec<(u128, usize)>)> = sizes.into_iter().collect();
    for (_, members) in &mut sizes {
        members.sort_by_key(|&(v, l)| (std::cmp::Reverse(v), l));
    }
    let (_, take) = best(&sizes, budget);
    let mut chosen = vec![false; model.moe_layers.len()];
    for ((_, members), k) in sizes.iter().zip(take) {
        for &(_, l) in &members[..k] {
            chosen[l] = true;
        }
    }
    whole(model, |l| chosen[l])
}

/// Most value from taking the first `k` layers of each size within
/// `budget`, and those `k`; the fewest layers on ties.
// shortcut: tries every count per size, (layers per size + 1) to the power
// of sizes; fine for the one to three sizes of current models, switch to a
// dynamic program over bytes if a model has many.
fn best(sizes: &[(u64, Vec<(u128, usize)>)], budget: u64) -> (u128, Vec<usize>) {
    let Some(((bytes, members), rest)) = sizes.split_first() else {
        return (0, Vec::new());
    };
    let mut top: Option<(u128, Vec<usize>)> = None;
    let mut value = 0;
    for k in 0..=members.len() {
        if k > 0 {
            value += members[k - 1].0;
        }
        let Some(used) = bytes.checked_mul(k as u64).filter(|&u| u <= budget) else {
            break;
        };
        let (v, mut ks) = best(rest, budget - used);
        if top.as_ref().is_none_or(|(t, _)| value + v > *t) {
            ks.insert(0, k);
            top = Some((value + v, ks));
        }
    }
    top.expect("taking no layer always fits")
}

/// Bytes of all experts of trace layer `l`.
fn bank(model: &ModelLayout, l: usize) -> u64 {
    let layer = &model.moe_layers[l];
    u64::from(layer.n_experts) * layer.expert_bytes()
}

/// Every expert of the layers `pick` selects.
fn whole(model: &ModelLayout, pick: impl Fn(usize) -> bool) -> Vec<Vec<u16>> {
    model
        .moe_layers
        .iter()
        .enumerate()
        .map(|(l, layer)| {
            if pick(l) {
                (0..layer.n_experts)
                    .map(|e| u16::try_from(e).expect("expert ids are u16"))
                    .collect()
            } else {
                Vec::new()
            }
        })
        .collect()
}

/// The smallest `N` for which the experts of blocks `N..` fit the budget;
/// `N` = all blocks keeps every expert on the slow tier and always fits.
fn n_cpu_moe(model: &ModelLayout, budget: u64) -> u32 {
    (0..model.n_blocks)
        .find(|&n| {
            let bytes: u64 = (0..model.moe_layers.len())
                .filter(|&l| model.moe_layers[l].block >= n)
                .map(|l| bank(model, l))
                .sum();
            bytes <= budget
        })
        .unwrap_or(model.n_blocks)
}
