//! The counting-mode cache engine for one pool of equally sized experts.

use std::collections::BTreeSet;
use std::f64::consts::LN_2;

use crate::Semantics;

/// Step index for "never requested again".
const NEVER: u32 = u32::MAX;

/// Request steps of one pool: each step is the set of distinct pool-local
/// expert ids that one forward pass needs from one layer.
#[derive(Debug, Clone)]
pub(crate) struct Steps {
    pub(crate) ids: Vec<u32>,
    /// `offsets[t]..offsets[t + 1]` are the requests of step `t`.
    pub(crate) offsets: Vec<usize>,
    pub(crate) universe: usize,
}

impl Steps {
    pub(crate) fn new(universe: usize) -> Self {
        Self {
            ids: Vec::new(),
            offsets: vec![0],
            universe,
        }
    }

    /// Closes the step formed by the ids pushed since the last call.
    pub(crate) fn end_step(&mut self) {
        self.offsets.push(self.ids.len());
    }

    pub(crate) fn iter(&self) -> impl Iterator<Item = &[u32]> {
        self.offsets.windows(2).map(|w| &self.ids[w[0]..w[1]])
    }

    /// For each request, the index of the next step requesting the same id.
    fn next_uses(&self) -> Vec<u32> {
        let mut last = vec![NEVER; self.universe];
        let mut next = vec![NEVER; self.ids.len()];
        for (t, w) in self.offsets.windows(2).enumerate().rev() {
            let t = u32::try_from(t).expect("fewer than u32::MAX steps");
            for p in w[0]..w[1] {
                let id = self.ids[p] as usize;
                next[p] = last[id];
                last[id] = t;
            }
        }
        next
    }
}

/// Eviction rule of one pool.
#[derive(Debug, Clone, Copy)]
pub(crate) enum Rule {
    Lru,
    Lfu,
    DecayedLfu {
        /// Half-life in steps of this pool, finite and positive.
        half_life: f64,
        /// Log of the admission ratio under bypass; -inf admits every miss.
        admit: f64,
    },
    Min,
}

/// Per-id outcome of a replay.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct IdCounts {
    pub(crate) requests: u64,
    pub(crate) hits: u64,
    pub(crate) admissions: u64,
}

/// Outcome of one step of a replay.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct StepCounts {
    pub(crate) requests: u32,
    pub(crate) misses: u32,
    pub(crate) admissions: u32,
}

/// What the eviction order needs to know about each id.
struct Usage {
    stamp: Vec<u32>,
    freq: Vec<u32>,
    score: Vec<f64>,
    scored_at: Vec<u32>,
    next_use: Vec<u32>,
}

impl Usage {
    /// Eviction key of `id` under `rule`, ending in `id`; the smallest key
    /// is evicted first.
    fn key(&self, rule: Rule, id: u32) -> (u64, u32, u32) {
        let i = id as usize;
        let (a, b) = match rule {
            Rule::Lru => (u64::from(self.stamp[i]), 0),
            Rule::Lfu => (u64::from(self.freq[i]), self.stamp[i]),
            // Log of the score scaled back to step 0, so keys of different
            // ages compare without decaying them all each step. It is >= 0
            // (every cached id was requested), so the bits order like it.
            Rule::DecayedLfu { half_life, .. } => {
                let log = self.score[i].ln() + f64::from(self.scored_at[i]) * LN_2 / half_life;
                (log.to_bits(), self.stamp[i])
            }
            Rule::Min => (u64::from(NEVER - self.next_use[i]), 0),
        };
        (a, b, id)
    }
}

/// The cache state of one pool, advanced one step at a time.
///
/// Within a step, hits are served first and every miss is then considered
/// for admission in request order. Experts requested in the current step are
/// not evicted, except by MIN under bypass, whose admission rule (admit only
/// if the new expert is needed before the victim) is optimal there; it
/// considers misses soonest needed first, so nothing it admits is evicted
/// again within the step. Equal keys evict the lowest id.
pub(crate) struct Engine {
    slots: usize,
    rule: Rule,
    resident: Vec<bool>,
    requested: Vec<bool>,
    usage: Usage,
    /// Cached ids ordered by eviction key, and the key each one is filed under.
    cached: BTreeSet<(u64, u32, u32)>,
    filed: Vec<(u64, u32, u32)>,
    decay: f64,
    bypass_min: bool,
    admit: f64,
    /// Index of the next step.
    t: u32,
    pub(crate) counts: Vec<IdCounts>,
    /// Ids of the last step that were not resident, in the order considered.
    pub(crate) missed: Vec<u32>,
    /// Admissions of the last step and the id each one evicted.
    pub(crate) admitted: Vec<(u32, Option<u32>)>,
}

impl Engine {
    pub(crate) fn new(universe: usize, slots: usize, rule: Rule, semantics: Semantics) -> Self {
        let n = universe;
        Self {
            slots,
            rule,
            resident: vec![false; n],
            requested: vec![false; n],
            usage: Usage {
                stamp: vec![0; n],
                freq: vec![0; n],
                score: vec![0.0; n],
                scored_at: vec![0; n],
                next_use: vec![NEVER; n],
            },
            cached: BTreeSet::new(),
            filed: vec![(0, 0, 0); n],
            decay: match rule {
                Rule::DecayedLfu { half_life, .. } => 0.5f64.powf(half_life.recip()),
                _ => 1.0,
            },
            bypass_min: matches!(rule, Rule::Min) && semantics == Semantics::Bypass,
            admit: match rule {
                Rule::DecayedLfu { admit, .. } if semantics == Semantics::Bypass => admit,
                _ => f64::NEG_INFINITY,
            },
            t: 0,
            counts: vec![IdCounts::default(); n],
            missed: Vec::new(),
            admitted: Vec::new(),
        }
    }

    /// Serves one step of distinct ids; `next[i]` is the step that next
    /// requests `step[i]`, needed by MIN only (empty otherwise).
    pub(crate) fn step(&mut self, step: &[u32], next: &[u32]) -> StepCounts {
        let (t, rule) = (self.t, self.rule);
        self.t += 1;
        let usage = &mut self.usage;
        for (p, &id) in step.iter().enumerate() {
            let i = id as usize;
            assert!(!self.requested[i], "id {id} repeated in one step");
            self.requested[i] = true;
            usage.freq[i] = usage.freq[i].saturating_add(1);
            if let Rule::DecayedLfu { .. } = rule {
                usage.score[i] =
                    usage.score[i] * self.decay.powf(f64::from(t - usage.scored_at[i])) + 1.0;
                usage.scored_at[i] = t;
            }
            if let Some(&n) = next.get(p) {
                usage.next_use[i] = n;
            }
            self.counts[i].requests += 1;
        }
        self.missed.clear();
        self.admitted.clear();
        for &id in step {
            let i = id as usize;
            if self.resident[i] {
                self.counts[i].hits += 1;
                usage.stamp[i] = t;
                self.cached.remove(&self.filed[i]);
                self.filed[i] = usage.key(rule, id);
                self.cached.insert(self.filed[i]);
            } else {
                self.missed.push(id);
            }
        }
        if self.bypass_min {
            self.missed.sort_by_key(|&id| usage.next_use[id as usize]);
        }
        for &id in &self.missed {
            let i = id as usize;
            let mut evicted = None;
            if self.cached.len() >= self.slots {
                let requested = &self.requested;
                let bypass_min = self.bypass_min;
                let Some(&victim) = self
                    .cached
                    .iter()
                    .find(|&&(.., c)| bypass_min || !requested[c as usize])
                else {
                    continue;
                };
                let v = victim.2 as usize;
                if bypass_min && usage.next_use[i] >= usage.next_use[v] {
                    continue;
                }
                // Both log keys are scaled to step 0, so their difference is
                // the log of the ratio of the current decayed counts.
                if self.admit > f64::NEG_INFINITY
                    && f64::from_bits(usage.key(rule, id).0) < f64::from_bits(victim.0) + self.admit
                {
                    continue;
                }
                self.cached.remove(&victim);
                self.resident[v] = false;
                evicted = Some(victim.2);
            } else if self.bypass_min && usage.next_use[i] == NEVER {
                continue;
            }
            self.resident[i] = true;
            usage.stamp[i] = t;
            self.filed[i] = usage.key(rule, id);
            self.cached.insert(self.filed[i]);
            self.counts[i].admissions += 1;
            self.admitted.push((id, evicted));
        }
        for &id in step {
            self.requested[id as usize] = false;
        }
        let count = |n: usize| u32::try_from(n).expect("steps request fewer than u32::MAX ids");
        StepCounts {
            requests: count(step.len()),
            misses: count(self.missed.len()),
            admissions: count(self.admitted.len()),
        }
    }
}

/// Replays `steps` against a cache of `slots` experts and returns counts
/// per id and per step.
pub(crate) fn replay(
    steps: &Steps,
    slots: usize,
    rule: Rule,
    semantics: Semantics,
) -> (Vec<IdCounts>, Vec<StepCounts>) {
    let next = if matches!(rule, Rule::Min) {
        steps.next_uses()
    } else {
        Vec::new()
    };
    let mut engine = Engine::new(steps.universe, slots, rule, semantics);
    let per_step = steps
        .offsets
        .windows(2)
        .map(|w| engine.step(&steps.ids[w[0]..w[1]], next.get(w[0]..w[1]).unwrap_or(&[])))
        .collect();
    (engine.counts, per_step)
}
