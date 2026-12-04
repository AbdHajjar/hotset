//! Timed mode: decode seconds from replay counts and tier bandwidths, and
//! the speed-of-light bound no placement or policy can beat.
//!
//! A step reads its hits from the fast tier. Under fetch, its misses are
//! first copied in from the slow tier, all at once (queue depth = misses),
//! then read like hits. Under bypass, misses are computed in the slow tier
//! while admissions are copied in alongside; the step takes as long as the
//! slower of the two. Every micro-batch also reads the dense weights from
//! the fast tier once. A tier that computes on its weights does so at its
//! `compute_gbps` when the profile has one, else at its read bandwidth.

use hotset_hw::{Link, Profile, Tier};
use hotset_model::ModelLayout;
use serde::Serialize;

use crate::{Error, Policy, Replay, Semantics};

/// The tier experts are computed in, the tier misses come from, and the
/// link between them.
#[derive(Debug, Clone, Copy)]
pub struct Tiers<'a> {
    /// Holds the dense weights and the expert budget; needs `read_gbps` or
    /// `compute_gbps`.
    pub fast: &'a Tier,
    /// Holds every expert.
    pub slow: &'a Tier,
    /// Copies experts from `slow` into `fast`; if absent, copies run at the
    /// slow tier's read speed.
    pub link: Option<&'a Link>,
}

impl<'a> Tiers<'a> {
    /// The fast and slow tier of `hw` by name, or its first two tiers.
    pub fn pick(hw: &'a Profile, fast: Option<&str>, slow: Option<&str>) -> Result<Self, Error> {
        let pick = |name: Option<&str>, i: usize, role: &str| match name {
            Some(name) => hw.tier(name).ok_or_else(|| {
                Error::Hardware(format!("the hardware profile has no tier `{name}`"))
            }),
            None => hw.tiers.get(i).ok_or_else(|| {
                Error::Hardware(format!(
                    "the hardware profile has no {role} tier; name one with --{role}"
                ))
            }),
        };
        let (fast, slow) = (pick(fast, 0, "fast")?, pick(slow, 1, "slow")?);
        if fast.name == slow.name {
            return Err(Error::Hardware(format!(
                "the fast and the slow tier are both `{}`",
                fast.name
            )));
        }
        Ok(Tiers {
            fast,
            slow,
            link: hw.link(&slow.name, &fast.name),
        })
    }
}

/// Predicted decode time of one replay and the busy time of each resource.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct Timing {
    /// Decode tokens replayed.
    pub tokens: u64,
    /// Predicted seconds for them.
    pub seconds: f64,
    /// Seconds reading dense weights from the fast tier.
    pub dense: f64,
    /// Seconds reading experts from the fast tier.
    pub fast: f64,
    /// Seconds computing experts in the slow tier.
    pub slow: f64,
    /// Seconds copying experts from the slow into the fast tier, latency
    /// included.
    pub transfer: f64,
}

impl Timing {
    /// Predicted decode tokens per second.
    #[expect(clippy::cast_precision_loss, reason = "a rate")]
    pub fn tokens_per_second(&self) -> f64 {
        self.tokens as f64 / self.seconds
    }
}

/// Tier speeds in bytes per second, checked against the model.
struct Rates<'a> {
    fast: f64,
    slow: Option<f64>,
    link: Option<f64>,
    latency: f64,
    source: &'a Tier,
    /// Bytes every micro-batch reads from the fast tier besides experts.
    dense: f64,
    /// Expert bytes of each pool.
    expert: Vec<u64>,
}

impl<'a> Rates<'a> {
    fn new(replay: &Replay, model: &ModelLayout, tiers: &Tiers<'a>) -> Result<Self, Error> {
        if model.moe_layers.len() != replay.experts.len() {
            return Err(Error::Pools(format!(
                "the model has {} MoE layers, the trace {}",
                model.moe_layers.len(),
                replay.experts.len()
            )));
        }
        let (fast, slow) = (tiers.fast, tiers.slow);
        let Some(fast_gbps) = fast.compute_rate() else {
            return Err(Error::Hardware(format!(
                "the fast tier `{}` computes experts and needs read_gbps or compute_gbps",
                fast.name
            )));
        };
        let mut speeds = std::iter::once(fast_gbps)
            .chain(slow.compute_rate())
            .chain(slow.curve.iter().map(|p| p.gbps))
            .chain(tiers.link.map(|l| l.gbps));
        let latency = slow.latency_us.unwrap_or(0.0);
        if slow.peak_gbps() <= 0.0
            || speeds.any(|g| !(g.is_finite() && g > 0.0))
            || !(latency.is_finite() && latency >= 0.0)
        {
            return Err(Error::Hardware(format!(
                "tiers `{}` and `{}` need positive, finite speeds and latency",
                fast.name, slow.name
            )));
        }
        // The bound charges forced copies at one size per pool.
        let mut expert = Vec::with_capacity(replay.pools.len());
        for (pool, _) in &replay.pools {
            let mut sizes = pool
                .layers
                .iter()
                .map(|&l| model.moe_layers[l].expert_bytes());
            let first = sizes.next().unwrap_or(0);
            if sizes.any(|s| s != first) {
                return Err(Error::Pools(format!(
                    "the pool of layers {:?} mixes expert sizes; give each size its own pool",
                    pool.layers
                )));
            }
            expert.push(first);
        }
        let budget: u64 = replay
            .pools
            .iter()
            .zip(&expert)
            .map(|((pool, _), &bytes)| pool.slots as u64 * bytes)
            .sum();
        if model.dense_read_bytes + budget > fast.capacity_bytes {
            return Err(Error::Hardware(format!(
                "dense weights ({} bytes) and the expert budget ({budget} bytes) exceed tier `{}` ({} bytes)",
                model.dense_read_bytes, fast.name, fast.capacity_bytes
            )));
        }
        if model.expert_bytes() > slow.capacity_bytes {
            return Err(Error::Hardware(format!(
                "the experts ({} bytes) exceed tier `{}` ({} bytes)",
                model.expert_bytes(),
                slow.name,
                slow.capacity_bytes
            )));
        }
        #[expect(clippy::cast_precision_loss, reason = "a byte count")]
        Ok(Self {
            fast: fast_gbps * 1e9,
            slow: slow.compute_rate().map(|g| g * 1e9),
            link: tiers.link.map(|l| l.gbps * 1e9),
            latency: latency * 1e-6,
            source: slow,
            dense: replay.micro_batches as f64 * model.dense_read_bytes as f64,
            expert,
        })
    }

    /// Copy speed for `qd` experts of `block` bytes at once.
    fn transfer(&self, block: u64, qd: u32) -> f64 {
        let read = self.source.gbps_at(block, qd) * 1e9;
        self.link.map_or(read, |l| l.min(read))
    }

    /// Fastest copy speed at any request size and depth.
    fn peak_transfer(&self) -> f64 {
        let read = self.source.peak_gbps() * 1e9;
        self.link.map_or(read, |l| l.min(read))
    }
}

impl Replay {
    /// Decode tokens the replay covers.
    pub fn tokens(&self) -> u64 {
        self.tokens
    }

    /// Replays every pool under `policy` and predicts the decode time.
    ///
    /// Trace layer `l` is `model.moe_layers[l]`. Bypass needs `read_gbps`
    /// or `compute_gbps` on the slow tier, the speed at which experts are
    /// computed there.
    #[expect(clippy::cast_precision_loss, reason = "byte counts")]
    pub fn timed(
        &self,
        policy: Policy<'_>,
        semantics: Semantics,
        model: &ModelLayout,
        tiers: &Tiers<'_>,
    ) -> Result<Timing, Error> {
        let rates = Rates::new(self, model, tiers)?;
        let slow = match semantics {
            Semantics::Fetch => None,
            Semantics::Bypass => Some(rates.slow.ok_or_else(|| {
                Error::Hardware(format!(
                    "the slow tier `{}` has no read_gbps or compute_gbps, so experts cannot be computed \
                     there; use fetch",
                    tiers.slow.name
                ))
            })?),
        };
        let mut t = Timing {
            tokens: self.tokens,
            seconds: 0.0,
            dense: rates.dense / rates.fast,
            fast: 0.0,
            slow: 0.0,
            transfer: 0.0,
        };
        for (&s, (_, per_step)) in rates.expert.iter().zip(self.replay(policy, semantics)?) {
            for c in per_step {
                let bytes = |n: u32| f64::from(n) * s as f64;
                let copy = |n: u32| {
                    if n == 0 {
                        0.0
                    } else {
                        rates.latency + bytes(n) / rates.transfer(s, n)
                    }
                };
                match slow {
                    None => {
                        let (fast, copy) = (bytes(c.requests) / rates.fast, copy(c.misses));
                        t.fast += fast;
                        t.transfer += copy;
                        t.seconds += fast + copy;
                    }
                    Some(slow) => {
                        let fast = bytes(c.requests - c.misses) / rates.fast;
                        let computed = bytes(c.misses) / slow;
                        let copy = copy(c.admissions);
                        t.fast += fast;
                        t.slow += computed;
                        t.transfer += copy;
                        t.seconds += (fast + computed).max(copy);
                    }
                }
            }
        }
        t.seconds += t.dense;
        Ok(t)
    }

    /// Like [`Replay::timed`] under fetch, but each layer's misses except
    /// the first layer's are predicted and read ahead while the layer
    /// before computes; `accuracy` of them are predicted right and the rest
    /// are read on demand.
    ///
    /// A prediction reads as many experts as the layer misses, so wrong
    /// guesses cost link time too. Layer 0 waits for the token's routing.
    #[expect(clippy::cast_precision_loss, reason = "byte counts")]
    pub fn prefetched(
        &self,
        policy: Policy<'_>,
        model: &ModelLayout,
        tiers: &Tiers<'_>,
        accuracy: f64,
    ) -> Result<Timing, Error> {
        if !(0.0..=1.0).contains(&accuracy) {
            return Err(Error::Policy(format!(
                "prefetch accuracy {accuracy} is not between 0 and 1"
            )));
        }
        let rates = Rates::new(self, model, tiers)?;
        let layers = self.experts.len();
        // Fast-tier seconds, misses and expert bytes of each layer, by
        // micro-batch.
        let mut grid = vec![(0.0, 0u32, 0u64); self.micro_batches * layers];
        let replayed = self.replay(policy, Semantics::Fetch)?;
        for (((pool, _), &s), (_, per_step)) in self.pools.iter().zip(&rates.expert).zip(replayed) {
            for (i, c) in per_step.iter().enumerate() {
                let l = pool.layers[i % pool.layers.len()];
                let fast = f64::from(c.requests) * s as f64 / rates.fast;
                grid[i / pool.layers.len() * layers + l] = (fast, c.misses, s);
            }
        }
        let dense = rates.dense / rates.fast;
        let dense_per_layer = dense / (self.micro_batches * layers).max(1) as f64;
        let copy = |n: u32, s: u64| {
            if n == 0 {
                0.0
            } else {
                rates.latency + f64::from(n) * s as f64 / rates.transfer(s, n)
            }
        };
        let mut t = Timing {
            tokens: self.tokens,
            seconds: 0.0,
            dense,
            fast: 0.0,
            slow: 0.0,
            transfer: 0.0,
        };
        for micro_batch in grid.chunks(layers.max(1)) {
            // Compute of the layer before, which a read ahead overlaps.
            let mut window = 0.0;
            for (l, &(fast, misses, s)) in micro_batch.iter().enumerate() {
                let ahead = if l == 0 { 0 } else { misses };
                #[expect(
                    clippy::cast_possible_truncation,
                    clippy::cast_sign_loss,
                    reason = "between 0 and `ahead`"
                )]
                let right = (accuracy * f64::from(ahead)).round() as u32;
                let (early, demand) = (copy(ahead, s), copy(misses - right, s));
                let compute = fast + dense_per_layer;
                t.fast += fast;
                t.transfer += early + demand;
                t.seconds += (early - window).max(0.0) + demand + compute;
                window = compute;
            }
        }
        Ok(t)
    }

    /// Seconds below which no policy and no semantics can decode the trace
    /// on these tiers, latency ignored.
    ///
    /// Each resource must do its share: the fast tier reads the dense
    /// weights and every expert not computed in the slow tier, the slow tier
    /// computes the rest, and the link copies whatever of the unavoidable
    /// misses (MIN under bypass from a cold cache, minus one per slot) the
    /// slow tier does not compute. The split that balances them is found in
    /// closed form.
    #[expect(clippy::cast_precision_loss, reason = "byte counts")]
    pub fn bound(&self, model: &ModelLayout, tiers: &Tiers<'_>) -> Result<f64, Error> {
        let rates = Rates::new(self, model, tiers)?;
        let (mut requested, mut forced) = (0.0, 0.0);
        let replayed = self.replay(Policy::Min, Semantics::Bypass)?;
        for (((pool, _), &s), (_, per_step)) in self.pools.iter().zip(&rates.expert).zip(replayed) {
            let (requests, misses) = per_step.iter().fold((0u64, 0u64), |(r, m), c| {
                (r + u64::from(c.requests), m + u64::from(c.misses))
            });
            let s = s as f64;
            requested += requests as f64 * s;
            forced += (misses as f64 - pool.slots as f64).max(0.0) * s;
        }
        let (fast, peak) = (rates.fast, rates.peak_transfer());
        let total = |m: f64| {
            let reads = (rates.dense + requested - m) / fast;
            let computed = rates.slow.map_or(0.0, |slow| m / slow);
            let copies = (forced - m).max(0.0) / peak;
            reads.max(computed).max(copies)
        };
        // Seconds per byte moved to the slow tier fall for the fast tier and
        // the link and rise for the slow tier; the optimum is where the slow
        // tier meets the later of the other two.
        let m = rates.slow.map_or(0.0, |slow| {
            let reads = (rates.dense + requested) / fast / (1.0 / slow + 1.0 / fast);
            let copies = forced / peak / (1.0 / slow + 1.0 / peak);
            reads.max(copies).clamp(0.0, requested)
        });
        Ok(total(m))
    }
}
