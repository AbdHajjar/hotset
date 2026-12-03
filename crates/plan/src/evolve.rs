//! Evolution of per-layer caches with a (mu + lambda) evolution strategy.
//!
//! A genome is a decayed-LFU half-life, an admission ratio and one weight
//! per MoE layer; the weights split the budget into whole slots per layer.
//! Fitness is the timed replay's decode speed on the training trace under
//! the parent's semantics; under fetch every miss is admitted, so the
//! admission gene has no effect and the child is written with 0, which
//! admits every miss.
//! The holdout trace only decides promotion.

use hotset_sim::{Policy, Replay, Semantics};
use serde::Serialize;

use crate::{
    Cache, Error, Fitness, Inputs, Placement, Plan, Planner, Traces, fitness, layer_pools, survey,
};

/// Parents kept per generation.
const MU: usize = 8;
/// Children per generation.
const LAMBDA: usize = 32;
/// Genes are kept inside these ranges.
const HALF_LIFE: (f64, f64) = (1.0, 4096.0);
const ADMIT: (f64, f64) = (1.0 / 16.0, 64.0);
const WEIGHT: (f64, f64) = (1e-3, 1e3);

/// How long and from which seed to evolve.
#[derive(Debug, Clone, Copy)]
pub struct Evolution {
    /// Generations after the seeded first one.
    pub generations: u32,
    /// Seed of the random mutations; equal seeds give equal plans.
    pub seed: u64,
}

/// The best plan an evolution found and whether it replaces its parent.
#[derive(Debug, Clone, Serialize)]
pub struct Outcome {
    /// The fittest cache on the training trace, scored on both traces.
    pub child: Plan,
    /// The parent scored on the same inputs as the child.
    pub parent: Fitness,
    /// True if the child's holdout speed beats the parent's by more than
    /// the calibration band, or by anything when the profile is
    /// uncalibrated.
    pub promoted: bool,
}

#[derive(Debug, Clone)]
struct Genome {
    half_life: f64,
    admit: f64,
    weights: Vec<f64>,
}

/// Evolves a cache from `parent`, which `input` must match in model,
/// hardware, tiers, budget and semantics; `parent_file` names it in the
/// child.
pub fn evolve(
    input: &Inputs<'_>,
    parent: &Plan,
    parent_file: &str,
    settings: Evolution,
    traces: Traces,
) -> Result<Outcome, Error> {
    let holdout = input.holdout.ok_or(Error::NoHoldout)?;
    let hardware = input.profile.fingerprint();
    check_parent(input, parent, &hardware)?;
    let parent_placement = parent.placement(input.model)?;
    let (_, train_bound) = survey(input, input.train, "training")?;
    let (_, holdout_bound) = survey(input, holdout, "holdout")?;
    let bounds = (train_bound, Some(holdout_bound));

    let layers = input.model.moe_layers.len();
    let mut seeds: Vec<Genome> = [(16.0, 1.0), (4.0, 4.0), (64.0, 2.0), (16.0, 2.0)]
        .into_iter()
        .map(|(half_life, admit)| Genome {
            half_life,
            admit,
            weights: vec![1.0; layers],
        })
        .collect();
    if let Placement::Cache(c) = parent_placement {
        seeds.insert(0, from_cache(input, c));
    }
    let replay = Replay::new(input.train, layer_pools(&vec![0; layers]))?;
    let mut rng = SplitMix(settings.seed);
    let mut population: Vec<(f64, Genome)> = evaluate(input, &replay, &seeds)?
        .into_iter()
        .zip(seeds)
        .collect();
    sort(&mut population);
    for _ in 0..settings.generations {
        let children: Vec<Genome> = (0..LAMBDA)
            .map(|_| {
                let i = rng.below(population.len());
                mutate(&population[i].1, &mut rng)
            })
            .collect();
        let speeds = evaluate(input, &replay, &children)?;
        population.extend(speeds.into_iter().zip(children));
        sort(&mut population);
        population.truncate(MU);
    }

    let best = &population[0].1;
    let cache = Cache {
        half_life: best.half_life,
        admit: match input.semantics {
            Semantics::Fetch => 0.0,
            Semantics::Bypass => best.admit,
        },
        slots: slots(input, &best.weights)
            .into_iter()
            .map(|s| u32::try_from(s).expect("slots are at most the expert count"))
            .collect(),
    };
    let child_fitness = fitness(input, bounds, &Placement::Cache(&cache))?;
    let parent_fitness = fitness(input, bounds, &parent_placement)?;
    let promoted = promoted(&child_fitness, &parent_fitness);
    Ok(Outcome {
        child: Plan {
            format: crate::FORMAT,
            generation: parent.generation + 1,
            parent: Some(parent_file.to_owned()),
            planner: Planner::Evolved,
            model: parent.model.clone(),
            hardware,
            fast: parent.fast.clone(),
            slow: parent.slow.clone(),
            budget: input.budget,
            semantics: input.semantics,
            traces,
            pinned: Vec::new(),
            cache: Some(cache),
            fitness: child_fitness,
        },
        parent: parent_fitness,
        promoted,
    })
}

/// Refuses a parent planned for other hardware, tiers, budget or semantics
/// than `input`.
fn check_parent(input: &Inputs<'_>, parent: &Plan, hardware: &str) -> Result<(), Error> {
    let mismatch = [
        ("hardware profile", parent.hardware.as_str(), hardware),
        ("fast tier", &parent.fast, &input.tiers.fast.name),
        ("slow tier", &parent.slow, &input.tiers.slow.name),
    ]
    .into_iter()
    .find(|(_, p, i)| p != i);
    if let Some((what, p, i)) = mismatch {
        return Err(Error::Invalid(format!(
            "the parent was planned for {what} {p}, not {i}"
        )));
    }
    if parent.budget != input.budget {
        return Err(Error::Invalid(format!(
            "the parent was planned for a budget of {} bytes, not {}",
            parent.budget, input.budget
        )));
    }
    if parent.semantics != input.semantics {
        return Err(Error::Invalid(format!(
            "the parent was scored under {:?} semantics, not {:?}",
            parent.semantics, input.semantics
        )));
    }
    Ok(())
}

/// True if the child's holdout band lies above the parent's, or, without a
/// calibration, if the child is faster on the holdout trace at all.
fn promoted(child: &Fitness, parent: &Fitness) -> bool {
    let child = child.holdout.expect("a holdout trace was given");
    let parent = parent.holdout.expect("a holdout trace was given");
    match (child.band, parent.band) {
        (Some([low, _]), Some([_, high])) => low > high,
        _ => child.tokens_per_second > parent.tokens_per_second,
    }
}

/// Fittest first; ties keep the older genome first, as the sort is stable.
fn sort(population: &mut [(f64, Genome)]) {
    population.sort_by(|a, b| b.0.total_cmp(&a.0));
}

/// A genome whose weights reproduce `cache`'s slots when the cache fills
/// the budget, and scale them up in proportion when it does not.
fn from_cache(input: &Inputs<'_>, cache: &Cache) -> Genome {
    #[expect(clippy::cast_precision_loss, reason = "weights")]
    let bytes: Vec<f64> = input
        .model
        .moe_layers
        .iter()
        .zip(&cache.slots)
        .map(|(l, &s)| f64::from(s) * l.expert_bytes() as f64)
        .collect();
    // Relative to the largest layer, so the weights stay inside their range.
    let largest = bytes.iter().copied().fold(f64::MIN_POSITIVE, f64::max);
    let weights = bytes
        .iter()
        .map(|b| (b / largest * WEIGHT.1).clamp(WEIGHT.0, WEIGHT.1))
        .collect();
    Genome {
        half_life: cache.half_life.clamp(HALF_LIFE.0, HALF_LIFE.1),
        admit: cache.admit.clamp(ADMIT.0, ADMIT.1),
        weights,
    }
}

/// Whole slots per layer from the layer's share of the budget; bytes left by
/// rounding down go one slot each to the largest remainders, so a mutation
/// moves slots between layers instead of losing them.
#[expect(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "a share of the budget rounded down to whole experts"
)]
fn slots(input: &Inputs<'_>, weights: &[f64]) -> Vec<usize> {
    let layers = &input.model.moe_layers;
    let total: f64 = weights.iter().sum();
    let ideal: Vec<f64> = layers
        .iter()
        .zip(weights)
        .map(|(l, w)| {
            let share = input.budget as f64 * w / total;
            (share / l.expert_bytes() as f64).min(f64::from(l.n_experts))
        })
        .collect();
    let mut slots: Vec<usize> = ideal.iter().map(|&x| x as usize).collect();
    let mut order: Vec<usize> = (0..layers.len()).collect();
    // Largest remainder first; the stable sort breaks ties by layer.
    order.sort_by(|&a, &b| ideal[b].fract().total_cmp(&ideal[a].fract()));
    let mut used: u64 = slots
        .iter()
        .zip(layers)
        .map(|(&s, l)| s as u64 * l.expert_bytes())
        .sum();
    // Float rounding can overshoot by a slot; the smallest remainders give it back.
    for &l in order.iter().rev() {
        if used <= input.budget {
            break;
        }
        if slots[l] > 0 {
            slots[l] -= 1;
            used -= layers[l].expert_bytes();
        }
    }
    // Capped layers leave bytes over; repeat until no layer takes another slot.
    loop {
        let before = used;
        for &l in &order {
            let bytes = layers[l].expert_bytes();
            if slots[l] < layers[l].n_experts as usize && used + bytes <= input.budget {
                slots[l] += 1;
                used += bytes;
            }
        }
        if used == before {
            return slots;
        }
    }
}

/// Training decode speed of each genome, evaluated on parallel threads.
fn evaluate(input: &Inputs<'_>, replay: &Replay, genomes: &[Genome]) -> Result<Vec<f64>, Error> {
    let threads = std::thread::available_parallelism().map_or(1, usize::from);
    let chunk = genomes.len().div_ceil(threads).max(1);
    std::thread::scope(|s| {
        let workers: Vec<_> = genomes
            .chunks(chunk)
            .map(|part| {
                s.spawn(move || {
                    let mut replay = replay.clone();
                    part.iter()
                        .map(|g| {
                            replay.resize(&slots(input, &g.weights))?;
                            let policy = Policy::DecayedLfu {
                                half_life: g.half_life,
                                admit: g.admit,
                            };
                            let t =
                                replay.timed(policy, input.semantics, input.model, &input.tiers)?;
                            Ok(t.tokens_per_second())
                        })
                        .collect::<Result<Vec<f64>, Error>>()
                })
            })
            .collect();
        let mut out = Vec::with_capacity(genomes.len());
        for w in workers {
            out.extend(w.join().unwrap_or_else(|p| std::panic::resume_unwind(p))?);
        }
        Ok(out)
    })
}

/// Log-normal steps on every gene.
fn mutate(g: &Genome, rng: &mut SplitMix) -> Genome {
    let mut step =
        |x: f64, sigma: f64, (lo, hi): (f64, f64)| (x * (sigma * rng.normal()).exp()).clamp(lo, hi);
    Genome {
        half_life: step(g.half_life, 0.3, HALF_LIFE),
        admit: step(g.admit, 0.3, ADMIT),
        weights: g.weights.iter().map(|&w| step(w, 0.15, WEIGHT)).collect(),
    }
}

/// `SplitMix64`, enough for mutations and reproducible across platforms.
struct SplitMix(u64);

impl SplitMix {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform in [0, 1).
    #[expect(clippy::cast_precision_loss, reason = "53 bits fit an f64")]
    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }

    /// Standard normal by Box-Muller.
    fn normal(&mut self) -> f64 {
        let u = 1.0 - self.unit();
        let v = self.unit();
        (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()
    }

    #[expect(clippy::cast_possible_truncation, reason = "below n")]
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}
