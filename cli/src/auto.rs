use std::path::{Path, PathBuf};

use anyhow::{Context as _, bail};
use hotset_model::ModelLayout;
use hotset_sim::Semantics;

use crate::inspect::bytes;
use crate::plan::{self, PlannerArg};
use crate::{hw, pack, trace};

/// Memory `auto` leaves free beside the weights, staging and KV cache, as
/// the load-time warning of `hotset_open` does: plans that left less than
/// this measured several times slower, evicting the dense weights.
const HEADROOM: u64 = 1 << 30;

/// Tokens of context the KV cache is sized for: `hotset-generate`'s default.
const CONTEXT: u64 = 4096;

pub struct Args<'a> {
    pub model: &'a Path,
    pub trace: &'a Path,
    pub every: u32,
    pub dir: &'a Path,
    pub budget: Option<u64>,
    pub memory: Option<u64>,
}

/// Probes, plans and packs for `model` in `dir`, reusing a profile and a
/// pack already there, and prints the command that runs the plan.
pub fn run(args: &Args<'_>) -> anyhow::Result<()> {
    let dir = args.dir;
    let layout = ModelLayout::open(args.model)
        .with_context(|| format!("reading {}", args.model.display()))?;
    let budget = match args.budget {
        Some(b) => b,
        None => {
            let usable = match args.memory {
                Some(m) => m,
                None => hotset_hw::usable_memory()?,
            };
            let model = layout.dense_bytes.saturating_add(layout.expert_bytes());
            let kv = layout.kv_bytes(CONTEXT);
            if layout.kv_bytes_per_token.is_none() {
                println!("KV cache size unknown from the model's metadata; reserving none");
            }
            // Pinned slots are anonymous memory the kernel cannot reclaim, so
            // a model that fits runs no slower without a plan: all-expert
            // plans measured slower than stock llama.cpp near the limit.
            if model.saturating_add(kv).saturating_add(HEADROOM) <= usable {
                println!(
                    "{} of weights fit in {} of usable memory; no plan needed",
                    bytes(model),
                    bytes(usable)
                );
                println!(
                    "run: hotset-generate -m {} -p \"Your prompt\"",
                    args.model.display()
                );
                return Ok(());
            }
            budget(&layout, kv, usable, args.memory.is_some())?
        }
    };
    println!("expert budget {}", bytes(budget));
    let plans = dir.join("plans");
    std::fs::create_dir_all(&plans).with_context(|| format!("creating {}", dir.display()))?;

    let hw = dir.join("hw.toml");
    if hw.exists() {
        println!("using {}", hw.display());
    } else {
        hw::probe(dir, &hw, 1 << 30)?;
    }
    let (train, holdout) = (dir.join("train.hst"), dir.join("holdout.hst"));
    trace::split(args.trace, args.every, &train, &holdout)?;

    let (gen0, gen1) = (plans.join("gen0.json"), plans.join("gen1.json"));
    // A gen1 left from an earlier run would outlive a plan it no longer
    // descends from.
    if gen1.exists() {
        std::fs::remove_file(&gen1).with_context(|| format!("removing {}", gen1.display()))?;
    }
    plan::plan(&plan::Args {
        model: args.model,
        hw: &hw,
        train: &train,
        holdout: Some(&holdout),
        budget,
        planner: PlannerArg::Greedy,
        fast: None,
        slow: None,
        semantics: Semantics::Fetch,
        out: &gen0,
        json: false,
    })?;
    plan::evolve(&plan::EvolveArgs {
        model: args.model,
        hw: &hw,
        parent: &gen0,
        train: &train,
        holdout: &holdout,
        generations: 40,
        seed: 0,
        out: &gen1,
        json: false,
    })?;
    let plan = if gen1.exists() { gen1 } else { gen0 };

    let pack = pack_path(args.model, dir);
    // A pack of another model under the same file name would fail at open.
    if hotset_pack::Pack::open(&pack).is_ok_and(|p| p.fingerprint == layout.fingerprint) {
        println!("using {}", pack.display());
    } else {
        pack::write(args.model, &pack, hotset_pack::ALIGNMENT, true)?;
    }
    println!(
        "run: hotset-generate -m {} -p \"Your prompt\" --pack {} --plan {} --hw {}",
        args.model.display(),
        pack.display(),
        plan.display(),
        hw.display()
    );
    Ok(())
}

/// The largest expert budget that leaves the dense weights, the runtime's
/// staging, `kv` bytes of KV cache and [`HEADROOM`] of `usable` bytes.
fn budget(layout: &ModelLayout, kv: u64, usable: u64, given: bool) -> anyhow::Result<u64> {
    let staging = staging_bytes(layout);
    let reserved = [layout.dense_bytes, staging, kv, HEADROOM]
        .into_iter()
        .fold(0, u64::saturating_add);
    let spare = usable.saturating_sub(reserved);
    if spare == 0 {
        bail!(
            "{} of memory leaves nothing for experts beside {} of dense weights, {} of staging and {} of KV cache; pass --budget{}",
            bytes(usable),
            bytes(layout.dense_bytes),
            bytes(staging),
            bytes(kv),
            if given { " or a larger --memory" } else { "" }
        );
    }
    Ok(spare)
}

/// Bytes of the staging units the runtime keeps per layer: the model's
/// widest top-k, as `Runtime::open_model` configures it.
fn staging_bytes(layout: &ModelLayout) -> u64 {
    let k = layout
        .moe_layers
        .iter()
        .map(|l| u64::from(l.top_k))
        .max()
        .unwrap_or(0);
    layout.moe_layers.iter().map(|l| k * l.expert_bytes()).sum()
}

fn pack_path(model: &Path, dir: &Path) -> PathBuf {
    let stem = model.file_stem().unwrap_or_default().to_string_lossy();
    dir.join(format!("{stem}.hspack"))
}
