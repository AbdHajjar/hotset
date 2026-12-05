use std::path::{Path, PathBuf};

use anyhow::{Context as _, anyhow, bail};
use hotset_model::ModelLayout;
use hotset_runtime::{reserve, slot_budget, staging_bytes};
use hotset_sim::Semantics;

use crate::inspect::bytes;
use crate::plan::{self, PlannerArg};
use crate::{hw, pack, trace};

pub struct Args<'a> {
    pub model: &'a Path,
    pub trace: &'a Path,
    pub every: u32,
    pub dir: &'a Path,
    pub budget: Option<u64>,
    pub memory: Option<u64>,
    pub context: u64,
}

/// Probes, plans and packs for `model` in `dir`, reusing a profile and a
/// pack already there, and prints the command that runs the plan.
pub fn run(args: &Args<'_>) -> anyhow::Result<()> {
    let dir = args.dir;
    let layout = ModelLayout::open(args.model)
        .with_context(|| format!("reading {}", args.model.display()))?;
    // Before the probe and before the split overwrites the last run's files.
    let recorded = hotset_trace::hst::read(args.trace)?;
    recorded
        .check_model(&layout)
        .map_err(|e| anyhow!("{}: {e}", args.trace.display()))?;
    let budget = match args.budget {
        Some(b) => b,
        None => {
            let usable = match args.memory {
                Some(m) => m,
                None => hotset_hw::usable_memory()?,
            };
            let model = layout
                .dense_read_bytes
                .saturating_add(layout.expert_bytes());
            let kv = layout.kv_bytes(args.context);
            if layout.kv_bytes_per_token.is_none() {
                println!("KV cache size unknown from the model's metadata; reserving none");
            }
            // Pinned slots are anonymous memory the kernel cannot reclaim, so
            // a model that fits runs no slower without a plan, which needs no
            // staging: all-expert plans measured slower than stock llama.cpp
            // near the limit. The whole model takes the place of the dense
            // weights: without a plan every expert stays mapped.
            if reserve(0, model, kv) <= usable {
                println!(
                    "{} of weights fit in {} of usable memory; no plan needed",
                    bytes(model),
                    bytes(usable)
                );
                println!(
                    "run: hotset-generate -m {} -c {} -t {} -p \"Your prompt\"",
                    args.model.display(),
                    args.context,
                    crate::ggml_threads()
                );
                return Ok(());
            }
            budget(&layout, kv, args.context, usable, args.memory.is_some())?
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
    trace::split_read(&recorded, args.trace, args.every, &train, &holdout)?;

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
        "run: hotset-generate -m {} -c {} -t {} -p \"Your prompt\" --pack {} --plan {} --hw {}",
        args.model.display(),
        args.context,
        crate::ggml_threads(),
        pack.display(),
        plan.display(),
        hw.display()
    );
    Ok(())
}

/// The largest expert budget that leaves the dense weights, the runtime's
/// staging, `kv` bytes of KV cache for `context` tokens and
/// [`hotset_runtime::ENGINE_HEADROOM`] of `usable` bytes.
fn budget(
    layout: &ModelLayout,
    kv: u64,
    context: u64,
    usable: u64,
    given: bool,
) -> anyhow::Result<u64> {
    let staging = staging_bytes(layout);
    let spare = usable.saturating_sub(reserve(staging, layout.dense_read_bytes, kv));
    if spare == 0 {
        bail!(
            "{} of memory leaves nothing for experts beside {} of dense weights, {} of staging and {} of KV cache for {context} tokens; pass {}",
            bytes(usable),
            bytes(layout.dense_read_bytes),
            bytes(staging),
            bytes(kv),
            if given {
                "--budget, a smaller --context or a larger --memory"
            } else {
                "--budget or a smaller --context"
            }
        );
    }
    // The planner counts experts unpadded; the runtime pads each slot.
    Ok(slot_budget(layout, spare))
}

fn pack_path(model: &Path, dir: &Path) -> PathBuf {
    let stem = model.file_stem().unwrap_or_default().to_string_lossy();
    dir.join(format!("{stem}.hspack"))
}
