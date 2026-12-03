use std::path::{Path, PathBuf};

use anyhow::{Context as _, bail};
use hotset_model::ModelLayout;
use hotset_sim::Semantics;

use crate::inspect::bytes;
use crate::plan::{self, PlannerArg};
use crate::{hw, pack, trace};

/// Memory `auto` leaves free beside the dense weights and the slots, as the
/// load-time warning of `hotset_open` does.
const HEADROOM: u64 = 1 << 30;

pub struct Args<'a> {
    pub model: &'a Path,
    pub trace: &'a Path,
    pub every: u32,
    pub dir: &'a Path,
    pub budget: Option<u64>,
}

/// Probes, plans and packs for `model` in `dir`, reusing a profile and a
/// pack already there, and prints the command that runs the plan.
pub fn run(args: &Args<'_>) -> anyhow::Result<()> {
    let dir = args.dir;
    std::fs::create_dir_all(dir.join("plans"))
        .with_context(|| format!("creating {}", dir.display()))?;
    let layout = ModelLayout::open(args.model)
        .with_context(|| format!("reading {}", args.model.display()))?;
    let budget = match args.budget {
        Some(b) => b,
        None => budget(&layout, hotset_hw::usable_memory()?)?,
    };
    println!("expert budget {}", bytes(budget));

    let hw = dir.join("hw.toml");
    if hw.exists() {
        println!("using {}", hw.display());
    } else {
        hw::probe(dir, &hw, 1 << 30)?;
    }
    let (train, holdout) = (dir.join("train.hst"), dir.join("holdout.hst"));
    trace::split(args.trace, args.every, &train, &holdout)?;

    let (gen0, gen1) = (dir.join("plans/gen0.json"), dir.join("plans/gen1.json"));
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
    if pack.exists() {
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

/// The largest expert budget that leaves the dense weights and
/// [`HEADROOM`] of `usable` bytes, at most every expert.
fn budget(layout: &ModelLayout, usable: u64) -> anyhow::Result<u64> {
    let spare = usable.saturating_sub(layout.dense_bytes + HEADROOM);
    if spare == 0 {
        bail!(
            "{} of usable memory leaves nothing for experts beside {} of dense weights; pass --budget",
            bytes(usable),
            bytes(layout.dense_bytes)
        );
    }
    Ok(spare.min(layout.expert_bytes()))
}

fn pack_path(model: &Path, dir: &Path) -> PathBuf {
    let stem = model.file_stem().unwrap_or_default().to_string_lossy();
    dir.join(format!("{stem}.hspack"))
}
