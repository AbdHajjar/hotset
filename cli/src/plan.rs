use std::fmt::Write as _;
use std::path::Path;

use anyhow::Context as _;
use clap::ValueEnum;
use hotset_hw::Profile;
use hotset_model::ModelLayout;
use hotset_plan::{Evolution, Fitness, Inputs, Plan, Planner, Score, Traces};
use hotset_sim::{Semantics, Tiers};

use crate::inspect::bytes;

/// Planner of `hotset plan`.
#[derive(Clone, Copy, ValueEnum)]
pub enum PlannerArg {
    /// Whole layers; what llama.cpp can place.
    Layers,
    /// Single experts.
    Greedy,
}

/// What `hotset export` writes.
#[derive(Clone, Copy, ValueEnum)]
pub enum Target {
    /// Command-line arguments for llama.cpp.
    LlamaCpp,
    /// JSON list of every expert and its tier.
    PinList,
}

pub struct Args<'a> {
    pub model: &'a Path,
    pub hw: &'a Path,
    pub train: &'a Path,
    pub holdout: Option<&'a Path>,
    pub budget: u64,
    pub planner: PlannerArg,
    pub fast: Option<&'a str>,
    pub slow: Option<&'a str>,
    pub semantics: Semantics,
    pub out: &'a Path,
    pub json: bool,
}

pub fn plan(args: &Args<'_>) -> anyhow::Result<()> {
    let model = open(args.model)?;
    let profile = Profile::load(args.hw)?;
    let tiers = Tiers::pick(&profile, args.fast, args.slow)?;
    let (train, train_hash) = Traces::read(args.train)?;
    let holdout = args.holdout.map(Traces::read).transpose()?;
    let planner = match args.planner {
        PlannerArg::Layers => Planner::Layers,
        PlannerArg::Greedy => Planner::Greedy,
    };
    let inputs = Inputs {
        model: &model,
        profile: &profile,
        tiers,
        budget: args.budget,
        semantics: args.semantics,
        train: &train,
        holdout: holdout.as_ref().map(|(t, _)| t),
    };
    let traces = Traces {
        train: train_hash,
        holdout: holdout.as_ref().map(|(_, h)| h.clone()),
    };
    let plan = hotset_plan::plan(planner, &inputs, traces)?;
    let text = serde_json::to_string_pretty(&plan)?;
    std::fs::write(args.out, format!("{text}\n"))
        .with_context(|| format!("writing {}", args.out.display()))?;
    if args.json {
        println!("{text}");
    } else {
        print!("{}", table(&plan, &model, None));
    }
    Ok(())
}

pub struct EvolveArgs<'a> {
    pub model: &'a Path,
    pub hw: &'a Path,
    pub parent: &'a Path,
    pub train: &'a Path,
    pub holdout: &'a Path,
    pub generations: u32,
    pub seed: u64,
    pub out: &'a Path,
    pub json: bool,
}

pub fn evolve(args: &EvolveArgs<'_>) -> anyhow::Result<()> {
    let model = open(args.model)?;
    let profile = Profile::load(args.hw)?;
    let parent = Plan::read(args.parent)?;
    let tiers = Tiers::pick(&profile, Some(&parent.fast), Some(&parent.slow))?;
    let (train, train_hash) = Traces::read(args.train)?;
    let (holdout, holdout_hash) = Traces::read(args.holdout)?;
    let inputs = Inputs {
        model: &model,
        profile: &profile,
        tiers,
        budget: parent.budget,
        semantics: parent.semantics,
        train: &train,
        holdout: Some(&holdout),
    };
    // Lineage links plans by file name within one directory.
    let parent_file = args.parent.file_name().map_or_else(
        || args.parent.display().to_string(),
        |n| n.to_string_lossy().into_owned(),
    );
    let outcome = hotset_plan::evolve(
        &inputs,
        &parent,
        &parent_file,
        Evolution {
            generations: args.generations,
            seed: args.seed,
        },
        Traces {
            train: train_hash,
            holdout: Some(holdout_hash),
        },
    )?;
    if outcome.promoted {
        let text = serde_json::to_string_pretty(&outcome.child)?;
        std::fs::write(args.out, format!("{text}\n"))
            .with_context(|| format!("writing {}", args.out.display()))?;
    }
    if args.json {
        println!("{}", serde_json::to_string_pretty(&outcome)?);
        return Ok(());
    }
    print!("{}", table(&outcome.child, &model, Some(&outcome.parent)));
    if outcome.promoted {
        println!("promoted: wrote {}", args.out.display());
    } else {
        println!("no improvement on the holdout trace: {parent_file} stays current");
    }
    Ok(())
}

/// Every plan in `dir` by generation, with its parent and holdout speed.
pub fn lineage(dir: &Path) -> anyhow::Result<()> {
    let mut plans = Vec::new();
    for entry in std::fs::read_dir(dir).with_context(|| format!("reading {}", dir.display()))? {
        let path = entry?.path();
        if path.extension().is_none_or(|e| e != "json") {
            continue;
        }
        match Plan::read(&path) {
            Ok(plan) => {
                let file = path.file_name().unwrap_or_default().to_string_lossy();
                plans.push((file.into_owned(), plan));
            }
            Err(e) => eprintln!("skipping {}: {e:#}", path.display()),
        }
    }
    plans.sort_by(|a, b| (a.1.generation, &a.0).cmp(&(b.1.generation, &b.0)));
    print!("{}", lineage_table(&plans));
    Ok(())
}

fn lineage_table(plans: &[(String, Plan)]) -> String {
    let mut out = String::new();
    let _ = writeln!(
        out,
        "{:>3} {:<24} {:<24} {:<8} {:<8} {:>8} {:>15}",
        "gen", "plan", "parent", "planner", "trace", "tok/s", "expected tok/s"
    );
    for (file, plan) in plans {
        let (score, on) = match plan.fitness.holdout {
            Some(s) => (s, "holdout"),
            None => (plan.fitness.train, "train"),
        };
        let band = score.band.map_or_else(
            || "-".to_owned(),
            |[low, high]| format!("{low:.2}-{high:.2}"),
        );
        let _ = writeln!(
            out,
            "{:>3} {:<24} {:<24} {:<8} {:<8} {:>8.2} {:>15}",
            plan.generation,
            file,
            plan.parent.as_deref().unwrap_or("-"),
            plan.planner.name(),
            on,
            score.tokens_per_second,
            band
        );
    }
    out
}

pub fn export(plan: &Path, model: &Path, target: Target) -> anyhow::Result<()> {
    let plan = Plan::read(plan)?;
    let model = open(model)?;
    match target {
        Target::LlamaCpp => {
            let args = hotset_plan::llama_cpp(&plan, &model)?;
            let (score, on) = match plan.fitness.holdout {
                Some(s) => (s, "holdout"),
                None => (plan.fitness.train, "train"),
            };
            let mut line = format!(
                "# hotset plan for {}: predicted {:.2} tok/s on the {on} trace",
                plan.fast, score.tokens_per_second
            );
            if let Some([low, high]) = score.band {
                let _ = write!(line, ", expected {low:.2}-{high:.2}");
            }
            println!("{line}");
            let quoted: Vec<String> = args.iter().map(|a| quote(a)).collect();
            println!("{}", quoted.join(" "));
        }
        Target::PinList => {
            let list = hotset_plan::pin_list(&plan, &model)?;
            println!("{}", serde_json::to_string_pretty(&list)?);
        }
    }
    Ok(())
}

fn open(path: &Path) -> anyhow::Result<ModelLayout> {
    ModelLayout::open(path).with_context(|| format!("reading {}", path.display()))
}

/// `arg` quoted for POSIX shells where it needs quoting.
fn quote(arg: &str) -> String {
    if arg
        .chars()
        .all(|c| c.is_ascii_alphanumeric() || "-_./=".contains(c))
    {
        arg.to_owned()
    } else {
        format!("'{}'", arg.replace('\'', r"'\''"))
    }
}

/// The plan's scores next to the baseline's and, from `evolve`, the
/// parent's.
fn table(plan: &Plan, model: &ModelLayout, parent: Option<&Fitness>) -> String {
    let mut out = String::new();
    let expert_bytes = |block: u32| {
        model
            .moe_layers
            .iter()
            .find(|l| l.block == block)
            .map_or(0, hotset_model::MoeLayer::expert_bytes)
    };
    let (what, used) = match &plan.cache {
        Some(c) => (
            format!(
                "cache of {} experts, half-life {:.1}, admission {:.2}",
                c.slots.iter().sum::<u32>(),
                c.half_life,
                c.admit
            ),
            c.bytes(model),
        ),
        None => (
            format!("{} experts", plan.pinned.len()),
            plan.pinned.iter().map(|&(b, _)| expert_bytes(b)).sum(),
        ),
    };
    let _ = writeln!(
        out,
        "{} plan: {what}, {} of {} budget on `{}`, the rest {} `{}`",
        plan.planner.name(),
        bytes(used),
        bytes(plan.budget),
        plan.fast,
        match plan.semantics {
            Semantics::Bypass => "computed on",
            Semantics::Fetch => "fetched from",
        },
        plan.slow
    );
    if let Some(c) = &plan.cache {
        let slots: Vec<String> = model
            .moe_layers
            .iter()
            .zip(&c.slots)
            .map(|(l, s)| format!("{}:{s}", l.block))
            .collect();
        let _ = writeln!(out, "slots per block: {}", slots.join(" "));
    }
    let calibrated = plan.fitness.train.band.is_some();
    let _ = write!(
        out,
        "{:<16} {:<8} {:>10} {:>9} {:>8}",
        "placement", "trace", "tok/s", "hit rate", "of bound"
    );
    if calibrated {
        let _ = write!(out, " {:>15}", "expected tok/s");
    }
    out.push('\n');
    let mut rows = vec![("plan".to_owned(), "train", plan.fitness.train)];
    rows.extend(
        plan.fitness
            .holdout
            .map(|s| ("plan".to_owned(), "holdout", s)),
    );
    if let Some(p) = parent {
        rows.push(("parent".to_owned(), "train", p.train));
        rows.extend(p.holdout.map(|s| ("parent".to_owned(), "holdout", s)));
    }
    let b = &plan.fitness.baseline;
    let name = match plan.semantics {
        Semantics::Bypass => format!("--n-cpu-moe {}", b.n_cpu_moe),
        // Fetched, not computed: the same blocks, but not llama.cpp's speed.
        Semantics::Fetch => format!("pin blocks {}+", b.n_cpu_moe),
    };
    rows.push((name.clone(), "train", b.train));
    rows.extend(b.holdout.map(|s| (name, "holdout", s)));
    for (placement, trace, s) in rows {
        row(&mut out, &placement, trace, &s);
    }
    if !calibrated {
        let _ = writeln!(
            out,
            "uncalibrated: tok/s assumes the profile's bandwidths; record real runs with `hotset calibrate`"
        );
    }
    out
}

fn row(out: &mut String, placement: &str, trace: &str, s: &Score) {
    let _ = write!(
        out,
        "{placement:<16} {trace:<8} {:>10.2} {:>8.2}% {:>7.1}%",
        s.tokens_per_second,
        100.0 * s.hit_rate,
        100.0 * s.of_bound
    );
    if let Some([low, high]) = s.band {
        let _ = write!(out, " {:>15}", format!("{low:.2}-{high:.2}"));
    }
    out.push('\n');
}

#[cfg(test)]
mod tests {
    use super::quote;

    #[test]
    fn quoting_keeps_plain_args_and_wraps_regexes() {
        assert_eq!(quote("-ngl"), "-ngl");
        assert_eq!(quote(r"blk\.(1|2)\.x=CPU"), r"'blk\.(1|2)\.x=CPU'");
        assert_eq!(quote("it's"), r"'it'\''s'");
    }
}
