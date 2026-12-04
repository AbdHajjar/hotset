use std::fs::File;
use std::io::{BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};

use anyhow::{Context as _, bail};
use clap::ValueEnum;
use hotset_model::ModelLayout;
use hotset_trace::import::{cachelab, megatron, mosl};
use hotset_trace::{Trace, hst, jsonl};

/// Formats `hotset import` reads.
#[derive(Clone, Copy, ValueEnum)]
pub enum Source {
    /// A moe-speed-of-light trace directory; needs `--tokens`.
    Mosl,
    /// moe-cache-lab routing JSONL files, one sequence per file.
    Cachelab,
    /// One Megatron-Core `router_trace_rank*.jsonl` file.
    Megatron,
    /// A JSONL trace written by `hotset export-jsonl`.
    Jsonl,
}

pub fn import(
    from: Source,
    inputs: &[PathBuf],
    model_path: &Path,
    tokens: Option<&Path>,
    out: &Path,
) -> anyhow::Result<()> {
    let model = ModelLayout::open(model_path)
        .with_context(|| format!("reading {}", model_path.display()))?;
    let single = || match inputs {
        [one] => Ok(one.as_path()),
        _ => bail!("this format takes exactly one input"),
    };
    if tokens.is_some() && !matches!(from, Source::Mosl) {
        bail!("--tokens applies to moe-speed-of-light traces only");
    }
    let trace = match from {
        Source::Mosl => {
            let tokens = tokens.context("moe-speed-of-light traces need --tokens")?;
            mosl::import(single()?, tokens, &model)?
        }
        Source::Cachelab => cachelab::import(inputs, &model)?,
        Source::Megatron => megatron::import(single()?, &model)?,
        Source::Jsonl => {
            let path = single()?;
            let file = File::open(path).with_context(|| format!("reading {}", path.display()))?;
            jsonl::read(BufReader::new(file))?
        }
    };
    trace.check_model(&model)?;
    hst::write(out, &trace)?;
    println!(
        "{} tokens in {} sequences over {} MoE layers written to {}",
        trace.tokens.len(),
        trace.meta.sequences.len(),
        trace.meta.layers.len(),
        out.display()
    );
    Ok(())
}

pub fn analyze(path: &Path, json: bool) -> anyhow::Result<()> {
    let report = hotset_trace::analyze::analyze(&hst::read(path)?);
    if json {
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else {
        print!("{report}");
    }
    Ok(())
}

pub fn merge(paths: &[PathBuf], out: &Path) -> anyhow::Result<()> {
    let traces = paths
        .iter()
        .map(|p| hst::read(p).with_context(|| format!("reading {}", p.display())))
        .collect::<anyhow::Result<Vec<_>>>()?;
    let merged = hotset_trace::merge(&traces)?;
    hst::write(out, &merged)?;
    println!(
        "{} sequences, {} tokens",
        merged.meta.sequences.len(),
        merged.tokens.len()
    );
    Ok(())
}

pub fn split(path: &Path, every: u32, train: &Path, holdout: &Path) -> anyhow::Result<()> {
    split_read(&hst::read(path)?, path, every, train, holdout)
}

/// Splits `trace`, already read from `path`, so a caller that checked it
/// need not read a large trace twice.
pub fn split_read(
    trace: &Trace,
    path: &Path,
    every: u32,
    train: &Path,
    holdout: &Path,
) -> anyhow::Result<()> {
    let input = path
        .canonicalize()
        .with_context(|| format!("reading {}", path.display()))?;
    if train == holdout {
        bail!(
            "{} is both the train and the holdout output; name two files",
            train.display()
        );
    }
    for out in [train, holdout] {
        if out.canonicalize().is_ok_and(|out| out == input) {
            bail!(
                "{} is both the trace to split and an output of the split; move the trace or write the split elsewhere",
                out.display()
            );
        }
    }
    let (a, b) = hotset_trace::split(trace, every)?;
    hst::write(train, &a)?;
    hst::write(holdout, &b)?;
    let summary = |t: &Trace| {
        format!(
            "{} sequences, {} tokens",
            t.meta.sequences.len(),
            t.tokens.len()
        )
    };
    println!("train {}; holdout {}", summary(&a), summary(&b));
    Ok(())
}

pub fn export_jsonl(path: &Path, out: Option<&Path>) -> anyhow::Result<()> {
    let trace = hst::read(path)?;
    let sink: Box<dyn Write> = match out {
        Some(out) => {
            Box::new(File::create(out).with_context(|| format!("creating {}", out.display()))?)
        }
        None => Box::new(std::io::stdout().lock()),
    };
    let mut w = BufWriter::new(sink);
    jsonl::write(&mut w, &trace)?;
    w.flush()?;
    Ok(())
}
