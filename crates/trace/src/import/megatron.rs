//! Importer for Megatron-Core router traces (`router_trace_rank{N}.jsonl`).
//!
//! Each record holds the top-k expert ids of all tokens of one forward step
//! in one layer. The records carry no sequence id or position, so the
//! importer assumes one sequence with batch size 1 and no pipeline
//! parallelism: steps are taken in file order, positions are consecutive,
//! every step is one micro-batch, and `layer` is the GGUF block index.
//! Steps with more than one token are prefill and must precede the
//! single-token decode steps. Multi-token-prediction (`mtp`) records are
//! skipped.

use std::path::Path;

use hotset_model::ModelLayout;
use serde::Deserialize;

use super::{check_width, lines, slot};
use crate::{Error, Meta, Phase, Provenance, Sequence, Tokens, Trace};

#[derive(Deserialize)]
struct Record {
    step: u64,
    stage: String,
    block: String,
    layer: u32,
    num_tokens: usize,
    top_indices: Vec<Vec<i64>>,
}

/// One forward step: per MoE layer, the expert ids of each token.
struct Step {
    id: u64,
    layers: Vec<Option<Vec<Vec<u16>>>>,
}

/// Imports the decoder records of one rank's trace file.
pub fn import(path: &Path, model: &ModelLayout) -> Result<Trace, Error> {
    let fail = |line: usize, reason: String| Error::Malformed {
        what: "Megatron router trace",
        reason: format!("{} line {line}: {reason}", path.display()),
    };
    let mut tokens = Tokens::new(model.moe_layers.len());
    let mut step: Option<Step> = None;
    for line in lines(path)? {
        let (n, line) = line?;
        let r: Record = serde_json::from_str(&line).map_err(|e| fail(n, e.to_string()))?;
        match (r.block.as_str(), r.stage.as_str()) {
            ("mtp", _) => continue,
            ("decoder", "pre_dispatch") => {}
            (block, stage) => {
                return Err(Error::Unsupported(format!(
                    "{} line {n}: block `{block}` stage `{stage}`",
                    path.display()
                )));
            }
        }
        if step.as_ref().is_some_and(|s| s.id != r.step) {
            let done = step.take().expect("checked above");
            if r.step < done.id {
                return Err(fail(n, format!("step {} follows step {}", r.step, done.id)));
            }
            flush(done, model, &mut tokens)?;
        }
        let s = step.get_or_insert_with(|| Step {
            id: r.step,
            layers: vec![None; model.moe_layers.len()],
        });
        let at = slot(model, r.layer)?;
        if s.layers[at].is_some() {
            return Err(fail(
                n,
                format!("step {} routes layer {} twice", r.step, r.layer),
            ));
        }
        if r.top_indices.len() != r.num_tokens {
            return Err(fail(
                n,
                format!(
                    "num_tokens {} but {} rows",
                    r.num_tokens,
                    r.top_indices.len()
                ),
            ));
        }
        let mut rows = Vec::with_capacity(r.num_tokens);
        for row in &r.top_indices {
            check_width(model, at, row.len())?;
            rows.push(
                row.iter()
                    .map(|&e| u16::try_from(e))
                    .collect::<Result<_, _>>()
                    .map_err(|_| fail(n, "expert id outside 0..65535".into()))?,
            );
        }
        s.layers[at] = Some(rows);
    }
    let last = step.ok_or_else(|| fail(1, "the file has no decoder records".into()))?;
    flush(last, model, &mut tokens)?;

    let mut meta = Meta::for_model(
        model,
        Provenance::Runtime,
        "megatron-core router trace".into(),
    );
    meta.sequences = vec![Sequence::default()];
    let trace = Trace { meta, tokens };
    trace.validate()?;
    Ok(trace)
}

/// Appends the tokens of a complete step.
fn flush(step: Step, model: &ModelLayout, tokens: &mut Tokens) -> Result<(), Error> {
    let mut layers = Vec::with_capacity(step.layers.len());
    for (rows, l) in step.layers.into_iter().zip(&model.moe_layers) {
        layers.push(rows.ok_or_else(|| {
            Error::Invalid(format!(
                "step {} has no record for layer {}; traces of pipeline-parallel runs are not supported",
                step.id, l.block
            ))
        })?);
    }
    let n = layers[0].len();
    if n == 0 || layers.iter().any(|rows| rows.len() != n) {
        return Err(Error::Invalid(format!(
            "step {} routes no tokens or different token counts in different layers",
            step.id
        )));
    }
    let first = tokens.is_empty();
    let phase = if first || n > 1 {
        Phase::Prefill
    } else {
        Phase::Decode
    };
    if phase == Phase::Prefill && tokens.phase.last() == Some(&Phase::Decode) {
        return Err(Error::Unsupported(format!(
            "step {} routes {n} tokens after decode steps; traces of batched requests cannot be split into sequences",
            step.id
        )));
    }
    let ubatch = tokens.ubatch.last().map_or(0, |u| u + 1);
    for i in 0..n {
        let pos = u32::try_from(tokens.len())
            .map_err(|_| Error::Unsupported("traces longer than 2^32 tokens".into()))?;
        tokens.push(
            0,
            pos,
            phase,
            ubatch,
            layers.iter().map(|rows| rows[i].as_slice()),
        );
    }
    Ok(())
}
