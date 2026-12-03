//! Importer for moe-speed-of-light trace directories.
//!
//! A directory holds `meta.json`, `domains.json`, `seq_lens.npy` and one
//! `layer{block:03}.npy` of shape `(tokens, top_k)` per MoE layer, with the
//! sequences concatenated. Prompt lengths come from the tokenized corpus,
//! `tok_<model>.jsonl`, one `{"domain", "ids", "prompt_len"}` row per
//! sequence. The traces are teacher-forced: answer tokens come from the
//! dataset, so they are imported as decode tokens with provenance
//! `teacher_forced`.

use std::collections::BTreeMap;
use std::path::Path;

use hotset_model::ModelLayout;
use serde::Deserialize;
use serde::de::IgnoredAny;

use super::{check_width, lines, npy, open, slot};
use crate::{Error, Meta, Phase, Provenance, Sequence, Tokens, Trace};

#[derive(Deserialize)]
struct DirMeta {
    #[serde(default)]
    repo: Option<String>,
    n_seqs: usize,
    n_tokens: usize,
    layers: BTreeMap<String, DirLayer>,
}

#[derive(Deserialize)]
struct DirLayer {
    top_k: u32,
    num_experts: u32,
}

#[derive(Deserialize)]
struct CorpusRow {
    ids: Vec<IgnoredAny>,
    prompt_len: usize,
}

/// Imports the trace directory `dir` with prompt lengths from `corpus`.
pub fn import(dir: &Path, corpus: &Path, model: &ModelLayout) -> Result<Trace, Error> {
    let meta: DirMeta = json(&dir.join("meta.json"))?;
    let domains: Vec<String> = json(&dir.join("domains.json"))?;
    if domains.len() != meta.n_seqs {
        return Err(Error::Invalid(format!(
            "domains.json lists {} domains for {} sequences",
            domains.len(),
            meta.n_seqs
        )));
    }

    let seq_lens = npy::read(&dir.join("seq_lens.npy"))?;
    let seq_lens: Vec<usize> = seq_lens
        .values
        .iter()
        .map(|&n| usize::try_from(n).ok().filter(|&n| n > 0))
        .collect::<Option<_>>()
        .filter(|lens: &Vec<usize>| lens.len() == meta.n_seqs)
        .ok_or_else(|| {
            Error::Invalid(format!(
                "seq_lens.npy must hold {} positive lengths",
                meta.n_seqs
            ))
        })?;
    let total = seq_lens.iter().try_fold(0usize, |a, &n| a.checked_add(n));
    if total != Some(meta.n_tokens) {
        return Err(Error::Invalid(format!(
            "sequence lengths add up to {}, meta.json says {} tokens",
            total.map_or_else(|| "more than usize::MAX".into(), |t| t.to_string()),
            meta.n_tokens
        )));
    }

    let mut prompt_lens = Vec::with_capacity(meta.n_seqs);
    for line in lines(corpus)? {
        let (n, line) = line?;
        let row: CorpusRow = serde_json::from_str(&line).map_err(|e| Error::Malformed {
            what: "tokenized corpus",
            reason: format!("{} line {n}: {e}", corpus.display()),
        })?;
        let i = prompt_lens.len();
        let len = *seq_lens.get(i).ok_or_else(|| {
            Error::Invalid(format!(
                "the corpus has more rows than the trace's {} sequences",
                meta.n_seqs
            ))
        })?;
        if len != row.ids.len() || row.prompt_len > len {
            return Err(Error::Invalid(format!(
                "corpus row {} has {} tokens and prompt length {}, the trace has {len} tokens for that sequence",
                i + 1,
                row.ids.len(),
                row.prompt_len
            )));
        }
        prompt_lens.push(row.prompt_len);
    }
    if prompt_lens.len() != meta.n_seqs {
        return Err(Error::Invalid(format!(
            "the corpus has {} rows for {} sequences",
            prompt_lens.len(),
            meta.n_seqs
        )));
    }

    let mut blocks = Vec::with_capacity(meta.layers.len());
    for (key, l) in &meta.layers {
        let block = key.parse().map_err(|_| {
            Error::Invalid(format!("meta.json layer key `{key}` is not a block index"))
        })?;
        let s = slot(model, block)?;
        let m = &model.moe_layers[s];
        if l.num_experts != m.n_experts {
            return Err(Error::Model(format!(
                "block {block} has {} experts in the trace, {} in the model",
                l.num_experts, m.n_experts
            )));
        }
        check_width(model, s, l.top_k as usize)?;
        blocks.push(block);
    }
    if blocks.len() != model.moe_layers.len() {
        return Err(Error::Model(format!(
            "the trace covers {} of the model's {} MoE layers",
            blocks.len(),
            model.moe_layers.len()
        )));
    }

    let mut tokens = Tokens::new(model.moe_layers.len());
    for (column, l) in tokens.experts.iter_mut().zip(&model.moe_layers) {
        let file = dir.join(format!("layer{:03}.npy", l.block));
        let a = npy::read(&file)?;
        if a.shape != [meta.n_tokens, l.top_k as usize] {
            return Err(Error::Invalid(format!(
                "{} has shape {:?}, expected [{}, {}]",
                file.display(),
                a.shape,
                meta.n_tokens,
                l.top_k
            )));
        }
        *column = a
            .values
            .iter()
            .map(|&e| u16::try_from(e))
            .collect::<Result<_, _>>()
            .map_err(|_| {
                Error::Invalid(format!(
                    "{} holds an expert id outside 0..65535",
                    file.display()
                ))
            })?;
    }

    let mut next_ubatch = 0;
    for (seq, (&len, &prompt)) in (0u32..).zip(seq_lens.iter().zip(&prompt_lens)) {
        let prompt_ubatch = next_ubatch;
        next_ubatch += u32::from(prompt > 0);
        for pos in 0..len {
            let (phase, ubatch) = if pos < prompt {
                (Phase::Prefill, prompt_ubatch)
            } else {
                next_ubatch += 1;
                (Phase::Decode, next_ubatch - 1)
            };
            tokens.seq.push(seq);
            tokens.pos.push(
                u32::try_from(pos)
                    .map_err(|_| Error::Invalid("a sequence is longer than 2^32 tokens".into()))?,
            );
            tokens.phase.push(phase);
            tokens.ubatch.push(ubatch);
        }
    }

    let source = match &meta.repo {
        Some(repo) => format!("moe-speed-of-light ({repo})"),
        None => "moe-speed-of-light".into(),
    };
    let mut meta = Meta::for_model(model, Provenance::TeacherForced, source);
    meta.sequences = domains
        .into_iter()
        .map(|d| Sequence { domain: Some(d) })
        .collect();
    let trace = Trace { meta, tokens };
    trace.validate()?;
    Ok(trace)
}

fn json<T: for<'de> Deserialize<'de>>(path: &Path) -> Result<T, Error> {
    serde_json::from_reader(open(path)?).map_err(|e| Error::Malformed {
        what: "trace directory",
        reason: format!("{}: {e}", path.display()),
    })
}
