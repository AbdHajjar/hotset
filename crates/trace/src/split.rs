use std::collections::HashMap;

use crate::{Error, Tokens, Trace};

/// Splits `trace` by whole sequences into a train and a holdout part.
///
/// Within each domain, every `every`-th sequence in trace order goes to the
/// holdout, so both parts keep the domain mix and the split is reproducible.
pub fn split(trace: &Trace, every: u32) -> Result<(Trace, Trace), Error> {
    trace.validate()?;
    let mut seen: HashMap<Option<&str>, u32> = HashMap::new();
    // Per sequence: holdout or not, and its index in that part.
    let mut target = Vec::with_capacity(trace.meta.sequences.len());
    let mut parts = [trace.meta.clone(), trace.meta.clone()];
    for p in &mut parts {
        p.sequences.clear();
    }
    for s in &trace.meta.sequences {
        let n = seen.entry(s.domain.as_deref()).or_default();
        *n += 1;
        let holdout = usize::from(n.is_multiple_of(every));
        let index = u32::try_from(parts[holdout].sequences.len()).expect("sequence ids fit in u32");
        target.push((holdout, index));
        parts[holdout].sequences.push(s.clone());
    }
    if let Some(empty) = parts.iter().position(|p| p.sequences.is_empty()) {
        return Err(Error::Invalid(format!(
            "holding out every {every}-th sequence per domain leaves the {} part empty",
            ["train", "holdout"][empty]
        )));
    }

    let layers = trace.meta.layers.len();
    let mut tokens = [Tokens::new(layers), Tokens::new(layers)];
    let t = &trace.tokens;
    for i in 0..t.len() {
        let (part, seq) = target[t.seq[i] as usize];
        tokens[part].push(
            seq,
            t.pos[i],
            t.phase[i],
            t.ubatch[i],
            (0..layers).map(|l| trace.experts(l, i)),
        );
    }
    let [train_meta, holdout_meta] = parts;
    let [train_tokens, holdout_tokens] = tokens;
    Ok((
        Trace {
            meta: train_meta,
            tokens: train_tokens,
        },
        Trace {
            meta: holdout_meta,
            tokens: holdout_tokens,
        },
    ))
}
