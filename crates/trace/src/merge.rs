use crate::{Error, Trace};

/// Joins traces of the same model into one, keeping each input's sequences
/// apart.
///
/// Fingerprint, architecture, layers and provenance must agree. Sequence
/// and micro-batch ids are renumbered after those of the earlier inputs;
/// the other metadata comes from the first trace, the prompt set hash only
/// when all inputs share it.
pub fn merge(traces: &[Trace]) -> Result<Trace, Error> {
    let Some(first) = traces.first() else {
        return Err(Error::Invalid("no traces to merge".into()));
    };
    let mut merged = Trace {
        meta: first.meta.clone(),
        tokens: crate::Tokens::new(first.meta.layers.len()),
    };
    merged.meta.sequences.clear();
    for (i, t) in traces.iter().enumerate() {
        t.validate()?;
        let (a, b) = (&first.meta, &t.meta);
        let differs = [
            (a.fingerprint != b.fingerprint, "model fingerprint"),
            (a.arch != b.arch, "architecture"),
            (a.layers != b.layers, "layers"),
            (a.provenance != b.provenance, "provenance"),
        ];
        if let Some((_, what)) = differs.iter().find(|d| d.0) {
            return Err(Error::Invalid(format!(
                "trace {} differs from trace 1 in its {what}; merge only traces of one model recorded the same way",
                i + 1
            )));
        }
        if b.prompt_set_hash != merged.meta.prompt_set_hash {
            merged.meta.prompt_set_hash = None;
        }
        let seq_base = u32::try_from(merged.meta.sequences.len())
            .map_err(|_| Error::Invalid("more than 2^32 sequences".into()))?;
        let ubatch_base = merged.tokens.ubatch.iter().max().map_or(0, |u| u + 1);
        merged.meta.sequences.extend(b.sequences.iter().cloned());
        let mut tokens = t.tokens.clone();
        for (seq, ubatch) in tokens.seq.iter_mut().zip(&mut tokens.ubatch) {
            *seq = seq.checked_add(seq_base).ok_or_else(overflow)?;
            *ubatch = ubatch.checked_add(ubatch_base).ok_or_else(overflow)?;
        }
        merged.tokens.append(tokens);
    }
    Ok(merged)
}

fn overflow() -> Error {
    Error::Invalid("merged sequence or micro-batch ids exceed 2^32".into())
}
