//! Locality statistics of a trace, per layer, over decode tokens.

use std::fmt;

use serde::Serialize;

use crate::{Phase, Provenance, Trace};

/// Token distances at which reuse is measured.
pub const REUSE_WINDOWS: [u32; 4] = [1, 4, 16, 64];

/// Locality statistics of a whole trace.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Report {
    /// Tokens in the trace.
    pub tokens: usize,
    /// Decode tokens, the ones the statistics cover.
    pub decode_tokens: usize,
    /// Sequences in the trace.
    pub sequences: usize,
    /// How the tokens were produced.
    pub provenance: Provenance,
    /// One entry per traced layer.
    pub layers: Vec<LayerReport>,
}

/// Locality statistics of one layer; ratios are NaN without decode tokens.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct LayerReport {
    /// GGUF block index.
    pub block: u32,
    /// Routed experts in the layer.
    pub experts: u32,
    /// Experts selected per token.
    pub top_k: u32,
    /// Expert selections made by decode tokens.
    pub accesses: u64,
    /// For each of [`REUSE_WINDOWS`], the share of selections whose expert the
    /// same sequence selected within that many previous tokens.
    pub reuse: [f64; REUSE_WINDOWS.len()],
    /// Share of selections that go to the most selected tenth of the experts.
    pub top_tenth_share: f64,
    /// Entropy of the expert selection frequencies relative to a uniform
    /// distribution: 1 means every expert is selected equally often.
    pub entropy: f64,
}

/// Computes per-layer locality statistics of `trace`, which must be valid.
pub fn analyze(trace: &Trace) -> Report {
    let t = &trace.tokens;
    // Token indices grouped by sequence, in trace order within each, so one
    // per-expert table serves all sequences.
    let mut order: Vec<usize> = (0..t.len()).collect();
    order.sort_by_key(|&i| t.seq[i]);
    let layers = trace
        .meta
        .layers
        .iter()
        .enumerate()
        .map(|(li, l)| {
            let n_experts = l.experts as usize;
            let mut counts = vec![0u64; n_experts];
            let mut hits = [0u64; REUSE_WINDOWS.len()];
            // Per expert: the sequence and the 1-based ordinal within it of
            // the token that last selected it.
            let mut last = vec![(u32::MAX, 0u32); n_experts];
            let (mut seq, mut seen) = (u32::MAX, 0u32);
            for &i in &order {
                if t.seq[i] != seq {
                    (seq, seen) = (t.seq[i], 0);
                }
                seen += 1;
                let ids = trace.experts(li, i);
                if t.phase[i] == Phase::Decode {
                    for &e in ids {
                        counts[usize::from(e)] += 1;
                        let (s, prev) = last[usize::from(e)];
                        for (hit, &d) in hits.iter_mut().zip(&REUSE_WINDOWS) {
                            *hit += u64::from(s == seq && seen - prev <= d);
                        }
                    }
                }
                for &e in ids {
                    last[usize::from(e)] = (seq, seen);
                }
            }
            let accesses: u64 = counts.iter().sum();
            let share = |n: u64| n as f64 / accesses as f64;
            counts.sort_unstable_by(|a, b| b.cmp(a));
            let top_tenth = counts[..n_experts.div_ceil(10)].iter().sum();
            let entropy = if n_experts == 1 {
                1.0
            } else {
                let h: f64 = counts
                    .iter()
                    .filter(|&&c| c > 0)
                    .map(|&c| -share(c) * share(c).ln())
                    .sum();
                h / (n_experts as f64).ln()
            };
            LayerReport {
                block: l.block,
                experts: l.experts,
                top_k: l.top_k,
                accesses,
                reuse: hits.map(share),
                top_tenth_share: share(top_tenth),
                entropy: if accesses == 0 { f64::NAN } else { entropy },
            }
        })
        .collect();
    Report {
        tokens: t.len(),
        decode_tokens: t.phase.iter().filter(|&&p| p == Phase::Decode).count(),
        sequences: trace.meta.sequences.len(),
        provenance: trace.meta.provenance,
        layers,
    }
}

impl fmt::Display for Report {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let provenance = serde_json::to_value(self.provenance).expect("enum serializes");
        writeln!(
            f,
            "{} tokens ({} decode) in {} sequences, provenance {}",
            self.tokens,
            self.decode_tokens,
            self.sequences,
            provenance.as_str().unwrap_or_default()
        )?;
        writeln!(
            f,
            "reuse@d: share of decode selections whose expert the same sequence selected in the previous d tokens"
        )?;
        writeln!(
            f,
            "{:>5} {:>7} {:>5} {:>9} {:>8} {:>8} {:>8} {:>8} {:>7} {:>7}",
            "block",
            "experts",
            "top_k",
            "accesses",
            "reuse@1",
            "reuse@4",
            "reuse@16",
            "reuse@64",
            "top10%",
            "entropy"
        )?;
        for l in &self.layers {
            let [r1, r4, r16, r64] = l.reuse.map(Ratio);
            writeln!(
                f,
                "{:>5} {:>7} {:>5} {:>9} {r1:>8} {r4:>8} {r16:>8} {r64:>8} {:>7} {:>7}",
                l.block,
                l.experts,
                l.top_k,
                l.accesses,
                Ratio(l.top_tenth_share),
                Ratio(l.entropy)
            )?;
        }
        Ok(())
    }
}

/// A ratio with three decimals, or `-` when undefined.
struct Ratio(f64);

impl fmt::Display for Ratio {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.0.is_nan() {
            f.pad("-")
        } else {
            f.pad(&format!("{:.3}", self.0))
        }
    }
}
