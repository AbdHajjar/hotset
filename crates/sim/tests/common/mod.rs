//! Trace and layout fixtures shared by the replay and timed tests.

use hotset_model::{ExpertPart, GgmlType, MoeLayer, PartKind};
use hotset_trace::{LayerMeta, Meta, Phase, Provenance, Tokens, Trace};
use proptest::prelude::*;

/// A trace whose tokens are `(phase, ubatch, experts per layer)`.
pub fn trace(experts: &[u32], top_k: u32, tokens: &[(Phase, u32, Vec<Vec<u16>>)]) -> Trace {
    let mut columns = Tokens::new(experts.len());
    for (pos, (phase, ubatch, ids)) in (0u32..).zip(tokens) {
        columns.push(0, pos, *phase, *ubatch, ids.iter().map(Vec::as_slice));
    }
    Trace {
        meta: Meta {
            fingerprint: None,
            arch: None,
            layers: (0u32..)
                .zip(experts)
                .map(|(block, &experts)| LayerMeta {
                    block,
                    experts,
                    top_k,
                })
                .collect(),
            provenance: Provenance::TeacherForced,
            source: "test".into(),
            engine: None,
            sampler: None,
            prompt_set_hash: None,
            created_unix: None,
            sequences: vec![Default::default()],
        },
        tokens: columns,
    }
}

/// One decode token per step, one layer.
pub fn stream(experts: u32, steps: &[Vec<u16>]) -> Trace {
    let k = u32::try_from(steps.first().map_or(1, Vec::len)).unwrap();
    let tokens: Vec<_> = (0u32..)
        .zip(steps)
        .map(|(t, ids)| (Phase::Decode, t, vec![ids.clone()]))
        .collect();
    trace(&[experts], k, &tokens)
}

/// A one-part MoE layer whose experts are `expert_stride` bytes.
pub fn layer(block: u32, n_experts: u32, expert_stride: u64) -> MoeLayer {
    MoeLayer {
        block,
        n_experts,
        top_k: 1,
        parts: vec![ExpertPart {
            kind: PartKind::Gate,
            file: 0,
            tensor_offset: 0,
            expert_stride,
            dtype: GgmlType(0),
            size_derived: false,
        }],
    }
}

/// `(universe, slots, steps)` with `k` distinct experts per step.
pub fn small_stream() -> impl Strategy<Value = (usize, usize, Vec<Vec<u16>>)> {
    (2usize..=5, 1usize..=3, 0usize..=3).prop_flat_map(|(universe, k, slots)| {
        let k = k.min(universe);
        let ids: Vec<u16> = (0..u16::try_from(universe).unwrap()).collect();
        let step = proptest::sample::subsequence(ids, k);
        (
            Just(universe),
            Just(slots),
            proptest::collection::vec(step, 1..=8),
        )
    })
}
