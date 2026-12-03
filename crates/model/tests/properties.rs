//! Invariants of the reader over random synthetic models and corrupted bytes.

use hotset_model::{Error, ModelLayout};
use hotset_synth::{Gguf, Moe, TensorType};
use proptest::prelude::*;

const TYPES: [TensorType; 7] = [
    TensorType::F16,
    TensorType::BF16,
    TensorType::Q8_0,
    TensorType::Q4_K,
    TensorType::Q6_K,
    TensorType::MXFP4,
    UNKNOWN,
];

/// A type the reader has no table entry for, sized from the gap to the next tensor.
const UNKNOWN: TensorType = TensorType::custom(200, 32, 21);

fn model() -> impl Strategy<Value = Gguf> {
    (
        1..4u32,
        0..3u32,
        1..10u32,
        1..3u32,
        any::<bool>(),
        any::<bool>(),
        (0..TYPES.len(), 0..TYPES.len()),
        prop::sample::select(vec![None, Some(32), Some(64), Some(256), Some(4096)]),
        2..4u32,
    )
        .prop_map(
            |(blocks, dense, experts, ff, fused, shared, (gu, dn), alignment, version)| {
                let gguf = Moe {
                    blocks,
                    dense_leading: dense.min(blocks - 1),
                    experts,
                    top_k: experts.min(2),
                    // K-quants need multiples of 256 along each row.
                    embd: 256,
                    ff: ff * 256,
                    fused_gate_up: fused,
                    shared_expert: shared,
                    gate_up: TYPES[gu],
                    down: TYPES[dn],
                    ..Moe::default()
                }
                .gguf()
                .version(version);
                match alignment {
                    Some(a) => gguf.alignment(a),
                    None => gguf,
                }
            },
        )
}

proptest! {
    #[test]
    fn expert_slices_tile_each_stacked_tensor(gguf in model()) {
        let written = gguf.layout();
        let data_len = written.file_len - written.data_start;
        // Unknown types may be sized up to the next tensor, padding included.
        let padded = |offset: u64| {
            written.tensors.iter().map(|p| p.offset).filter(|&o| o > offset).min().unwrap_or(data_len)
                - offset
        };
        let unknown = gguf.tensors().iter().any(|t| t.ty == UNKNOWN);

        let layout = ModelLayout::from_bytes(&[&gguf.to_bytes()]).unwrap();

        let total: u64 = written.tensors.iter().map(|p| p.size).sum();
        let read = layout.dense_bytes + layout.expert_bytes();
        if unknown {
            let bound: u64 = written.tensors.iter().map(|p| padded(p.offset)).sum();
            prop_assert!((total..=bound).contains(&read), "{read} outside {total}..={bound}");
        } else {
            prop_assert_eq!(read, total);
        }
        for layer in &layout.moe_layers {
            for part in &layer.parts {
                let name = format!("blk.{}.ffn_{}_exps.weight", layer.block, part.kind);
                let placed = written.tensors.iter().find(|p| p.name == name).unwrap();
                let stacked = part.expert_stride * u64::from(layer.n_experts);
                prop_assert_eq!(part.tensor_offset, written.data_start + placed.offset);
                if part.size_derived {
                    prop_assert!((placed.size..=padded(placed.offset)).contains(&stacked));
                } else {
                    prop_assert_eq!(stacked, placed.size);
                }
            }
        }
    }

    #[test]
    fn corrupted_files_give_errors_not_panics(
        gguf in model(),
        flips in prop::collection::vec((any::<prop::sample::Index>(), any::<u8>()), 1..8),
        cut in any::<prop::sample::Index>(),
    ) {
        let mut bytes = gguf.to_bytes();
        // Corrupt only the header region, where the parser looks.
        let header = usize::try_from(gguf.layout().data_start).unwrap();
        for (at, value) in flips {
            bytes[at.index(header)] = value;
        }
        bytes.truncate(cut.index(bytes.len() + 1));

        match ModelLayout::from_bytes(&[&bytes]) {
            Ok(_) | Err(Error::Truncated { .. } | Error::Malformed(_) | Error::NotGguf(_)
                | Error::Version(_) | Error::MissingKey(_) | Error::Mismatch(_)) => {}
            Err(other) => prop_assert!(false, "unexpected error {other}"),
        }
    }
}
