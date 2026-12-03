//! Specification of the synthetic GGUF writer.

use std::fs;
use std::path::PathBuf;

use hotset_synth::{Gguf, Moe, TensorType, Value, expected_byte};

fn u32_at(bytes: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap())
}

fn u64_at(bytes: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(bytes[at..at + 8].try_into().unwrap())
}

fn scratch_dir(test: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("hotset-synth-{}-{test}", std::process::id()));
    fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn header_counts_match_declaration() {
    let gguf = Gguf::new()
        .kv("general.architecture", "test")
        .kv("answer", Value::Array(vec![Value::I64(4), Value::I64(2)]))
        .tensor("a", &[8], TensorType::F32)
        .tensor("b", &[32, 2], TensorType::Q8_0);

    let bytes = gguf.to_bytes();

    assert_eq!(&bytes[..4], b"GGUF");
    assert_eq!(u32_at(&bytes, 4), 3);
    assert_eq!(u64_at(&bytes, 8), 2, "tensor count");
    assert_eq!(u64_at(&bytes, 16), 2, "kv count");
}

#[test]
fn version_two_only_changes_the_version_field() {
    let v3 = Gguf::new().tensor("a", &[4], TensorType::F32).to_bytes();
    let v2 = Gguf::new()
        .version(2)
        .tensor("a", &[4], TensorType::F32)
        .to_bytes();

    assert_eq!(u32_at(&v2, 4), 2);
    assert_eq!(v2[8..], v3[8..]);
}

#[test]
fn data_section_and_tensors_are_aligned() {
    for alignment in [None, Some(64), Some(4096)] {
        let mut gguf = Gguf::new().tensor("odd", &[3], TensorType::F32).tensor(
            "next",
            &[32],
            TensorType::Q8_0,
        );
        if let Some(a) = alignment {
            gguf = gguf.alignment(a);
        }
        let align = u64::from(alignment.unwrap_or(32));

        let layout = gguf.layout();

        assert_eq!(layout.data_start % align, 0);
        for p in &layout.tensors {
            assert_eq!(p.offset % align, 0, "{} at {}", p.name, p.offset);
        }
        assert_eq!(gguf.to_bytes().len() as u64, layout.file_len);
    }
}

#[test]
fn tensor_data_follows_expected_byte() {
    let gguf =
        Gguf::new()
            .tensor("first", &[5], TensorType::F32)
            .tensor("second", &[64], TensorType::F16);
    let bytes = gguf.to_bytes();
    let layout = gguf.layout();

    for p in &layout.tensors {
        let start = usize::try_from(layout.data_start + p.offset).unwrap();
        let data = &bytes[start..start + usize::try_from(p.size).unwrap()];
        let expected: Vec<u8> = (0..p.size).map(|pos| expected_byte(&p.name, pos)).collect();
        assert_eq!(data, expected.as_slice(), "{}", p.name);
    }
}

#[test]
fn unknown_types_use_their_declared_geometry() {
    let odd = TensorType::custom(200, 16, 7);
    let gguf = Gguf::new().tensor("odd", &[32, 3], odd);

    assert_eq!(gguf.layout().tensors[0].size, 2 * 3 * 7);
}

#[test]
#[should_panic(expected = "multiple of the block size")]
fn rows_must_fill_whole_blocks() {
    let _ = Gguf::new().tensor("bad", &[100], TensorType::Q4_K);
}

#[test]
fn moe_blocks_get_router_and_stacked_experts() {
    let gguf = Moe {
        blocks: 3,
        dense_leading: 1,
        experts: 4,
        ..Moe::default()
    }
    .gguf();
    let names: Vec<&str> = gguf.tensors().iter().map(|t| t.name.as_str()).collect();

    assert!(names.contains(&"blk.0.ffn_up.weight"));
    assert!(!names.contains(&"blk.0.ffn_up_exps.weight"));
    for b in 1..3 {
        for part in [
            "ffn_gate_inp",
            "ffn_gate_exps",
            "ffn_up_exps",
            "ffn_down_exps",
        ] {
            assert!(
                names.contains(&format!("blk.{b}.{part}.weight").as_str()),
                "blk.{b}.{part}"
            );
        }
    }
    let up = gguf
        .tensors()
        .iter()
        .find(|t| t.name == "blk.1.ffn_up_exps.weight")
        .unwrap();
    assert_eq!(up.dims, [64, 32, 4]);
}

#[test]
fn fused_gate_up_replaces_separate_tensors() {
    let gguf = Moe {
        fused_gate_up: true,
        ..Moe::default()
    }
    .gguf();
    let fused = gguf
        .tensors()
        .iter()
        .find(|t| t.name == "blk.0.ffn_gate_up_exps.weight")
        .unwrap();

    assert_eq!(fused.dims, [64, 64, 8]);
    assert!(
        !gguf
            .tensors()
            .iter()
            .any(|t| t.name == "blk.0.ffn_gate_exps.weight")
    );
}

#[test]
fn expert_slices_of_one_tensor_differ() {
    let moe = Moe {
        down: TensorType::Q6_K,
        embd: 256,
        ff: 256,
        ..Moe::default()
    };
    let gguf = moe.gguf();
    let down = gguf
        .tensors()
        .iter()
        .find(|t| t.name == "blk.0.ffn_down_exps.weight")
        .unwrap();
    let stride = down.size() / u64::from(moe.experts);

    let slice = |e: u64| -> Vec<u8> {
        (e * stride..(e + 1) * stride)
            .map(|pos| expected_byte(&down.name, pos))
            .collect()
    };

    // One expert of down is 256 rows of one Q6_K block each.
    assert_eq!(stride, 256 * 210);
    assert_ne!(slice(0), slice(1));
}

#[test]
fn split_files_follow_upstream_naming_and_metadata() {
    let dir = scratch_dir("split");
    let gguf = Moe::default().gguf().alignment(64);

    let paths = gguf.write_split(&dir, "model", 3).unwrap();

    let names: Vec<_> = paths
        .iter()
        .map(|p| p.file_name().unwrap().to_str().unwrap())
        .collect();
    assert_eq!(
        names,
        [
            "model-00001-of-00003.gguf",
            "model-00002-of-00003.gguf",
            "model-00003-of-00003.gguf"
        ]
    );
    let files: Vec<Vec<u8>> = paths.iter().map(|p| fs::read(p).unwrap()).collect();
    let tensors: u64 = files.iter().map(|f| u64_at(f, 8)).sum();
    assert_eq!(tensors, gguf.tensors().len() as u64);
    // First split: user keys + general.alignment + 3 split keys; the rest only split keys.
    assert_eq!(u64_at(&files[0], 16), 7 + 1 + 3);
    assert_eq!(u64_at(&files[1], 16), 3);
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn split_gives_every_requested_file_a_tensor() {
    let dir = scratch_dir("uneven");
    let gguf = (0..9).fold(Gguf::new(), |g, i| {
        g.tensor(&format!("t{i}"), &[4], TensorType::F32)
    });

    let paths = gguf.write_split(&dir, "m", 4).unwrap();

    assert_eq!(paths.len(), 4);
    let counts: Vec<u64> = paths
        .iter()
        .map(|p| u64_at(&fs::read(p).unwrap(), 8))
        .collect();
    assert_eq!(counts.iter().sum::<u64>(), 9);
    assert!(counts.iter().all(|&c| c > 0), "{counts:?}");
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn small_file_matches_hand_encoded_bytes() {
    let gguf = Gguf::new()
        .kv("a", Value::Bool(true))
        .kv("s", "hi")
        .kv("f", Value::F64(1.5))
        .kv("arr", Value::Array(vec![Value::U16(1), Value::U16(2)]))
        .tensor("t", &[2], TensorType::F32);

    let header: Vec<u8> = [
        &b"GGUF"[..],
        &[3, 0, 0, 0],             // version
        &[1, 0, 0, 0, 0, 0, 0, 0], // tensor count
        &[4, 0, 0, 0, 0, 0, 0, 0], // kv count
        &[1, 0, 0, 0, 0, 0, 0, 0],
        b"a",
        &[7, 0, 0, 0], // bool
        &[1],
        &[1, 0, 0, 0, 0, 0, 0, 0],
        b"s",
        &[8, 0, 0, 0], // string
        &[2, 0, 0, 0, 0, 0, 0, 0],
        b"hi",
        &[1, 0, 0, 0, 0, 0, 0, 0],
        b"f",
        &[12, 0, 0, 0], // f64
        &[0, 0, 0, 0, 0, 0, 0xf8, 0x3f],
        &[3, 0, 0, 0, 0, 0, 0, 0],
        b"arr",
        &[9, 0, 0, 0], // array
        &[2, 0, 0, 0], // of u16
        &[2, 0, 0, 0, 0, 0, 0, 0],
        &[1, 0, 2, 0],
        &[1, 0, 0, 0, 0, 0, 0, 0],
        b"t",
        &[1, 0, 0, 0],             // n_dims
        &[2, 0, 0, 0, 0, 0, 0, 0], // dims[0]
        &[0, 0, 0, 0],             // f32
        &[0, 0, 0, 0, 0, 0, 0, 0], // offset
    ]
    .concat();
    let data_start = header.len().next_multiple_of(32);

    let bytes = gguf.to_bytes();

    assert_eq!(bytes[..header.len()], header);
    assert!(bytes[header.len()..data_start].iter().all(|&b| b == 0));
    let data: Vec<u8> = (0..8).map(|pos| expected_byte("t", pos)).collect();
    assert_eq!(bytes[data_start..data_start + 8], data);
    assert_eq!(bytes.len(), data_start + 32);
}
