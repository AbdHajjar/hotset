//! Importers against small hand-written fixtures in each source format.

use std::fs;
use std::path::{Path, PathBuf};

use hotset_model::ModelLayout;
use hotset_synth::Moe;
use hotset_trace::import::{cachelab, megatron, mosl};
use hotset_trace::{Error, Phase, Provenance};

/// Blocks 0 and 1 dense, blocks 2 and 3 with 8 experts and top-2 routing.
fn model() -> ModelLayout {
    let gguf = Moe {
        blocks: 4,
        dense_leading: 2,
        ..Moe::default()
    }
    .gguf();
    ModelLayout::from_bytes(&[&gguf.to_bytes()]).unwrap()
}

fn scratch(test: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("hotset-trace-{}-{test}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn write(dir: &Path, name: &str, text: &str) -> PathBuf {
    let path = dir.join(name);
    fs::write(&path, text).unwrap();
    path
}

/// A version 1 `.npy` file of little-endian signed integers.
fn npy(descr: &str, shape: &[usize], values: &[i64]) -> Vec<u8> {
    let width = descr[2..].parse::<usize>().unwrap();
    let dims: Vec<String> = shape.iter().map(ToString::to_string).collect();
    let comma = if shape.len() == 1 { "," } else { "" };
    let mut header = format!(
        "{{'descr': '{descr}', 'fortran_order': False, 'shape': ({}{comma}), }}",
        dims.join(", ")
    );
    while (11 + header.len()) % 64 != 0 {
        header.push(' ');
    }
    header.push('\n');
    let mut out = b"\x93NUMPY\x01\x00".to_vec();
    out.extend_from_slice(&u16::try_from(header.len()).unwrap().to_le_bytes());
    out.extend_from_slice(header.as_bytes());
    for v in values {
        out.extend_from_slice(&v.to_le_bytes()[..width]);
    }
    out
}

/// Two sequences of 3 and 2 tokens, prompt lengths 2 and 1.
fn mosl_dir(test: &str) -> (PathBuf, PathBuf) {
    let dir = scratch(test);
    write(
        &dir,
        "meta.json",
        r#"{"repo": "org/model", "n_seqs": 2, "n_tokens": 5, "teacher_forced_ppl": 3.5,
            "layers": {"2": {"top_k": 2, "num_experts": 8}, "3": {"top_k": 2, "num_experts": 8}}}"#,
    );
    write(&dir, "domains.json", r#"["code", "chat"]"#);
    fs::write(dir.join("seq_lens.npy"), npy("<i8", &[2], &[3, 2])).unwrap();
    let ids: Vec<i64> = (0..10).map(|i| i % 8).collect();
    fs::write(dir.join("layer002.npy"), npy("<i2", &[5, 2], &ids)).unwrap();
    let ids: Vec<i64> = (0..10).map(|i| 7 - i % 8).collect();
    fs::write(dir.join("layer003.npy"), npy("<i2", &[5, 2], &ids)).unwrap();
    let corpus = write(
        &dir,
        "tok.jsonl",
        "{\"domain\": \"code\", \"ids\": [1, 2, 3], \"prompt_len\": 2}\n\
         {\"domain\": \"chat\", \"ids\": [4, 5], \"prompt_len\": 1}\n",
    );
    (dir, corpus)
}

#[test]
fn mosl_directories_import_with_prompt_lengths_and_domains() {
    let (dir, corpus) = mosl_dir("mosl");
    let t = mosl::import(&dir, &corpus, &model()).unwrap();
    assert_eq!(t.meta.provenance, Provenance::TeacherForced);
    assert_eq!(t.meta.source, "moe-speed-of-light (org/model)");
    assert_eq!(t.meta.sequences[1].domain.as_deref(), Some("chat"));
    assert_eq!(t.tokens.seq, [0, 0, 0, 1, 1]);
    assert_eq!(t.tokens.pos, [0, 1, 2, 0, 1]);
    assert_eq!(
        t.tokens.phase,
        [
            Phase::Prefill,
            Phase::Prefill,
            Phase::Decode,
            Phase::Prefill,
            Phase::Decode
        ]
    );
    assert_eq!(t.tokens.ubatch, [0, 0, 1, 2, 3]);
    assert_eq!(t.experts(0, 4), [0, 1]);
    assert_eq!(t.experts(1, 4), [7, 6]);
    t.check_model(&model()).unwrap();
}

#[test]
fn mosl_imports_fail_on_inconsistent_inputs() {
    let (dir, corpus) = mosl_dir("mosl-bad");
    write(&dir, "domains.json", r#"["code"]"#);
    let err = mosl::import(&dir, &corpus, &model()).unwrap_err();
    assert!(
        err.to_string().contains("1 domains for 2 sequences"),
        "{err}"
    );

    let (dir, corpus) = mosl_dir("mosl-lens");
    fs::write(dir.join("seq_lens.npy"), npy("<i8", &[2], &[3, 3])).unwrap();
    let err = mosl::import(&dir, &corpus, &model()).unwrap_err();
    assert!(
        err.to_string()
            .contains("sequence lengths add up to 6, meta.json says 5 tokens"),
        "{err}"
    );

    let (dir, corpus) = mosl_dir("mosl-width");
    fs::write(dir.join("layer003.npy"), npy("<i2", &[5, 1], &[0; 5])).unwrap();
    let err = mosl::import(&dir, &corpus, &model()).unwrap_err();
    assert!(
        err.to_string().contains("shape [5, 1], expected [5, 2]"),
        "{err}"
    );

    let (dir, _) = mosl_dir("mosl-corpus");
    let corpus = write(&dir, "tok.jsonl", "{\"ids\": [1, 2], \"prompt_len\": 2}\n");
    let err = mosl::import(&dir, &corpus, &model()).unwrap_err();
    assert!(
        err.to_string().contains("corpus row 1 has 2 tokens"),
        "{err}"
    );
}

const V1_META: &str = r#"{"record_type":"metadata","format":"moe-cache-lab.routing-jsonl","format_version":1,"model_id":"m","num_experts":8,"experts_per_token":2,"capture_method":"hook","source_text":null}"#;

fn event(phase: &str, pos: u32, layer: u32, experts: [u32; 2]) -> String {
    format!(
        r#"{{"record_type":"routing_selection","phase":"{phase}","token_position":{pos},"layer":{layer},"selected_experts":[{},{}],"selected_probabilities":[0.5,0.25],"token_id":null}}"#,
        experts[0], experts[1]
    )
}

/// Prompt tokens 0 and 1 layer-major, then generated token 2 token-major.
fn cachelab_v1() -> String {
    [
        V1_META.to_owned(),
        event("prompt", 0, 2, [0, 1]),
        event("prompt", 1, 2, [2, 3]),
        event("prompt", 0, 3, [4, 5]),
        event("prompt", 1, 3, [6, 7]),
        event("generated", 2, 2, [1, 0]),
        event("generated", 2, 3, [5, 4]),
    ]
    .join("\n")
}

#[test]
fn cachelab_v1_files_import_one_sequence_each() {
    let dir = scratch("cachelab");
    let a = write(&dir, "a.jsonl", &cachelab_v1());
    let b = write(&dir, "b.jsonl", &cachelab_v1());
    let t = cachelab::import(&[a, b], &model()).unwrap();
    assert_eq!(t.meta.sequences.len(), 2);
    assert_eq!(t.meta.source, "moe-cache-lab (m)");
    assert_eq!(t.tokens.seq, [0, 0, 0, 1, 1, 1]);
    assert_eq!(t.tokens.pos, [0, 1, 2, 0, 1, 2]);
    assert_eq!(t.tokens.ubatch, [0, 0, 1, 2, 2, 3]);
    assert_eq!(t.tokens.phase[2], Phase::Decode);
    assert_eq!(t.experts(1, 1), [6, 7]);
    assert_eq!(t.experts(1, 2), [5, 4]);
}

#[test]
fn cachelab_v2_decoder_traces_import_and_unassigned_events_do_not() {
    let meta = r#"{"record_type":"metadata","format":"moe-cache-lab.routing-jsonl","format_version":2,"model_id":"m","routing_stages":[{"routing_stage":"decoder","num_experts":8,"assigned_experts_per_token":2,"allows_unassigned":true}]}"#;
    let ev = |pos: u32, layer: u32, state: &str, experts: &str| {
        let reason = if state == "unassigned" {
            r#","unassigned_reason":"capacity""#
        } else {
            ""
        };
        format!(
            r#"{{"record_type":"routing_selection","routing_stage":"decoder","phase":"decoder_prompt","token_position":{pos},"layer":{layer},"assignment_state":"{state}","selected_experts":{experts},"selected_probabilities":[]{reason}}}"#
        )
    };
    let dir = scratch("cachelab-v2");
    let ok = write(
        &dir,
        "ok.jsonl",
        &[
            meta.to_owned(),
            ev(0, 2, "assigned", "[1,2]"),
            ev(0, 3, "assigned", "[3,4]"),
        ]
        .join("\n"),
    );
    let t = cachelab::import(&[ok], &model()).unwrap();
    assert_eq!(t.tokens.phase, [Phase::Prefill]);

    let dropped = write(
        &dir,
        "dropped.jsonl",
        &[
            meta.to_owned(),
            ev(0, 2, "unassigned", "[]"),
            ev(0, 3, "assigned", "[3,4]"),
        ]
        .join("\n"),
    );
    let err = cachelab::import(&[dropped], &model()).unwrap_err();
    assert!(matches!(err, Error::Unsupported(_)), "{err}");
}

#[test]
fn cachelab_rejects_disorder_unknown_fields_and_gaps() {
    let dir = scratch("cachelab-bad");
    let v1 = cachelab_v1();
    let lines: Vec<&str> = v1.lines().collect();

    let mut swapped = lines.clone();
    swapped.swap(2, 3);
    let path = write(&dir, "order.jsonl", &swapped.join("\n"));
    let err = cachelab::import(&[path], &model()).unwrap_err().to_string();
    assert!(
        err.contains("line 4: event at position 1 layer 2 is out of order"),
        "{err}"
    );

    let typo = v1.replacen("token_id", "tokenid", 1);
    let path = write(&dir, "typo.jsonl", &typo);
    let err = cachelab::import(&[path], &model()).unwrap_err().to_string();
    assert!(err.contains("unknown field `tokenid`"), "{err}");

    let dup = v1.replacen(r#""model_id":"m""#, r#""model_id":"m","model_id":"n""#, 1);
    let path = write(&dir, "dup.jsonl", &dup);
    let err = cachelab::import(&[path], &model()).unwrap_err().to_string();
    assert!(err.contains("duplicate field `model_id`"), "{err}");

    let gap: Vec<&str> = lines
        .iter()
        .copied()
        .filter(|l| !l.contains(r#""layer":3,"selected_experts":[5,4]"#))
        .collect();
    let path = write(&dir, "gap.jsonl", &gap.join("\n"));
    let err = cachelab::import(&[path], &model()).unwrap_err().to_string();
    assert!(
        err.contains("position 2 has no routing for block 3"),
        "{err}"
    );

    let wider = v1.replacen(r#""num_experts":8"#, r#""num_experts":16"#, 1);
    let path = write(&dir, "wider.jsonl", &wider);
    let err = cachelab::import(&[path], &model()).unwrap_err().to_string();
    assert!(
        err.contains("block 2 has 16 experts in the trace, 8 in the model"),
        "{err}"
    );
}

fn record(step: u32, block: &str, layer: u32, rows: &[[u16; 2]]) -> String {
    let rows: Vec<String> = rows
        .iter()
        .map(|r| format!("[{}, {}]", r[0], r[1]))
        .collect();
    format!(
        r#"{{"step": {step}, "stage": "pre_dispatch", "block": "{block}", "layer": {layer}, "rank": 0, "num_tokens": {}, "topk": 2, "top_indices": [{}]}}"#,
        rows.len(),
        rows.join(", ")
    )
}

#[test]
fn megatron_steps_become_one_prefill_and_single_token_decode_steps() {
    let dir = scratch("megatron");
    let text = [
        record(0, "decoder", 2, &[[0, 1], [2, 3]]),
        record(0, "decoder", 3, &[[4, 5], [6, 7]]),
        record(0, "mtp", 0, &[[1, 2], [3, 4]]),
        record(1, "decoder", 2, &[[1, 0]]),
        record(1, "decoder", 3, &[[5, 4]]),
    ]
    .join("\n");
    let path = write(&dir, "router_trace_rank0.jsonl", &text);
    let t = megatron::import(&path, &model()).unwrap();
    assert_eq!(t.meta.provenance, Provenance::Runtime);
    assert_eq!(t.tokens.pos, [0, 1, 2]);
    assert_eq!(
        t.tokens.phase,
        [Phase::Prefill, Phase::Prefill, Phase::Decode]
    );
    assert_eq!(t.tokens.ubatch, [0, 0, 1]);
    assert_eq!(t.experts(1, 1), [6, 7]);
}

#[test]
fn megatron_rejects_batched_steps_after_decode_and_missing_layers() {
    let dir = scratch("megatron-bad");
    let batched = [
        record(0, "decoder", 2, &[[0, 1]]),
        record(0, "decoder", 3, &[[0, 1]]),
        record(1, "decoder", 2, &[[0, 1]]),
        record(1, "decoder", 3, &[[0, 1]]),
        record(2, "decoder", 2, &[[0, 1], [2, 3]]),
        record(2, "decoder", 3, &[[0, 1], [2, 3]]),
    ]
    .join("\n");
    let path = write(&dir, "batched.jsonl", &batched);
    let err = megatron::import(&path, &model()).unwrap_err();
    assert!(
        err.to_string().contains("cannot be split into sequences"),
        "{err}"
    );

    let missing = [
        record(0, "decoder", 2, &[[0, 1]]),
        record(1, "decoder", 2, &[[0, 1]]),
    ]
    .join("\n");
    let path = write(&dir, "missing.jsonl", &missing);
    let err = megatron::import(&path, &model()).unwrap_err();
    assert!(
        err.to_string().contains("step 0 has no record for layer 3"),
        "{err}"
    );

    let dense = record(0, "decoder", 1, &[[0, 1]]);
    let path = write(&dir, "dense.jsonl", &dense);
    let err = megatron::import(&path, &model()).unwrap_err();
    assert!(
        err.to_string()
            .contains("block 1, which is not a MoE block"),
        "{err}"
    );
}
