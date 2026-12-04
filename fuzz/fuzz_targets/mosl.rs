//! Any byte string as one layer's `.npy` file of an otherwise valid
//! moe-speed-of-light directory must give a trace or an error, never a panic.

#![no_main]

mod common;

use std::sync::LazyLock;

use common::MODEL;
use hotset_trace::import::mosl;
use libfuzzer_sys::fuzz_target;

/// A version 1 `.npy` file of little-endian `i16` values.
fn npy(shape: &str, values: &[i16]) -> Vec<u8> {
    let mut header = format!("{{'descr': '<i2', 'fortran_order': False, 'shape': {shape}, }}");
    while (11 + header.len()) % 64 != 0 {
        header.push(' ');
    }
    header.push('\n');
    let mut out = b"\x93NUMPY\x01\x00".to_vec();
    out.extend_from_slice(&u16::try_from(header.len()).unwrap().to_le_bytes());
    out.extend_from_slice(header.as_bytes());
    for v in values {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

/// Two sequences of 3 and 2 tokens, prompt lengths 2 and 1; every file but
/// `layer002.npy`, which the fuzzer writes.
static CORPUS: LazyLock<std::path::PathBuf> = LazyLock::new(|| {
    common::file(
        "meta.json",
        br#"{"n_seqs": 2, "n_tokens": 5, "layers": {"2": {"top_k": 2, "num_experts": 8}, "3": {"top_k": 2, "num_experts": 8}}}"#,
    );
    common::file("domains.json", br#"["code", "chat"]"#);
    common::file("seq_lens.npy", &npy("(2,)", &[3, 2]));
    common::file(
        "layer003.npy",
        &npy("(5, 2)", &[7, 6, 5, 4, 3, 2, 1, 0, 7, 6]),
    );
    common::file(
        "tok.jsonl",
        b"{\"ids\": [1, 2, 3], \"prompt_len\": 2}\n{\"ids\": [4, 5], \"prompt_len\": 1}\n",
    )
});

fuzz_target!(|data: &[u8]| {
    let corpus = &*CORPUS;
    common::file("layer002.npy", data);
    let _ = mosl::import(&common::DIR, corpus, &MODEL);
});
