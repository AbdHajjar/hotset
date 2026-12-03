//! Writes small traces as seed corpora for the `.hst` and JSONL fuzz targets.
//!
//! Usage: `cargo run -p hotset-trace --example fuzz_seeds -- fuzz/corpus/hst fuzz/corpus/trace_jsonl`

use std::fs;
use std::path::PathBuf;

use hotset_trace::{LayerMeta, Meta, Phase, Provenance, Sequence, Tokens, Trace, hst, jsonl};

/// Two sequences over two layers; prompt tokens first, then decode tokens.
fn trace(tokens_per_seq: u32) -> Trace {
    let layers = [(4u16, 2usize), (3, 1)];
    let mut tokens = Tokens::new(layers.len());
    let mut ubatch = 0;
    for pos in 0..tokens_per_seq {
        for seq in 0..2 {
            let ids: Vec<Vec<u16>> = layers
                .iter()
                .map(|&(experts, k)| {
                    (0..experts)
                        .cycle()
                        .skip(usize::try_from(pos + seq).unwrap())
                        .take(k)
                        .collect()
                })
                .collect();
            let phase = if pos < 2 {
                Phase::Prefill
            } else {
                Phase::Decode
            };
            tokens.push(seq, pos, phase, ubatch, ids.iter().map(Vec::as_slice));
            ubatch += 1;
        }
    }
    Trace {
        meta: Meta {
            fingerprint: Some("00".repeat(32)),
            arch: Some("qwen3moe".into()),
            layers: (0..)
                .zip(layers)
                .map(|(block, (experts, k))| LayerMeta {
                    block,
                    experts: experts.into(),
                    top_k: u32::try_from(k).unwrap(),
                })
                .collect(),
            provenance: Provenance::Runtime,
            source: "fuzz seed".into(),
            engine: None,
            sampler: None,
            prompt_set_hash: None,
            created_unix: None,
            sequences: vec![
                Sequence {
                    domain: Some("code".into()),
                },
                Sequence::default(),
            ],
        },
        tokens,
    }
}

fn main() -> Result<(), hotset_trace::Error> {
    let mut args = std::env::args().skip(1).map(PathBuf::from);
    let usage = "usage: fuzz_seeds <hst dir> <jsonl dir>";
    let (hst_dir, jsonl_dir) = (args.next().expect(usage), args.next().expect(usage));
    fs::create_dir_all(&hst_dir)?;
    fs::create_dir_all(&jsonl_dir)?;
    for n in [0, 1, 6] {
        let t = trace(n);
        hst::write(&hst_dir.join(format!("tokens{n}")), &t)?;
        jsonl::write(fs::File::create(jsonl_dir.join(format!("tokens{n}")))?, &t)?;
    }
    Ok(())
}
