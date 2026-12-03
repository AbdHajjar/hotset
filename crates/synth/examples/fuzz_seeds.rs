//! Writes small synthetic models as a seed corpus for the GGUF fuzz target.
//!
//! Usage: `cargo run -p hotset-synth --example fuzz_seeds -- fuzz/corpus/gguf`

use std::path::PathBuf;

use hotset_synth::{Moe, TensorType};

fn main() -> std::io::Result<()> {
    let dir = PathBuf::from(std::env::args().nth(1).expect("usage: fuzz_seeds <dir>"));
    std::fs::create_dir_all(&dir)?;
    // Tiny shapes keep seeds near header size, where the parser spends its time.
    let small = Moe {
        blocks: 3,
        dense_leading: 1,
        experts: 3,
        embd: 4,
        ff: 2,
        gate_up: TensorType::F16,
        down: TensorType::F32,
        ..Moe::default()
    };
    let seeds = [
        ("separate", small.gguf()),
        ("v2_aligned", small.gguf().version(2).alignment(64)),
        (
            "fused_shared",
            Moe {
                fused_gate_up: true,
                shared_expert: true,
                ..small.clone()
            }
            .gguf(),
        ),
        (
            "unknown_type",
            Moe {
                gate_up: TensorType::custom(200, 1, 3),
                ..small.clone()
            }
            .gguf(),
        ),
    ];
    for (name, gguf) in seeds {
        gguf.write(&dir.join(name))?;
    }
    Ok(())
}
