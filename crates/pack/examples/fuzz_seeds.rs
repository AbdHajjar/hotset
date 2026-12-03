//! Writes small packs as a seed corpus for the pack fuzz target.
//!
//! Usage: `cargo run -p hotset-pack --example fuzz_seeds -- fuzz/corpus/pack`

use std::path::PathBuf;

use hotset_synth::{Moe, TensorType};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dir = PathBuf::from(std::env::args().nth(1).expect("usage: fuzz_seeds <dir>"));
    std::fs::create_dir_all(&dir)?;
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
    let fused = Moe {
        fused_gate_up: true,
        ..small.clone()
    };
    for (name, moe) in [("separate", small), ("fused", fused)] {
        let model = dir.join(format!("{name}.gguf.tmp"));
        moe.gguf().write(&model)?;
        hotset_pack::write(&model, &dir.join(name), 512)?;
        std::fs::remove_file(&model)?;
    }
    Ok(())
}
