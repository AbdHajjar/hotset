//! Writes the files the Python binding tests run on: a synthetic model,
//! two traces on it and a hardware profile.
//!
//! Usage: `cargo run -p hotset-synth --example python_fixture -- <dir>`

use std::path::PathBuf;

use hotset_hw::{Profile, Source, System, Tier};
use hotset_model::ModelLayout;
use hotset_synth::Moe;
use hotset_trace::{Meta, Phase, Provenance, Sequence, Tokens, Trace, hst};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dir = PathBuf::from(
        std::env::args()
            .nth(1)
            .ok_or("usage: python_fixture <dir>")?,
    );
    std::fs::create_dir_all(&dir)?;
    let model_path = dir.join("model.gguf");
    Moe {
        blocks: 3,
        dense_leading: 1,
        ..Moe::default()
    }
    .gguf()
    .write(&model_path)?;
    let model = ModelLayout::open(&model_path)?;

    // The two traces favour different experts, so a plan fitted to one
    // is scored differently on the other.
    for (name, shift) in [("train.hst", 0u16), ("holdout.hst", 3)] {
        let mut meta = Meta::for_model(&model, Provenance::SelfGreedy, "python-fixture".into());
        meta.sequences = vec![Sequence::default(); 4];
        let mut tokens = Tokens::new(2);
        let mut ubatch = 0;
        for seq in 0..4u32 {
            for pos in 0..6u32 {
                let phase = if pos == 0 {
                    Phase::Prefill
                } else {
                    Phase::Decode
                };
                let a = u16::try_from((seq + pos) % 3)? + shift;
                tokens.push(seq, pos, phase, ubatch, [&[a, (a + 1) % 8][..], &[7, a]]);
                ubatch += 1;
            }
        }
        hst::write(&dir.join(name), &Trace { meta, tokens })?;
    }

    let tier = |name: &str, gbps: f64| Tier {
        name: name.into(),
        capacity_bytes: 1 << 40,
        read_gbps: Some(gbps),
        compute_gbps: None,
        curve: Vec::new(),
        latency_us: None,
        source: Source::User,
    };
    Profile {
        tiers: vec![tier("vram", 100.0), tier("ram", 10.0)],
        links: Vec::new(),
        system: System {
            unified_memory: false,
            cpu_isa: Vec::new(),
            cores: 1,
        },
        calibrations: Vec::new(),
    }
    .save(&dir.join("hw.toml"))?;
    Ok(())
}
