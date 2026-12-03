use std::path::Path;
use std::time::Instant;

use anyhow::Context as _;

use crate::inspect::bytes;

pub fn write(model: &Path, out: &Path, alignment: u32, verify_after: bool) -> anyhow::Result<()> {
    let start = Instant::now();
    let pack = hotset_pack::write(model, out, alignment)
        .with_context(|| format!("writing {} from {}", out.display(), model.display()))?;
    let experts: usize = pack.layers.iter().map(|l| l.experts.len()).sum();
    let expert_bytes: u64 = pack
        .layers
        .iter()
        .map(|l| l.expert_bytes() * l.experts.len() as u64)
        .sum();
    println!(
        "{experts} experts ({}, size classes: {}) written to {} in {:.1} s",
        bytes(expert_bytes),
        pack.classes.len(),
        out.display(),
        start.elapsed().as_secs_f64()
    );
    if verify_after {
        verify(model, out)?;
    }
    Ok(())
}

pub fn verify(model: &Path, pack: &Path) -> anyhow::Result<()> {
    let start = Instant::now();
    let done = hotset_pack::verify(model, pack)
        .with_context(|| format!("verifying {} against {}", pack.display(), model.display()))?;
    println!(
        "{} blocks ({}) identical to the model, checked in {:.1} s",
        done.blocks,
        bytes(done.bytes),
        start.elapsed().as_secs_f64()
    );
    Ok(())
}
