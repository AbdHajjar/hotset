//! What a run needs in memory beside its expert slots.

use std::path::Path;

use hotset_hw::Region;
use hotset_model::ModelLayout;
use hotset_pack::{Layer, Pack};

use crate::Error;

/// Memory an engine needs beside the expert slots, staging, dense weights
/// and KV cache: compute buffers and the OS. Plans that left less measured
/// several times slower, the dense weights evicted.
pub const ENGINE_HEADROOM: u64 = 1 << 30;

/// Tokens of context hotset-generate sizes its KV cache for by default.
pub const DEFAULT_CONTEXT: u64 = 4096;

/// Staging units [`crate::Runtime::open_model`] keeps per layer: the
/// model's widest top-k, so a decode step never commits or releases memory.
pub(crate) fn staging_units(model: &ModelLayout) -> usize {
    model
        .moe_layers
        .iter()
        .map(|l| l.top_k as usize)
        .max()
        .unwrap_or(0)
}

/// Bytes of the staging units [`crate::Runtime::open_model`] keeps, before
/// alignment and page rounding pad them.
pub fn staging_bytes(model: &ModelLayout) -> u64 {
    let units = staging_units(model) as u64;
    model
        .moe_layers
        .iter()
        .map(|l| units * l.expert_bytes())
        .sum()
}

/// Distance between the slots of `layer`: an expert padded to the pack's
/// `alignment`.
pub(crate) fn stride(layer: &Layer, alignment: usize) -> usize {
    usize::try_from(layer.expert_bytes())
        .expect("an expert fits in memory")
        .next_multiple_of(alignment)
}

/// The pack at `path`, refused when it was written for another model.
pub(crate) fn open_pack(model: &ModelLayout, path: &Path) -> Result<Pack, Error> {
    let pack = Pack::open(path)?;
    if pack.fingerprint != model.fingerprint {
        return Err(Error::OtherModel(path.to_owned()));
    }
    Ok(pack)
}

/// Refuses `slots` unless it holds one count per MoE layer of `pack`.
pub(crate) fn check_slots(pack: &Pack, slots: &[usize]) -> Result<(), Error> {
    if slots.len() == pack.layers.len() {
        return Ok(());
    }
    // A pack written before trailing MTP blocks were left out keeps the
    // model's fingerprint and one layer more than its plans.
    Err(Error::Setup(format!(
        "{} slot counts for a pack of {} MoE layers; rewrite the pack with `hotset pack` \
         if it predates the plan's hotset version",
        slots.len(),
        pack.layers.len()
    )))
}

/// Bytes [`crate::Runtime::open_model`] commits for `slots` slots per MoE
/// layer of the pack at `path`, without opening a runtime: the slots, and
/// the staging units decode adds once every layer has run.
pub fn footprint(model: &ModelLayout, path: &Path, slots: &[usize]) -> Result<(u64, u64), Error> {
    let pack = open_pack(model, path)?;
    check_slots(&pack, slots)?;
    let staging = staging_units(model);
    let alignment = pack.alignment as usize;
    Ok(pack
        .layers
        .iter()
        .zip(slots)
        .fold((0, 0), |(slot_bytes, staging_bytes), (layer, &n)| {
            // Region::reserve rounds each unit up to whole pages.
            let unit = Region::unit_bytes(stride(layer, alignment)) as u64;
            let kept = staging.min(layer.experts.len()) as u64;
            (slot_bytes + n as u64 * unit, staging_bytes + kept * unit)
        }))
}

/// Memory a run needs beside its expert slots: `staging` bytes, `dense`
/// weights, a `kv` byte KV cache and [`ENGINE_HEADROOM`].
pub fn reserve(staging: u64, dense: u64, kv: u64) -> u64 {
    [staging, dense, kv, ENGINE_HEADROOM]
        .into_iter()
        .fold(0, u64::saturating_add)
}
