//! What a run needs in memory beside its expert slots, shared by the
//! budget `hotset auto` plans for and the warning `hotset_open` gives.

use hotset_model::ModelLayout;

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
/// the pack's alignment pads them.
pub fn staging_bytes(model: &ModelLayout) -> u64 {
    let units = staging_units(model) as u64;
    model
        .moe_layers
        .iter()
        .map(|l| units * l.expert_bytes())
        .sum()
}

/// Memory a run needs beside its expert slots: `staging` bytes, `dense`
/// weights, a `kv` byte KV cache and [`ENGINE_HEADROOM`].
pub fn reserve(staging: u64, dense: u64, kv: u64) -> u64 {
    [staging, dense, kv, ENGINE_HEADROOM]
        .into_iter()
        .fold(0, u64::saturating_add)
}
