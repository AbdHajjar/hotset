//! Turns a plan into what an engine consumes.

use hotset_model::ModelLayout;
use hotset_sim::Semantics;
use serde::Serialize;

use crate::{Error, Plan};

/// Where one expert lives under a plan.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct PinEntry {
    /// Model block.
    pub block: u32,
    /// Expert in the block.
    pub expert: u16,
    /// Tier name.
    pub tier: String,
}

/// Every expert of `model` with the tier `plan` puts it in, by block and
/// expert.
pub fn pin_list(plan: &Plan, model: &ModelLayout) -> Result<Vec<PinEntry>, Error> {
    let pins = plan.pins(model)?;
    Ok(model
        .moe_layers
        .iter()
        .zip(&pins)
        .flat_map(|(layer, set)| {
            (0..layer.n_experts)
                .map(|e| u16::try_from(e).expect("expert ids are u16"))
                .map(move |e| PinEntry {
                    block: layer.block,
                    expert: e,
                    tier: if set.binary_search(&e).is_ok() {
                        plan.fast.clone()
                    } else {
                        plan.slow.clone()
                    },
                })
        })
        .collect())
}

/// llama.cpp arguments that put the plan's pinned blocks on the GPU and
/// keep the experts of all other MoE blocks on the CPU.
///
/// llama.cpp places a block's experts as whole tensors, so every MoE block
/// must be pinned completely or not at all.
pub fn llama_cpp(plan: &Plan, model: &ModelLayout) -> Result<Vec<String>, Error> {
    if plan.semantics == Semantics::Fetch {
        // llama.cpp computes unpinned experts where they live; the plan's
        // pins and scores assume they are copied in.
        return Err(Error::Export(
            "the plan was scored for fetching experts, llama.cpp computes them in place; \
             plan with --planner layers --semantics bypass"
                .into(),
        ));
    }
    let pins = plan.pins(model)?;
    let mut cpu = Vec::new();
    for (layer, set) in model.moe_layers.iter().zip(&pins) {
        if set.is_empty() {
            cpu.push(layer.block.to_string());
        } else if set.len() != layer.n_experts as usize {
            return Err(Error::Export(format!(
                "llama.cpp places whole expert tensors, but block {} pins {} of {} experts; \
                 plan with the layers planner",
                layer.block,
                set.len(),
                layer.n_experts
            )));
        }
    }
    let mut args = vec!["-ngl".to_owned(), "all".to_owned()];
    if !cpu.is_empty() {
        // One alternation: llama.cpp splits the -ot value on commas.
        args.push("-ot".to_owned());
        args.push(format!(
            r"blk\.({})\.ffn_(up|down|gate|gate_up)_(ch|)exps=CPU",
            cpu.join("|")
        ));
    }
    Ok(args)
}
