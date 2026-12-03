//! Records routing traces from llama.cpp.
//!
//! The collector and the prompt reader are plain Rust; the `llama` feature
//! adds the driver that runs a model through llama.cpp and observes its
//! top-k routing nodes.

mod collect;
#[cfg(feature = "llama")]
mod llama;
mod prompts;

use std::io;
use std::path::PathBuf;

use hotset_model::ModelLayout;

pub use collect::{Batch, Collector};
#[cfg(feature = "llama")]
pub use llama::{ENGINE, Mode, Options, capture, node_names};
pub use prompts::{Prompt, PromptSet};

/// Why a capture failed.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    /// A file could not be read.
    #[error("cannot read {path}")]
    Io {
        /// File that failed.
        path: PathBuf,
        /// Underlying error.
        #[source]
        source: io::Error,
    },
    /// A line of the prompt set is not a valid prompt.
    #[error("prompt set line {line}: {reason}")]
    Prompt {
        /// One-based line number.
        line: usize,
        /// What is wrong.
        reason: String,
    },
    /// The model's architecture has no known routing node name.
    #[error(
        "architecture {0} has no routing node name; run `hotset capture --dump-node-names` and add the top-k node to the map"
    )]
    Unsupported(String),
    /// The model has no layers with routed experts.
    #[error("the model has no layers with routed experts; capture records MoE routing only")]
    NoExperts,
    /// The options or prompts cannot be captured as given.
    #[error("{0}")]
    Input(String),
    /// llama.cpp reported routing events that do not cover every token in
    /// every MoE layer exactly once.
    #[error("routing events do not match the tokens: {0}")]
    Events(String),
    /// llama.cpp failed.
    #[error("llama.cpp: {0}")]
    Llama(String),
    /// The model file could not be read.
    #[error(transparent)]
    Model(#[from] hotset_model::Error),
    /// The recorded trace is invalid.
    #[error(transparent)]
    Trace(#[from] hotset_trace::Error),
}

/// Name prefix of the node holding the selected expert ids; llama.cpp
/// appends `-{block}`.
pub const TOPK_NODE: &str = "ffn_moe_topk";

/// Architectures (`general.architecture`) whose MoE blocks route through
/// llama.cpp's shared `build_moe_ffn` at the bundled revision and name the
/// selected expert ids [`TOPK_NODE`]. Excluded: `grovemoe`, which maps the
/// named ids to expert groups afterwards.
pub const ARCHITECTURES: &[&str] = &[
    "arctic",
    "bailingmoe",
    "bailingmoe2",
    "dbrx",
    "deepseek",
    "deepseek2",
    "dots1",
    "ernie4_5-moe",
    "glm4moe",
    "gpt-oss",
    "granitemoe",
    "grok",
    "hunyuan-moe",
    "llama",
    "llama4",
    "minimax-m2",
    "olmoe",
    "phimoe",
    "qwen2moe",
    "qwen35moe",
    "qwen3moe",
    "qwen3next",
    "qwen3vlmoe",
    "smallthinker",
];

/// The routing node name prefix for `layout`'s architecture; fails for
/// unknown architectures and for models without routed experts.
pub fn topk_node(layout: &ModelLayout) -> Result<&'static str, Error> {
    if !ARCHITECTURES.contains(&layout.arch.as_str()) {
        return Err(Error::Unsupported(layout.arch.clone()));
    }
    if layout.moe_layers.is_empty() {
        return Err(Error::NoExperts);
    }
    Ok(TOPK_NODE)
}

#[cfg(test)]
mod tests {
    use hotset_synth::Moe;

    use super::*;

    fn layout(moe: &Moe, test: &str) -> ModelLayout {
        let path =
            std::env::temp_dir().join(format!("hotset-capture-{}-{test}.gguf", std::process::id()));
        moe.gguf().write(&path).unwrap();
        ModelLayout::open(&path).unwrap()
    }

    #[test]
    fn a_dense_model_of_a_known_architecture_has_no_routing_node() {
        let dense = Moe {
            arch: "llama".to_owned(),
            blocks: 2,
            dense_leading: 2,
            ..Moe::default()
        };
        assert!(matches!(
            topk_node(&layout(&dense, "dense")),
            Err(Error::NoExperts)
        ));
        let moe = Moe {
            arch: "llama".to_owned(),
            ..Moe::default()
        };
        assert_eq!(topk_node(&layout(&moe, "moe")).unwrap(), TOPK_NODE);
    }
}
