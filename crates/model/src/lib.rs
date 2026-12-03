//! Reads GGUF models and describes their Mixture-of-Experts layout.
//!
//! [`ModelLayout::open`] memory-maps a GGUF file (and its split siblings), parses
//! the header, metadata and tensor infos without touching tensor data, and
//! locates every stacked expert tensor:
//!
//! ```no_run
//! # fn main() -> Result<(), hotset_model::Error> {
//! let layout = hotset_model::ModelLayout::open("model.gguf".as_ref())?;
//! for layer in &layout.moe_layers {
//!     println!("block {}: {} experts of {} bytes", layer.block, layer.n_experts, layer.expert_bytes());
//! }
//! # Ok(())
//! # }
//! ```

mod ggml;
mod gguf;
mod layout;
mod open;

use std::io;
use std::path::PathBuf;

pub use ggml::GgmlType;
use gguf::{Gguf, TensorInfo, Value};
pub use layout::{ExpertPart, Fingerprint, ModelLayout, MoeLayer, PartKind, SizeClass};
pub use open::{full_hash, map_model};

/// Why a model could not be read.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    /// The file could not be opened or mapped.
    #[error("cannot read {path}")]
    Io {
        /// File that failed.
        path: PathBuf,
        /// Underlying error.
        #[source]
        source: io::Error,
    },
    /// The file does not start with the GGUF magic.
    #[error("not a GGUF file: it starts with {0:02x?} instead of \"GGUF\"")]
    NotGguf([u8; 4]),
    /// The version is not 2 or 3.
    #[error(
        "GGUF version {0} is not supported; hotset reads little-endian GGUF version 2 and 3 files"
    )]
    Version(u32),
    /// The file ends in the middle of a structure.
    #[error("the file ends at byte {at} while reading {what}; it is truncated or not a GGUF file")]
    Truncated {
        /// File length.
        at: u64,
        /// Structure being read.
        what: &'static str,
    },
    /// The bytes violate the GGUF format.
    #[error("malformed GGUF: {0}")]
    Malformed(String),
    /// A metadata key hotset needs is absent.
    #[error("metadata key `{0}` is missing; convert the model with a current llama.cpp")]
    MissingKey(String),
    /// Metadata and tensor shapes contradict each other.
    #[error("metadata and tensors disagree: {0}")]
    Mismatch(String),
    /// A split file is missing, misnamed or inconsistent.
    #[error("split file {path}: {reason}")]
    Split {
        /// File that failed.
        path: PathBuf,
        /// What is wrong with it.
        reason: String,
    },
}
