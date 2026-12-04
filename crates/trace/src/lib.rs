//! Stores, validates, imports and exports expert routing traces.
//!
//! A [`Trace`] records, for every token, which experts the router selected in
//! every MoE layer. The `k` experts of one token in one layer form one routing
//! event, which consumers replay as one access bundle. Traces are stored in the
//! chunked `.hst` format ([`hst`]), exported as plain JSONL ([`jsonl`]) and
//! imported from other tools ([`import`]).

pub mod analyze;
pub mod hst;
pub mod import;
pub mod jsonl;
mod merge;
mod split;

use std::io;
use std::path::PathBuf;

use hotset_model::ModelLayout;
use serde::{Deserialize, Serialize};

pub use merge::merge;
pub use split::split;

/// Why a trace could not be read, written or imported.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    /// A file could not be read or written.
    #[error("cannot access {path}")]
    Io {
        /// File that failed.
        path: PathBuf,
        /// Underlying error.
        #[source]
        source: io::Error,
    },
    /// Reading or writing a stream failed.
    #[error("trace stream failed")]
    Stream(#[from] io::Error),
    /// The bytes or text do not follow the expected format.
    #[error("malformed {what}: {reason}")]
    Malformed {
        /// Format being read, e.g. `.hst file`.
        what: &'static str,
        /// What is wrong, with a line or offset where known.
        reason: String,
    },
    /// The trace is well-formed but its routing data is inconsistent.
    #[error("invalid trace: {0}")]
    Invalid(String),
    /// The trace and the model disagree.
    #[error("trace does not fit the model: {0}")]
    Model(String),
    /// The input uses a feature hotset does not import.
    #[error("unsupported input: {0}")]
    Unsupported(String),
}

/// Whether a token was part of a prompt or generated one at a time.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Phase {
    /// Prompt token, processed together with the rest of its micro-batch.
    Prefill,
    /// Generated token, processed alone.
    Decode,
}

/// How the routed tokens were produced.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Provenance {
    /// The model generated its own answers greedily.
    SelfGreedy,
    /// The model generated its own answers with sampling.
    SelfSampled,
    /// Answers came from a dataset, not the model; overstates cache hit rates.
    TeacherForced,
    /// Recorded from a serving or training runtime; content unknown.
    Runtime,
}

/// One traced MoE layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LayerMeta {
    /// GGUF block index.
    pub block: u32,
    /// Routed experts in the layer.
    pub experts: u32,
    /// Experts selected per token.
    pub top_k: u32,
}

/// One traced sequence.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Sequence {
    /// Domain tag used to stratify train/holdout splits.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub domain: Option<String>,
}

/// Everything about a trace except the routing data.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Meta {
    /// Header fingerprint of the model the trace belongs to, as hex.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fingerprint: Option<String>,
    /// Model architecture, e.g. `qwen3moe`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub arch: Option<String>,
    /// Traced layers in block order.
    pub layers: Vec<LayerMeta>,
    /// How the tokens were produced.
    pub provenance: Provenance,
    /// Tool or file the trace came from.
    pub source: String,
    /// Inference engine name and version.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub engine: Option<String>,
    /// Sampler settings for self-generated traces.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sampler: Option<String>,
    /// Hash of the prompt set.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt_set_hash: Option<String>,
    /// Creation time in seconds since the Unix epoch.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub created_unix: Option<u64>,
    /// Sequences, indexed by the `seq` column.
    pub sequences: Vec<Sequence>,
}

impl Meta {
    /// Metadata for the MoE layers of `model`, without sequences.
    pub fn for_model(model: &ModelLayout, provenance: Provenance, source: String) -> Self {
        Self {
            fingerprint: Some(model.fingerprint.to_string()),
            arch: Some(model.arch.clone()),
            layers: model
                .moe_layers
                .iter()
                .map(|l| LayerMeta {
                    block: l.block,
                    experts: l.n_experts,
                    top_k: l.top_k,
                })
                .collect(),
            provenance,
            source,
            engine: None,
            sampler: None,
            prompt_set_hash: None,
            created_unix: None,
            sequences: Vec::new(),
        }
    }
}

/// Routing data in columns, one entry per token.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Tokens {
    /// Index into [`Meta::sequences`].
    pub seq: Vec<u32>,
    /// Position within the sequence.
    pub pos: Vec<u32>,
    /// Prefill or decode.
    pub phase: Vec<Phase>,
    /// Scheduling step; tokens of one micro-batch share it.
    pub ubatch: Vec<u32>,
    /// Per layer, the `top_k` expert ids of every token, token-major.
    pub experts: Vec<Vec<u16>>,
}

impl Tokens {
    /// Empty columns for `layers` traced layers.
    pub fn new(layers: usize) -> Self {
        Self {
            experts: vec![Vec::new(); layers],
            ..Self::default()
        }
    }

    /// Number of tokens.
    pub fn len(&self) -> usize {
        self.seq.len()
    }

    /// True when there are no tokens.
    pub fn is_empty(&self) -> bool {
        self.seq.is_empty()
    }

    /// Appends one token with its expert ids for each layer, in layer order.
    pub fn push<'a>(
        &mut self,
        seq: u32,
        pos: u32,
        phase: Phase,
        ubatch: u32,
        experts: impl IntoIterator<Item = &'a [u16]>,
    ) {
        self.seq.push(seq);
        self.pos.push(pos);
        self.phase.push(phase);
        self.ubatch.push(ubatch);
        for (column, ids) in self.experts.iter_mut().zip(experts) {
            column.extend_from_slice(ids);
        }
    }

    /// Appends all tokens of `other`.
    pub fn append(&mut self, other: Self) {
        self.seq.extend(other.seq);
        self.pos.extend(other.pos);
        self.phase.extend(other.phase);
        self.ubatch.extend(other.ubatch);
        for (column, ids) in self.experts.iter_mut().zip(other.experts) {
            column.extend(ids);
        }
    }
}

/// A routing trace: metadata and per-token expert selections.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Trace {
    /// Layers, provenance and sequences.
    pub meta: Meta,
    /// Routing data.
    pub tokens: Tokens,
}

impl Trace {
    /// Expert ids selected by token `token` in the `layer`-th traced layer.
    pub fn experts(&self, layer: usize, token: usize) -> &[u16] {
        let k = self.meta.layers[layer].top_k as usize;
        &self.tokens.experts[layer][token * k..(token + 1) * k]
    }

    /// Checks the invariants every reader and writer relies on.
    pub fn validate(&self) -> Result<(), Error> {
        let mut check = Validator::new(&self.meta)?;
        check.tokens(&self.tokens)
    }

    /// Checks that the trace was recorded for `model` and covers its MoE layers.
    pub fn check_model(&self, model: &ModelLayout) -> Result<(), Error> {
        let expected = Meta::for_model(model, self.meta.provenance, String::new());
        if let Some(fp) = &self.meta.fingerprint {
            if *fp != model.fingerprint.to_string() {
                return Err(Error::Model(format!(
                    "the trace was recorded for model {fp}, this model is {}; {FIX}",
                    model.fingerprint
                )));
            }
        }
        if self.meta.layers != expected.layers {
            return Err(Error::Model(format!(
                "trace layers {} differ from the model's MoE layers {}; {FIX}",
                describe(&self.meta.layers),
                describe(&expected.layers)
            )));
        }
        Ok(())
    }
}

/// How to resolve a trace that does not fit the model.
const FIX: &str =
    "pass the model the trace was recorded on, or record one for this model with `hotset capture`";

/// `block:experts/top_k` for each layer, for error messages.
fn describe(layers: &[LayerMeta]) -> String {
    let all: Vec<String> = layers
        .iter()
        .map(|l| format!("{}:{}/{}", l.block, l.experts, l.top_k))
        .collect();
    format!("[{}]", all.join(", "))
}

/// Checks tokens chunk by chunk, carrying per-sequence state across chunks.
pub(crate) struct Validator<'a> {
    meta: &'a Meta,
    last_pos: Vec<Option<u32>>,
}

impl<'a> Validator<'a> {
    pub(crate) fn new(meta: &'a Meta) -> Result<Self, Error> {
        if meta.layers.is_empty() {
            return Err(Error::Invalid("the trace has no layers".into()));
        }
        for (i, l) in meta.layers.iter().enumerate() {
            if i > 0 && meta.layers[i - 1].block >= l.block {
                return Err(Error::Invalid(
                    "layers must be in increasing block order".into(),
                ));
            }
            if !(1..=1 << 16).contains(&l.experts) || !(1..=l.experts).contains(&l.top_k) {
                return Err(Error::Invalid(format!(
                    "block {} has {} experts and top_k {}; expected 1 to 65536 experts and top_k 1 to experts",
                    l.block, l.experts, l.top_k
                )));
            }
        }
        Ok(Self {
            meta,
            last_pos: vec![None; meta.sequences.len()],
        })
    }

    pub(crate) fn tokens(&mut self, t: &Tokens) -> Result<(), Error> {
        let n = t.len();
        let lens_match = [t.pos.len(), t.phase.len(), t.ubatch.len()]
            .iter()
            .all(|&len| len == n)
            && t.experts.len() == self.meta.layers.len()
            && t.experts
                .iter()
                .zip(&self.meta.layers)
                .all(|(ids, l)| ids.len() == n * l.top_k as usize);
        if !lens_match {
            return Err(Error::Invalid("token columns differ in length".into()));
        }
        for i in 0..n {
            let (seq, pos) = (t.seq[i], t.pos[i]);
            let last = self.last_pos.get_mut(seq as usize).ok_or_else(|| {
                Error::Invalid(format!(
                    "token {i} names sequence {seq}, but the trace has {} sequences",
                    self.meta.sequences.len()
                ))
            })?;
            if last.is_some_and(|p| p >= pos) {
                return Err(Error::Invalid(format!(
                    "sequence {seq}: position {pos} does not follow position {}",
                    last.unwrap_or_default()
                )));
            }
            *last = Some(pos);
        }
        for (l, ids) in self.meta.layers.iter().zip(&t.experts) {
            let k = l.top_k as usize;
            // Token index that last selected each expert; linear in top_k.
            let mut seen = vec![usize::MAX; l.experts as usize];
            for (i, event) in ids.chunks_exact(k).enumerate() {
                for &e in event {
                    let Some(last) = seen.get_mut(usize::from(e)) else {
                        return Err(Error::Invalid(format!(
                            "block {}, sequence {} position {}: expert {e} out of {} experts",
                            l.block, t.seq[i], t.pos[i], l.experts
                        )));
                    };
                    if std::mem::replace(last, i) == i {
                        return Err(Error::Invalid(format!(
                            "block {}, sequence {} position {}: expert {e} selected twice",
                            l.block, t.seq[i], t.pos[i]
                        )));
                    }
                }
            }
        }
        Ok(())
    }
}
