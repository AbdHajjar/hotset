//! Importers for routing traces recorded by other tools.
//!
//! Every importer binds the trace to a model layout: source layer indices are
//! GGUF block indices, and each token must route through every MoE layer of
//! the model with its `top_k`. Prompt tokens of a sequence share one
//! micro-batch; every decode token is its own micro-batch.

pub mod cachelab;
pub mod megatron;
pub mod mosl;
mod npy;

use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;

use hotset_model::ModelLayout;

use crate::Error;

/// Index of block `block` among the model's MoE layers.
fn slot(model: &ModelLayout, block: u32) -> Result<usize, Error> {
    model
        .moe_layers
        .iter()
        .position(|l| l.block == block)
        .ok_or_else(|| {
            Error::Model(format!(
                "the trace routes block {block}, which is not a MoE block of the model"
            ))
        })
}

/// Checks that a source layer selects as many experts per token as the model.
fn check_width(model: &ModelLayout, slot: usize, width: usize) -> Result<(), Error> {
    let l = &model.moe_layers[slot];
    if width == l.top_k as usize {
        return Ok(());
    }
    Err(Error::Model(format!(
        "block {} selects {width} experts per token in the trace, the model selects {}",
        l.block, l.top_k
    )))
}

fn open(path: &Path) -> Result<BufReader<File>, Error> {
    File::open(path)
        .map(BufReader::new)
        .map_err(|source| Error::Io {
            path: path.into(),
            source,
        })
}

/// Non-blank lines of `path` with their 1-based line numbers.
fn lines(path: &Path) -> Result<impl Iterator<Item = Result<(usize, String), Error>>, Error> {
    let path_buf = path.to_path_buf();
    Ok(open(path)?
        .lines()
        .enumerate()
        .map(move |(i, line)| {
            line.map(|l| (i + 1, l)).map_err(|source| Error::Io {
                path: path_buf.clone(),
                source,
            })
        })
        .filter(|r| r.as_ref().map_or(true, |(_, l)| !l.trim().is_empty())))
}
