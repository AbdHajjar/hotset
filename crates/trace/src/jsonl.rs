//! Plain JSONL export, the fallback for tools that cannot read `.hst`.
//!
//! The first line holds the metadata, every later line one token:
//!
//! ```text
//! {"hotset_trace":1,"meta":{"layers":[{"block":0,"experts":8,"top_k":2}],...}}
//! {"seq":0,"pos":0,"phase":"prefill","ubatch":0,"experts":[[3,5]]}
//! ```
//!
//! `experts` holds one array of `top_k` ids per traced layer, in layer order.
//! Unknown fields are rejected so that typos do not pass silently.

use std::fmt;
use std::io::{BufRead, Write};

use serde::{Deserialize, Serialize};

use crate::{Error, Meta, Phase, Tokens, Trace};

const VERSION: u32 = 1;

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Header {
    hotset_trace: u32,
    meta: Meta,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Token {
    seq: u32,
    pos: u32,
    phase: Phase,
    ubatch: u32,
    experts: Vec<Vec<u16>>,
}

/// Validates `trace` and writes it as JSONL.
pub fn write(mut out: impl Write, trace: &Trace) -> Result<(), Error> {
    trace.validate()?;
    let header = Header {
        hotset_trace: VERSION,
        meta: trace.meta.clone(),
    };
    serde_json::to_writer(&mut out, &header).map_err(std::io::Error::from)?;
    writeln!(out)?;
    let t = &trace.tokens;
    for i in 0..t.len() {
        let token = Token {
            seq: t.seq[i],
            pos: t.pos[i],
            phase: t.phase[i],
            ubatch: t.ubatch[i],
            experts: (0..t.experts.len())
                .map(|l| trace.experts(l, i).to_vec())
                .collect(),
        };
        serde_json::to_writer(&mut out, &token).map_err(std::io::Error::from)?;
        writeln!(out)?;
    }
    Ok(())
}

/// Reads and validates a JSONL trace.
pub fn read(input: impl BufRead) -> Result<Trace, Error> {
    let mut lines = input.lines().enumerate();
    let (_, first) = lines
        .next()
        .ok_or_else(|| malformed(1, "the file is empty"))?;
    let header: Header = serde_json::from_str(&first?).map_err(|e| malformed(1, e))?;
    if header.hotset_trace != VERSION {
        return Err(Error::Unsupported(format!(
            "JSONL trace version {}; this build reads version {VERSION}",
            header.hotset_trace
        )));
    }
    let meta = header.meta;
    let mut tokens = Tokens::new(meta.layers.len());
    for (i, line) in lines {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        let token: Token = serde_json::from_str(&line).map_err(|e| malformed(i + 1, e))?;
        let widths_match = token.experts.len() == meta.layers.len()
            && token
                .experts
                .iter()
                .zip(&meta.layers)
                .all(|(ids, l)| ids.len() == l.top_k as usize);
        if !widths_match {
            return Err(malformed(
                i + 1,
                "experts must hold one array of top_k ids per layer",
            ));
        }
        tokens.push(
            token.seq,
            token.pos,
            token.phase,
            token.ubatch,
            token.experts.iter().map(Vec::as_slice),
        );
    }
    let trace = Trace { meta, tokens };
    trace.validate()?;
    Ok(trace)
}

fn malformed(line: usize, reason: impl fmt::Display) -> Error {
    Error::Malformed {
        what: "JSONL trace",
        reason: format!("line {line}: {reason}"),
    }
}
