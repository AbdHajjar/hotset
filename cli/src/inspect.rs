use std::fmt::Write as _;
use std::path::Path;

use anyhow::Context as _;
use hotset_model::{Fingerprint, ModelLayout, SizeClass};
use serde::Serialize;

#[derive(Serialize)]
struct Report<'a> {
    #[serde(flatten)]
    layout: &'a ModelLayout,
    expert_bytes: u64,
    size_classes: Vec<SizeClass>,
    #[serde(skip_serializing_if = "Option::is_none")]
    full_hash: Option<Fingerprint>,
}

pub fn run(model: &Path, json: bool, full_hash: bool) -> anyhow::Result<()> {
    let read = || format!("reading {}", model.display());
    let layout = ModelLayout::open(model).with_context(read)?;
    let full_hash = full_hash
        .then(|| hotset_model::full_hash(model))
        .transpose()
        .with_context(read)?;
    let report = Report {
        layout: &layout,
        expert_bytes: layout.expert_bytes(),
        size_classes: layout.size_classes(),
        full_hash,
    };
    if json {
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else {
        print!("{}", table(&report));
    }
    Ok(())
}

fn table(r: &Report<'_>) -> String {
    let l = r.layout;
    let mut out = String::new();
    let mut line = |label: &str, value: String| {
        writeln!(out, "{label:<12} {value}").expect("writing to a String");
    };
    line("arch", l.arch.clone());
    line(
        "blocks",
        format!("{} ({} with experts)", l.n_blocks, l.moe_layers.len()),
    );
    if !l.dense_blocks.is_empty() {
        line("dense blocks", blocks(&l.dense_blocks));
    }
    if !l.mtp_blocks.is_empty() {
        line("mtp blocks", blocks(&l.mtp_blocks));
    }
    line("experts", bytes(r.expert_bytes));
    line("dense", bytes(l.dense_bytes));
    if l.dense_read_bytes != l.dense_bytes {
        line("dense/token", bytes(l.dense_read_bytes));
    }
    line("fingerprint", l.fingerprint.to_string());
    if let Some(hash) = r.full_hash {
        line("full hash", hash.to_string());
    }
    if l.moe_layers.is_empty() {
        return out;
    }

    writeln!(out, "\nblock  experts  top_k  expert size  parts").expect("writing to a String");
    for layer in &l.moe_layers {
        let parts: Vec<String> = layer
            .parts
            .iter()
            .map(|p| {
                let derived = if p.size_derived { " (derived)" } else { "" };
                format!("{} {} {}{derived}", p.kind, p.dtype, bytes(p.expert_stride))
            })
            .collect();
        writeln!(
            out,
            "{:<6} {:<8} {:<6} {:<12} {}",
            layer.block,
            layer.n_experts,
            layer.top_k,
            bytes(layer.expert_bytes()),
            parts.join(", ")
        )
        .expect("writing to a String");
    }

    writeln!(out, "\nsize class   blocks").expect("writing to a String");
    for class in &r.size_classes {
        writeln!(
            out,
            "{:<12} {}",
            bytes(class.expert_bytes),
            blocks(&class.blocks)
        )
        .expect("writing to a String");
    }
    out
}

/// `1536` as `1.50 KiB`; exact below 1 KiB.
pub fn bytes(n: u64) -> String {
    const UNITS: [&str; 4] = ["KiB", "MiB", "GiB", "TiB"];
    if n < 1024 {
        return format!("{n} B");
    }
    #[expect(clippy::cast_precision_loss, reason = "display only")]
    let mut v = n as f64 / 1024.0;
    let mut unit = 0;
    while v >= 1024.0 && unit + 1 < UNITS.len() {
        v /= 1024.0;
        unit += 1;
    }
    format!("{v:.2} {}", UNITS[unit])
}

/// Sorted block indices with runs collapsed: `0-3, 7, 9-10`.
fn blocks(list: &[u32]) -> String {
    let mut runs: Vec<(u32, u32)> = Vec::new();
    for &b in list {
        match runs.last_mut() {
            Some((_, end)) if *end + 1 == b => *end = b,
            _ => runs.push((b, b)),
        }
    }
    runs.iter()
        .map(|&(a, b)| {
            if a == b {
                a.to_string()
            } else {
                format!("{a}-{b}")
            }
        })
        .collect::<Vec<_>>()
        .join(", ")
}

#[cfg(test)]
mod tests {
    use super::{blocks, bytes};

    #[test]
    fn bytes_use_binary_units() {
        assert_eq!(bytes(0), "0 B");
        assert_eq!(bytes(1023), "1023 B");
        assert_eq!(bytes(1536), "1.50 KiB");
        assert_eq!(bytes(3 << 30), "3.00 GiB");
    }

    #[test]
    fn block_runs_are_collapsed() {
        assert_eq!(blocks(&[]), "");
        assert_eq!(blocks(&[0, 1, 2, 3, 7, 9, 10]), "0-3, 7, 9-10");
    }
}
