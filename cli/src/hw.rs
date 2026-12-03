use std::fmt::Write as _;
use std::path::Path;

use anyhow::bail;
use hotset_hw::{Calibration, ProbeOptions, Profile};

use crate::inspect::bytes;

pub fn probe(dir: &Path, out: &Path, file_bytes: u64) -> anyhow::Result<()> {
    let profile = hotset_hw::probe(
        dir,
        &ProbeOptions {
            file_bytes,
            ..ProbeOptions::default()
        },
    )?;
    profile.save(out)?;
    print!("{}", summary(&profile));
    println!("wrote {}", out.display());
    Ok(())
}

pub fn calibrate(path: &Path, predicted: f64, measured: f64, note: String) -> anyhow::Result<()> {
    let run = Calibration {
        predicted_tps: predicted,
        measured_tps: measured,
        note,
    };
    let profile = Profile::record(path, &run)?;
    let e = profile.efficiency().expect("one run was just added");
    println!(
        "{} run{}: measured {:.2}x to {:.2}x of predicted, geometric mean {:.2}x",
        e.runs,
        if e.runs == 1 { "" } else { "s" },
        e.low,
        e.high,
        e.center
    );
    Ok(())
}

/// Parses a positive, finite tokens-per-second value.
pub fn parse_tps(s: &str) -> anyhow::Result<f64> {
    let tps: f64 = s.parse()?;
    if !(tps.is_finite() && tps > 0.0) {
        bail!("{s} is not a positive tok/s value");
    }
    Ok(tps)
}

/// Tiers and links of `profile`, one line each, curves as a grid.
pub fn summary(profile: &Profile) -> String {
    let mut out = String::new();
    for t in &profile.tiers {
        let _ = write!(out, "{:<6} {:>10}", t.name, bytes(t.capacity_bytes));
        if let Some(gbps) = t.read_gbps {
            let _ = write!(out, "  read {gbps:.1} GB/s");
        }
        if let Some(us) = t.latency_us {
            let _ = write!(out, "  4K latency {us:.1} us");
        }
        let _ = writeln!(out, "  ({:?})", t.source);
        for p in &t.curve {
            let _ = writeln!(
                out,
                "       {:>8} x qd {:<3} {:>6.2} GB/s  {}",
                bytes(p.block),
                p.qd,
                p.gbps,
                p.backend
            );
        }
    }
    for l in &profile.links {
        let _ = writeln!(
            out,
            "link {} -> {}  {:.1} GB/s  ({:?})",
            l.from, l.to, l.gbps, l.source
        );
    }
    out
}
