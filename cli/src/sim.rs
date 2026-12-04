use std::fmt::Write as _;
use std::path::Path;

use anyhow::{Context as _, bail};
use clap::ValueEnum;
use hotset_hw::Profile;
use hotset_model::ModelLayout;
use hotset_sim::{Comparison, Scope, Semantics, Settings, Tiers, compare};
use hotset_trace::hst;
use serde::Serialize;

use crate::inspect::bytes;

/// How `hotset simulate` divides the budget.
#[derive(Clone, Copy, ValueEnum)]
pub enum ScopeArg {
    /// An equal share per layer.
    Layer,
    /// One pool per expert size class.
    Global,
}

/// What `hotset simulate` and `hotset plan` do with a miss.
#[derive(Clone, Copy, ValueEnum)]
pub enum SemanticsArg {
    /// Copy it into the fast tier.
    Fetch,
    /// Compute it where it lives; admit by choice.
    Bypass,
}

impl From<SemanticsArg> for Semantics {
    fn from(arg: SemanticsArg) -> Self {
        match arg {
            SemanticsArg::Fetch => Self::Fetch,
            SemanticsArg::Bypass => Self::Bypass,
        }
    }
}

pub struct Args<'a> {
    pub trace: &'a Path,
    pub model: &'a Path,
    pub budget: u64,
    pub scope: ScopeArg,
    pub semantics: SemanticsArg,
    pub profile: Option<&'a Path>,
    pub half_life: f64,
    pub admit: f64,
    pub prefetch: Option<f64>,
    pub hw: Option<&'a Path>,
    pub fast: Option<&'a str>,
    pub slow: Option<&'a str>,
    pub json: bool,
}

#[derive(Serialize)]
struct Report {
    #[serde(flatten)]
    comparison: Comparison,
    static_pins_from: String,
}

pub fn run(args: &Args<'_>) -> anyhow::Result<()> {
    let model = ModelLayout::open(args.model)
        .with_context(|| format!("reading {}", args.model.display()))?;
    let trace = hst::read(args.trace)?;
    trace.check_model(&model)?;
    let pins_from = args.profile.map(hst::read).transpose()?;
    if let Some(p) = &pins_from {
        p.check_model(&model)?;
    }
    let hw = args.hw.map(Profile::load).transpose()?;
    let tiers = hw
        .as_ref()
        .map(|hw| Tiers::pick(hw, args.fast, args.slow))
        .transpose()?;
    let settings = Settings {
        budget: args.budget,
        scope: match args.scope {
            ScopeArg::Layer => Scope::Layer,
            ScopeArg::Global => Scope::Global,
        },
        semantics: args.semantics.into(),
        half_life: args.half_life,
        admit: args.admit,
        prefetch: args.prefetch,
    };
    let comparison = compare(
        &model,
        &trace,
        pins_from.as_ref(),
        &settings,
        hw.as_ref().zip(tiers),
    )?;
    let report = Report {
        comparison,
        static_pins_from: args
            .profile
            .map_or("this trace".into(), |p| p.display().to_string()),
    };
    if args.json {
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else {
        print!("{}", table(&report));
    }
    Ok(())
}

/// The report with MIN as the reference.
fn table(report: &Report) -> String {
    let r = &report.comparison;
    let mut out = String::new();
    let _ = writeln!(
        out,
        "budget {}, {} scope, {}: {} pool{}, {} expert slots; static pins from {}",
        bytes(r.budget),
        r.scope.name(),
        match r.prefetch {
            Some(accuracy) => format!("{}, prefetch {accuracy:.2}", r.semantics.name()),
            None => r.semantics.name().to_owned(),
        },
        r.pools.len(),
        if r.pools.len() == 1 { "" } else { "s" },
        r.pools.iter().map(|p| p.slots).sum::<usize>(),
        report.static_pins_from,
    );
    let _ = write!(
        out,
        "{:<12} {:>9} {:>12} {:>12} {:>12} {:>7}",
        "policy", "hit rate", "misses", "admissions", "moved", "of min"
    );
    if let Some(hw) = &r.hardware {
        let _ = write!(out, " {:>10} {:>8}", "tok/s", "of bound");
        if hw.calibration.is_some() {
            let _ = write!(out, " {:>17}", "expected tok/s");
        }
    }
    out.push('\n');
    let min_hits = r
        .policies
        .iter()
        .find(|row| row.policy == "min")
        .map_or(0, |row| row.hits);
    for row in &r.policies {
        let of_min = if min_hits == 0 {
            "-".to_owned()
        } else {
            format!("{:.1}%", percent(row.hits, min_hits))
        };
        let _ = write!(
            out,
            "{:<12} {:>8.2}% {:>12} {:>12} {:>12} {:>7}",
            row.policy,
            percent(row.hits, row.requests),
            row.misses,
            row.admissions,
            bytes(row.bytes_moved),
            of_min,
        );
        if let (Some(hw), Some(t)) = (&r.hardware, row.timing) {
            let of_bound = 100.0 * hw.bound_seconds / t.seconds;
            let _ = write!(out, " {:>10.2} {:>7.1}%", t.tokens_per_second(), of_bound);
        }
        if let Some([low, high]) = row.expected_tps {
            let _ = write!(out, " {:>17}", format!("{low:.2}-{high:.2}"));
        }
        out.push('\n');
    }
    if let Some(hw) = &r.hardware {
        let _ = writeln!(
            out,
            "speed of light {:.2} tok/s on fast tier `{}` and slow tier `{}`, profile {}",
            hw.bound_tokens_per_second, hw.fast, hw.slow, hw.profile
        );
        let _ = match hw.calibration {
            Some(e) => writeln!(
                out,
                "calibrated on {} run{}: measured {:.2}x to {:.2}x of predicted",
                e.runs,
                if e.runs == 1 { "" } else { "s" },
                e.low,
                e.high
            ),
            None => writeln!(
                out,
                "uncalibrated: tok/s assumes the profile's bandwidths; record real runs with `hotset calibrate`"
            ),
        };
    }
    out
}

#[expect(clippy::cast_precision_loss, reason = "display only")]
fn percent(part: u64, whole: u64) -> f64 {
    if whole == 0 {
        0.0
    } else {
        100.0 * part as f64 / whole as f64
    }
}

/// Parses `123`, `512K`, `8G` or `1TiB` as bytes; suffixes are binary.
pub fn parse_bytes(s: &str) -> anyhow::Result<u64> {
    let digits = s.find(|c: char| !c.is_ascii_digit()).unwrap_or(s.len());
    let (n, unit) = s.split_at(digits);
    let shift = match unit {
        "" | "B" => 0,
        "K" | "KB" | "KiB" => 10,
        "M" | "MB" | "MiB" => 20,
        "G" | "GB" | "GiB" => 30,
        "T" | "TB" | "TiB" => 40,
        _ if unit.starts_with(['.', ',']) => {
            bail!("{s:?} is not a whole number; use a smaller unit, e.g. `2560M` for 2.5G")
        }
        _ => bail!("unknown size suffix in {s:?}; use K, M, G or T"),
    };
    let n: u64 = n
        .parse()
        .with_context(|| format!("{s:?} is not a byte size"))?;
    n.checked_mul(1 << shift)
        .with_context(|| format!("{s} does not fit in 64 bits"))
}

#[cfg(test)]
mod tests {
    use super::parse_bytes;

    #[test]
    fn byte_sizes_take_binary_suffixes() {
        assert_eq!(parse_bytes("123").unwrap(), 123);
        assert_eq!(parse_bytes("8G").unwrap(), 8 << 30);
        assert_eq!(parse_bytes("512MiB").unwrap(), 512 << 20);
        assert_eq!(parse_bytes("2KB").unwrap(), 2048);
        assert!(parse_bytes("1.5G").is_err());
        assert!(parse_bytes("G").is_err());
        assert!(parse_bytes("8X").is_err());
        assert!(parse_bytes("16777216T").is_err());
        assert!(parse_bytes("8iB").is_err());
        assert!(parse_bytes("8BB").is_err());
        assert!(parse_bytes("8GBiB").is_err());
        assert_eq!(parse_bytes("8B").unwrap(), 8);
    }
}
