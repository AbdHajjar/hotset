//! Describes and measures memory tiers and the links between them.
//!
//! A [`Profile`] lists the tiers experts can live in (VRAM, RAM, SSD), the
//! links that move them between tiers, and calibration runs that compare
//! measured decode speed with the model's prediction. It is stored as TOML;
//! every number carries its [`Source`].

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

mod os;
#[cfg(windows)]
mod overlapped;
mod probe;
mod read;
mod region;
#[cfg(target_os = "linux")]
mod uring;

pub use os::{ALIGN, open_direct, read_at, usable_memory};
pub use probe::{ProbeOptions, probe};
pub use read::{Backend, Job, Reader};
pub use region::Region;

/// Why a profile could not be read, written or measured.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    /// The file could not be read or written.
    #[error("{path}: {source}")]
    Io {
        /// File or directory involved.
        path: PathBuf,
        /// Underlying error.
        source: std::io::Error,
    },
    /// The probe directory is on a filesystem kept in RAM.
    #[error("{path} is backed by RAM ({reason}); probe a directory on the SSD")]
    RamBacked {
        /// Directory given to the probe.
        path: PathBuf,
        /// What gave it away.
        reason: String,
    },
    /// The installed RAM could not be read from the OS.
    #[error("reading the installed RAM size: {0}")]
    RamSize(std::io::Error),
    /// The file is not a valid profile.
    #[error("{path}: {message}")]
    Invalid {
        /// File involved.
        path: PathBuf,
        /// What is wrong.
        message: String,
    },
}

/// Memory tiers, links and calibration runs of one machine.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Profile {
    /// Tiers, fastest first by convention.
    #[serde(default, rename = "tier")]
    pub tiers: Vec<Tier>,
    /// Links between tiers.
    #[serde(default, rename = "link", skip_serializing_if = "Vec::is_empty")]
    pub links: Vec<Link>,
    /// Processor facts.
    pub system: System,
    /// Measured runs used to correct predictions.
    #[serde(default, rename = "calibration", skip_serializing_if = "Vec::is_empty")]
    pub calibrations: Vec<Calibration>,
}

/// Where a number comes from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Source {
    /// Measured by `hotset probe`.
    Measured,
    /// Copied from a datasheet.
    Datasheet,
    /// Entered by the user from their own measurement.
    User,
}

/// One place experts can live.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Tier {
    /// Name links and commands refer to, e.g. `vram`.
    pub name: String,
    /// Bytes the tier holds.
    pub capacity_bytes: u64,
    /// Read bandwidth of the device computing on this tier, in GB/s.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub read_gbps: Option<f64>,
    /// Weight bytes per second the engine computes through on this tier,
    /// in GB/s; replaces `read_gbps` in compute terms when set.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub compute_gbps: Option<f64>,
    /// Read throughput by request size and queue depth, for block devices.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub curve: Vec<CurvePoint>,
    /// Latency of one small read, in microseconds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub latency_us: Option<f64>,
    /// Where the numbers come from.
    pub source: Source,
}

/// Read throughput at one request size and queue depth.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CurvePoint {
    /// Bytes per request.
    pub block: u64,
    /// Requests in flight.
    pub qd: u32,
    /// Throughput in GB/s.
    pub gbps: f64,
    /// Backend that kept the requests in flight.
    #[serde(default, skip_serializing_if = "is_threads")]
    pub backend: Backend,
}

/// Leaves the default out of profiles, so older profiles keep their text
/// and fingerprint.
#[expect(
    clippy::trivially_copy_pass_by_ref,
    reason = "serde passes a reference"
)]
fn is_threads(backend: &Backend) -> bool {
    *backend == Backend::Threads
}

/// A path that copies bytes from one tier into another.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Link {
    /// Tier the bytes are read from.
    pub from: String,
    /// Tier the bytes are written to.
    pub to: String,
    /// Bandwidth in GB/s.
    pub gbps: f64,
    /// Where the number comes from.
    pub source: Source,
}

/// Processor facts that change what placement can gain.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct System {
    /// CPU and GPU share one memory, so offloading to the CPU frees nothing.
    pub unified_memory: bool,
    /// Vector extensions the CPU supports, e.g. `avx2`.
    pub cpu_isa: Vec<String>,
    /// Logical cores.
    pub cores: u32,
}

/// One measured decode run next to the model's prediction for it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Calibration {
    /// Predicted decode tokens per second.
    pub predicted_tps: f64,
    /// Measured decode tokens per second.
    pub measured_tps: f64,
    /// What was run, e.g. the engine command line and version.
    pub note: String,
}

/// Measured over predicted speed across a profile's calibration runs.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct Efficiency {
    /// Geometric mean of the ratios.
    pub center: f64,
    /// Smallest ratio.
    pub low: f64,
    /// Largest ratio.
    pub high: f64,
    /// Number of runs.
    pub runs: usize,
}

impl Profile {
    /// Reads and checks a TOML profile.
    pub fn load(path: &Path) -> Result<Self, Error> {
        let text = std::fs::read_to_string(path).map_err(|source| Error::Io {
            path: path.into(),
            source,
        })?;
        Self::parse(path, &text)
    }

    /// Appends a calibration run to the profile at `path`, leaving the rest
    /// of the file as written, and returns the updated profile.
    pub fn record(path: &Path, run: &Calibration) -> Result<Self, Error> {
        #[derive(Serialize)]
        struct Runs<'a> {
            calibration: &'a [Calibration],
        }
        let io = |source| Error::Io {
            path: path.into(),
            source,
        };
        let invalid = |message: String| Error::Invalid {
            path: path.into(),
            message,
        };
        let old = std::fs::read_to_string(path).map_err(io)?;
        let mut profile = Self::parse(path, &old)?;
        profile.calibrations.push(run.clone());
        profile.check().map_err(invalid)?;
        let table = toml::to_string(&Runs {
            calibration: std::slice::from_ref(run),
        })
        .expect("calibration runs serialize to TOML");
        let gap = if old.is_empty() || old.ends_with('\n') {
            "\n"
        } else {
            "\n\n"
        };
        let added = format!("{gap}{table}");
        // The run is valid, so the appended file fails only where an inline
        // `calibration = [...]` array cannot take another table.
        if let Err(e) = toml::from_str::<Self>(&format!("{old}{added}")) {
            return Err(invalid(format!(
                "cannot append a [[calibration]] table; write the existing runs as [[calibration]] tables: {e}"
            )));
        }
        std::fs::OpenOptions::new()
            .append(true)
            .open(path)
            .and_then(|mut f| std::io::Write::write_all(&mut f, added.as_bytes()))
            .map_err(io)?;
        Ok(profile)
    }

    fn parse(path: &Path, text: &str) -> Result<Self, Error> {
        let invalid = |message: String| Error::Invalid {
            path: path.into(),
            message,
        };
        let profile: Self = toml::from_str(text).map_err(|e| invalid(e.to_string()))?;
        profile.check().map_err(invalid)?;
        Ok(profile)
    }

    /// Writes the profile as TOML.
    pub fn save(&self, path: &Path) -> Result<(), Error> {
        let text = toml::to_string(self).expect("profiles serialize to TOML");
        std::fs::write(path, text).map_err(|source| Error::Io {
            path: path.into(),
            source,
        })
    }

    /// The tier called `name`.
    pub fn tier(&self, name: &str) -> Option<&Tier> {
        self.tiers.iter().find(|t| t.name == name)
    }

    /// The link copying from tier `from` into tier `to`.
    pub fn link(&self, from: &str, to: &str) -> Option<&Link> {
        self.links.iter().find(|l| l.from == from && l.to == to)
    }

    /// Hex hash of the tiers, links and system, not of the calibration runs.
    pub fn fingerprint(&self) -> String {
        #[derive(Serialize)]
        struct Hardware<'a> {
            tier: &'a [Tier],
            link: &'a [Link],
            system: &'a System,
        }
        let text = toml::to_string(&Hardware {
            tier: &self.tiers,
            link: &self.links,
            system: &self.system,
        })
        .expect("profiles serialize to TOML");
        blake3::hash(text.as_bytes()).to_hex()[..16].to_owned()
    }

    /// Measured over predicted speed, if any calibration run is recorded.
    pub fn efficiency(&self) -> Option<Efficiency> {
        let ratios: Vec<f64> = self
            .calibrations
            .iter()
            .map(|c| c.measured_tps / c.predicted_tps)
            .collect();
        if ratios.is_empty() {
            return None;
        }
        #[expect(clippy::cast_precision_loss, reason = "a handful of runs")]
        let n = ratios.len() as f64;
        Some(Efficiency {
            center: (ratios.iter().map(|r| r.ln()).sum::<f64>() / n).exp(),
            low: ratios.iter().copied().fold(f64::INFINITY, f64::min),
            high: ratios.iter().copied().fold(0.0, f64::max),
            runs: ratios.len(),
        })
    }

    fn check(&self) -> Result<(), String> {
        let positive = |what: String, x: f64| {
            if x.is_finite() && x > 0.0 {
                Ok(())
            } else {
                Err(format!("{what} must be a positive number, not {x}"))
            }
        };
        for (i, t) in self.tiers.iter().enumerate() {
            if self.tiers[..i].iter().any(|u| u.name == t.name) {
                return Err(format!("tier `{}` is listed twice", t.name));
            }
            if t.read_gbps.is_none() && t.curve.is_empty() {
                return Err(format!("tier `{}` needs read_gbps or a curve", t.name));
            }
            if let Some(x) = t.read_gbps {
                positive(format!("read_gbps of tier `{}`", t.name), x)?;
            }
            if let Some(x) = t.compute_gbps {
                positive(format!("compute_gbps of tier `{}`", t.name), x)?;
            }
            for p in &t.curve {
                positive(format!("curve gbps of tier `{}`", t.name), p.gbps)?;
                if p.block == 0 || p.qd == 0 {
                    return Err(format!("curve of tier `{}` has a zero block or qd", t.name));
                }
            }
            if let Some(x) = t.latency_us {
                if !(x.is_finite() && x >= 0.0) {
                    return Err(format!("latency_us of tier `{}` is {x}", t.name));
                }
            }
        }
        for l in &self.links {
            for end in [&l.from, &l.to] {
                if self.tier(end).is_none() {
                    return Err(format!("link {} -> {}: no tier `{end}`", l.from, l.to));
                }
            }
            positive(format!("gbps of link {} -> {}", l.from, l.to), l.gbps)?;
        }
        for c in &self.calibrations {
            positive(format!("predicted_tps of `{}`", c.note), c.predicted_tps)?;
            positive(format!("measured_tps of `{}`", c.note), c.measured_tps)?;
        }
        Ok(())
    }
}

impl Tier {
    /// Read throughput in GB/s for `qd` requests of `block` bytes in flight:
    /// the nearest curve point on a log scale, the fastest backend's if
    /// several are as near, else `read_gbps`.
    pub fn gbps_at(&self, block: u64, qd: u32) -> f64 {
        #[expect(clippy::cast_precision_loss, reason = "a distance on a log scale")]
        let distance = |p: &CurvePoint| {
            (p.block as f64 / block.max(1) as f64).ln().abs()
                + (f64::from(p.qd) / f64::from(qd.max(1))).ln().abs()
        };
        self.curve
            .iter()
            .min_by(|a, b| {
                distance(a)
                    .total_cmp(&distance(b))
                    .then(b.gbps.total_cmp(&a.gbps))
            })
            .map_or_else(|| self.read_gbps.unwrap_or(0.0), |p| p.gbps)
    }

    /// The backends the curve has points for, in order of first appearance.
    pub fn backends(&self) -> Vec<Backend> {
        let mut found = Vec::new();
        for p in &self.curve {
            if !found.contains(&p.backend) {
                found.push(p.backend);
            }
        }
        found
    }

    /// This tier with only the curve points measured with `backend`.
    #[must_use]
    pub fn with_backend(&self, backend: Backend) -> Tier {
        Tier {
            curve: self
                .curve
                .iter()
                .filter(|p| p.backend == backend)
                .copied()
                .collect(),
            ..self.clone()
        }
    }

    /// This tier as it predicts reads through `backend`: its own curve
    /// points, or the threads curve when that is the only one measured;
    /// `None` when other backends were measured but not this one.
    #[must_use]
    pub fn curve_for(&self, backend: Backend) -> Option<Tier> {
        let measured = self.backends();
        if measured.is_empty() || measured.contains(&backend) {
            Some(self.with_backend(backend))
        } else if measured == [Backend::Threads] {
            // shortcut: predicts another backend with the threads curve; probe again to compare.
            Some(self.clone())
        } else {
            None
        }
    }

    /// Weight bytes per second, in GB/s, the engine computes through on
    /// this tier: `compute_gbps`, else `read_gbps`.
    pub fn compute_rate(&self) -> Option<f64> {
        self.compute_gbps.or(self.read_gbps)
    }

    /// Highest read throughput in GB/s the tier reaches.
    pub fn peak_gbps(&self) -> f64 {
        self.curve
            .iter()
            .map(|p| p.gbps)
            .chain(self.read_gbps)
            .fold(0.0, f64::max)
    }
}
