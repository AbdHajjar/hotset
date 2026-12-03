//! Measures RAM read bandwidth and SSD read throughput.

use std::fs::File;
use std::hint::black_box;
use std::io::{self, Write as _};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use crate::os::{self, ALIGN};
use crate::{Backend, CurvePoint, Error, Job, Profile, Reader, Source, System, Tier};

/// Sizes the probes use; the defaults take a few seconds on an SSD.
#[derive(Debug, Clone)]
pub struct ProbeOptions {
    /// Size of the temporary file the SSD probe writes and reads.
    pub file_bytes: u64,
    /// Request sizes of the SSD curve, multiples of 4096.
    pub blocks: Vec<u64>,
    /// Queue depths of the SSD curve.
    pub depths: Vec<u32>,
    /// Bytes read per curve point; points with more in flight are skipped.
    pub point_bytes: u64,
    /// Buffer the RAM probe sums.
    pub ram_bytes: u64,
}

impl Default for ProbeOptions {
    fn default() -> Self {
        Self {
            file_bytes: 1 << 30,
            blocks: vec![256 << 10, 1 << 20, 4 << 20, 8 << 20],
            depths: vec![1, 4, 16, 64],
            point_bytes: 256 << 20,
            ram_bytes: 1 << 30,
        }
    }
}

/// Bytes written per call while filling the probe file.
const CHUNK: u64 = 8 << 20;
/// Reads behind the latency median.
const LATENCY_READS: usize = 255;
/// Below this a 4 KiB direct read comes from RAM, not flash.
const RAM_LATENCY_US: f64 = 2.0;
const SEED: u64 = 0x9e37_79b9_7f4a_7c15;

/// Measures RAM and the SSD holding `dir` and returns them as tiers `ram`
/// and `ssd`; refuses a `dir` that lives in RAM.
pub fn probe(dir: &Path, options: &ProbeOptions) -> Result<Profile, Error> {
    let at = |path: &Path| {
        let path = path.to_owned();
        move |source| Error::Io { path, source }
    };
    if options
        .blocks
        .iter()
        .any(|&b| b == 0 || b % ALIGN as u64 != 0)
    {
        return Err(invalid(
            dir,
            "probe blocks must be positive multiples of 4096",
        ));
    }
    if let Some(kind) = os::ram_filesystem(dir).map_err(at(dir))? {
        return Err(Error::RamBacked {
            path: dir.into(),
            reason: format!("it is on a {kind}"),
        });
    }
    let ram = Tier {
        name: "ram".into(),
        capacity_bytes: os::ram_bytes().map_err(Error::RamSize)?,
        read_gbps: Some(ram_gbps(options.ram_bytes)),
        compute_gbps: None,
        curve: vec![],
        latency_us: None,
        source: Source::Measured,
    };
    let ssd = Tier {
        capacity_bytes: os::disk_bytes(dir).map_err(at(dir))?,
        ..ssd(dir, options)?
    };
    Ok(Profile {
        tiers: vec![ram, ssd],
        links: vec![],
        system: system(),
        calibrations: vec![],
    })
}

fn invalid(dir: &Path, message: &str) -> Error {
    Error::Invalid {
        path: dir.into(),
        message: message.into(),
    }
}

/// Best of three multithreaded sums over `bytes` of RAM, in GB/s.
fn ram_gbps(bytes: u64) -> f64 {
    let words = vec![1u64; usize::try_from(bytes / 8).unwrap_or(usize::MAX).max(1)];
    let threads = std::thread::available_parallelism().map_or(1, usize::from);
    let part = words.len().div_ceil(threads);
    (0..3)
        .map(|_| {
            let start = Instant::now();
            std::thread::scope(|s| {
                for chunk in words.chunks(part) {
                    s.spawn(|| black_box(chunk.iter().fold(0u64, |a, &w| a.wrapping_add(w))));
                }
            });
            gbps(8 * words.len() as u64, start.elapsed())
        })
        .fold(0.0, f64::max)
}

/// Removes the probe file however the probe ends.
struct Scratch(PathBuf);

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

/// The SSD tier without its capacity: latency and the throughput curve.
fn ssd(dir: &Path, options: &ProbeOptions) -> Result<Tier, Error> {
    let path = dir.join(format!("hotset-probe-{}.tmp", std::process::id()));
    let io = |source| Error::Io {
        path: path.clone(),
        source,
    };
    let mut writer = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&path)
        .map_err(io)?;
    let _scratch = Scratch(path.clone());
    let file_bytes = options.file_bytes.div_ceil(CHUNK).max(1) * CHUNK;
    fill(&mut writer, file_bytes).map_err(io)?;
    drop(writer);

    let grid: Vec<(u64, u32)> = options
        .blocks
        .iter()
        .flat_map(|&block| options.depths.iter().map(move |&qd| (block, qd)))
        .filter(|&(block, qd)| {
            qd > 0 && block <= file_bytes && block * u64::from(qd) <= options.point_bytes
        })
        .collect();
    if grid.is_empty() {
        return Err(invalid(dir, "no probe block and depth fits the read size"));
    }
    let mut curve: Vec<CurvePoint> = Backend::usable(&path)
        .into_iter()
        .flat_map(|backend| {
            grid.iter().map(move |&(block, qd)| CurvePoint {
                block,
                qd,
                gbps: 0.0,
                backend,
            })
        })
        .collect();
    // Best of two passes: a drive still flushing the file write reads at a
    // fraction of its speed for a second or two.
    for _ in 0..2 {
        for p in &mut curve {
            let batches = options.point_bytes / p.block / u64::from(p.qd);
            let gbps = throughput(&path, file_bytes, p, batches).map_err(io)?;
            p.gbps = p.gbps.max(gbps);
        }
    }
    let latency_us = latency_us(&os::open_direct(&path).map_err(io)?, file_bytes).map_err(io)?;
    if latency_us < RAM_LATENCY_US {
        return Err(Error::RamBacked {
            path: dir.into(),
            reason: format!("4 KiB direct reads take {latency_us:.2} us"),
        });
    }
    Ok(Tier {
        name: "ssd".into(),
        capacity_bytes: 0,
        read_gbps: None,
        compute_gbps: None,
        curve,
        latency_us: Some(latency_us),
        source: Source::Measured,
    })
}

/// Writes `bytes` of pseudo-random data, so no layer can compress or
/// deduplicate it, and flushes it to the device.
fn fill(file: &mut File, bytes: u64) -> io::Result<()> {
    // macOS has no direct reads; uncached writes keep the reads honest.
    #[cfg(target_os = "macos")]
    os::no_cache(file)?;
    let mut state = SEED;
    let mut buf = vec![0u8; usize::try_from(CHUNK).expect("8 MiB fits")];
    for _ in 0..bytes / CHUNK {
        for word in buf.chunks_exact_mut(8) {
            word.copy_from_slice(&next(&mut state).to_le_bytes());
        }
        file.write_all(&buf)?;
    }
    file.sync_all()
}

/// Median time of a 4 KiB read at a random offset, in microseconds.
fn latency_us(file: &File, file_bytes: u64) -> io::Result<f64> {
    let mut raw = vec![1u8; 2 * ALIGN];
    let buf = aligned(&mut raw, ALIGN);
    let mut state = SEED;
    let mut samples = (0..LATENCY_READS)
        .map(|_| {
            let offset = next(&mut state) % (file_bytes / ALIGN as u64) * ALIGN as u64;
            let start = Instant::now();
            os::read_at(file, buf, offset)?;
            Ok(start.elapsed().as_secs_f64() * 1e6)
        })
        .collect::<io::Result<Vec<f64>>>()?;
    samples.sort_by(f64::total_cmp);
    Ok(samples[samples.len() / 2])
}

/// GB/s of `batches` batches of `point.qd` reads of `point.block` bytes at
/// random block-aligned offsets of the file at `path`, through
/// `point.backend`. Each batch completes before the next starts, as a
/// runtime request does.
fn throughput(path: &Path, file_bytes: u64, point: &CurvePoint, batches: u64) -> io::Result<f64> {
    let (block, qd) = (point.block, point.qd);
    let len = usize::try_from(block).map_err(io::Error::other)?;
    let mut reader = Reader::open(path, point.backend, qd as usize)?;
    // Touched up front, so page faults stay out of the timed reads.
    let mut raw: Vec<Vec<u8>> = (0..qd).map(|_| vec![1u8; len + ALIGN]).collect();
    let mut bufs: Vec<&mut [u8]> = raw.iter_mut().map(|r| aligned(r, len)).collect();
    let mut state = SEED;
    let start = Instant::now();
    for _ in 0..batches {
        let mut jobs: Vec<Job<'_>> = bufs
            .iter_mut()
            .map(|buf| (next(&mut state) % (file_bytes / block) * block, &mut **buf))
            .collect();
        reader.read(&mut jobs).map_err(|(_, e)| e)?;
    }
    Ok(gbps(batches * u64::from(qd) * block, start.elapsed()))
}

/// The `len` bytes of `raw` that start at a sector-aligned address.
fn aligned(raw: &mut [u8], len: usize) -> &mut [u8] {
    let start = raw.as_ptr().align_offset(ALIGN);
    &mut raw[start..start + len]
}

/// xorshift64: offsets and file contents need spread, not quality.
fn next(state: &mut u64) -> u64 {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    *state
}

#[expect(clippy::cast_precision_loss, reason = "a throughput")]
fn gbps(bytes: u64, elapsed: Duration) -> f64 {
    bytes as f64 / elapsed.as_secs_f64().max(1e-9) / 1e9
}

fn system() -> System {
    #[cfg(target_arch = "x86_64")]
    let found = [
        ("avx2", std::arch::is_x86_feature_detected!("avx2")),
        ("avx512f", std::arch::is_x86_feature_detected!("avx512f")),
    ];
    #[cfg(target_arch = "aarch64")]
    let found = [
        ("neon", std::arch::is_aarch64_feature_detected!("neon")),
        ("sve", std::arch::is_aarch64_feature_detected!("sve")),
    ];
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    let found: [(&str, bool); 0] = [];
    System {
        unified_memory: cfg!(all(target_os = "macos", target_arch = "aarch64")),
        cpu_isa: found
            .iter()
            .filter(|f| f.1)
            .map(|f| f.0.to_owned())
            .collect(),
        cores: std::thread::available_parallelism()
            .map_or(1, |n| u32::try_from(n.get()).unwrap_or(u32::MAX)),
    }
}
