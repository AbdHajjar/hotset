//! Batches of direct reads from one file through a chosen I/O backend.

use std::fmt;
use std::fs::File;
use std::io;
use std::path::Path;
use std::str::FromStr;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::os;

/// How a [`Reader`] keeps several reads in flight.
#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
#[serde(rename_all = "snake_case")]
pub enum Backend {
    /// Positional reads on a persistent thread pool, one handle per thread.
    #[default]
    Threads,
    /// One `io_uring` submission queue (Linux).
    IoUring,
    /// Overlapped reads on one handle (Windows).
    Overlapped,
}

impl Backend {
    /// The backends this build supports on this OS; [`Reader::open`] can
    /// still refuse one the kernel does not offer.
    pub const AVAILABLE: &[Backend] = &[
        Backend::Threads,
        #[cfg(target_os = "linux")]
        Backend::IoUring,
        #[cfg(windows)]
        Backend::Overlapped,
    ];

    /// The available backends that can open `path`: threads always, others
    /// unless the kernel refuses them (`io_uring` disabled by policy, as in
    /// Docker's default seccomp profile).
    pub fn usable(path: &Path) -> Vec<Backend> {
        Backend::AVAILABLE
            .iter()
            .copied()
            .filter(|&b| b == Backend::Threads || Reader::open(path, b, 1).is_ok())
            .collect()
    }
}

impl fmt::Display for Backend {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Backend::Threads => "threads",
            Backend::IoUring => "io_uring",
            Backend::Overlapped => "overlapped",
        })
    }
}

impl FromStr for Backend {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        [Backend::Threads, Backend::IoUring, Backend::Overlapped]
            .into_iter()
            .find(|b| b.to_string() == s)
            .ok_or_else(|| format!("unknown backend `{s}`; use threads, io_uring or overlapped"))
    }
}

/// One read of a batch: the file offset and the buffer to fill.
pub type Job<'a> = (u64, &'a mut [u8]);

/// Reads blocks of one file with direct I/O, up to `depth` at a time.
pub struct Reader {
    inner: Inner,
}

enum Inner {
    Threads {
        pool: rayon::ThreadPool,
        /// One handle per pool thread: Windows serializes reads on a shared
        /// synchronous handle.
        files: Vec<File>,
    },
    #[cfg(target_os = "linux")]
    IoUring(Box<crate::uring::Ring>),
    #[cfg(windows)]
    Overlapped(crate::overlapped::Queue),
}

impl Reader {
    /// Opens `path` for direct reads through `backend` with at most `depth`
    /// reads in flight.
    ///
    /// # Errors
    ///
    /// The file cannot be opened, or the OS does not offer `backend`.
    pub fn open(path: &Path, backend: Backend, depth: usize) -> io::Result<Self> {
        let depth = depth.max(1);
        let inner = match backend {
            Backend::Threads => Inner::Threads {
                pool: rayon::ThreadPoolBuilder::new()
                    .num_threads(depth)
                    .thread_name(|i| format!("hotset-read-{i}"))
                    .build()
                    .map_err(io::Error::other)?,
                files: (0..depth)
                    .map(|_| os::open_direct(path))
                    .collect::<io::Result<_>>()?,
            },
            #[cfg(target_os = "linux")]
            Backend::IoUring => Inner::IoUring(Box::new(crate::uring::Ring::open(path, depth)?)),
            #[cfg(windows)]
            Backend::Overlapped => Inner::Overlapped(crate::overlapped::Queue::open(path, depth)?),
            _ => {
                return Err(io::Error::new(
                    io::ErrorKind::Unsupported,
                    format!("the {backend} backend is not available on this OS"),
                ));
            }
        };
        Ok(Self { inner })
    }

    /// Fills every job's buffer from its offset and returns once no read is
    /// in flight. Buffers, offsets and lengths must be aligned to
    /// [`ALIGN`](crate::ALIGN).
    ///
    /// # Errors
    ///
    /// The index of a failed job and its error; other buffers may be filled
    /// or not.
    pub fn read(&mut self, jobs: &mut [Job<'_>]) -> Result<(), (usize, io::Error)> {
        match &mut self.inner {
            Inner::Threads { pool, files } => pool.install(|| {
                jobs.par_iter_mut()
                    .with_max_len(1)
                    .enumerate()
                    .try_for_each(|(i, (offset, buf))| {
                        let thread = rayon::current_thread_index().expect("runs on the pool");
                        os::read_at(&files[thread], buf, *offset).map_err(|e| (i, e))
                    })
            }),
            #[cfg(target_os = "linux")]
            Inner::IoUring(ring) => ring.read(jobs),
            #[cfg(windows)]
            Inner::Overlapped(queue) => queue.read(jobs),
        }
    }
}
