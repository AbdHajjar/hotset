//! Direct reads through one `io_uring` submission queue.

use std::fs::File;
use std::io;
use std::os::fd::AsRawFd;
use std::path::Path;

use io_uring::{IoUring, opcode, types};

use crate::os;
use crate::read::Job;

/// A ring and a direct handle; reads keep up to `depth` requests queued.
pub struct Ring {
    ring: IoUring,
    file: File,
    depth: usize,
    /// Set when submission failed with requests left in the queue, which
    /// still point at the caller's buffers of that batch.
    broken: bool,
}

impl Ring {
    pub fn open(path: &Path, depth: usize) -> io::Result<Self> {
        let entries = u32::try_from(depth).map_err(io::Error::other)?;
        Ok(Self {
            ring: IoUring::new(entries)?,
            file: os::open_direct(path)?,
            depth,
            broken: false,
        })
    }

    pub fn read(&mut self, jobs: &mut [Job<'_>]) -> Result<(), (usize, io::Error)> {
        if self.broken {
            return Err((0, io::Error::other("an earlier io_uring submission failed")));
        }
        let fd = types::Fd(self.file.as_raw_fd());
        let (mut queued, mut submitted, mut done) = (0, 0, 0);
        let mut failed = None;
        loop {
            while failed.is_none() && queued < jobs.len() && queued - done < self.depth {
                let (offset, buf) = &mut jobs[queued];
                let len = u32::try_from(buf.len()).map_err(|e| (queued, io::Error::other(e)));
                let len = match len {
                    Ok(len) => len,
                    Err(e) => {
                        failed = Some(e);
                        break;
                    }
                };
                let entry = opcode::Read::new(fd, buf.as_mut_ptr(), len)
                    .offset(*offset)
                    .build()
                    .user_data(queued as u64);
                // SAFETY: the buffer is borrowed for this whole call, and the
                // call returns only after every submitted read completed or,
                // if submission failed, with the queue marked broken so it is
                // never submitted.
                unsafe { self.ring.submission().push(&entry) }
                    .expect("at most `depth` reads are queued and the ring holds that many");
                queued += 1;
            }
            if done == queued {
                break;
            }
            match self.ring.submit_and_wait(1) {
                Ok(n) => submitted += n,
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                // The kernel is short of room until completions are reaped,
                // which the loop below does before the next try.
                Err(e)
                    if submitted > done
                        && matches!(
                            e.kind(),
                            io::ErrorKind::WouldBlock | io::ErrorKind::ResourceBusy
                        ) => {}
                Err(e) => {
                    if submitted > done {
                        // Returning would free buffers the kernel still
                        // writes into, and waiting needs the call that failed.
                        eprintln!("io_uring wait failed with reads in flight: {e}");
                        std::process::abort();
                    }
                    self.broken = true;
                    return Err((submitted, e));
                }
            }
            for cqe in self.ring.completion() {
                done += 1;
                let i = usize::try_from(cqe.user_data()).expect("user data is a job index");
                if failed.is_some() {
                    continue;
                }
                // Direct reads of a regular file come back short only at its
                // end.
                failed = match usize::try_from(cqe.result()) {
                    Err(_) => Some((i, io::Error::from_raw_os_error(-cqe.result()))),
                    Ok(n) if n != jobs[i].1.len() => Some((i, io::ErrorKind::UnexpectedEof.into())),
                    Ok(_) => None,
                };
            }
        }
        failed.map_or(Ok(()), Err)
    }
}
