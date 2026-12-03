//! A thread that reads experts into slot memory while the engine computes.

use std::io;
use std::path::Path;
use std::sync::mpsc::{Receiver, Sender, channel};
use std::thread::JoinHandle;

use hotset_hw::{Backend, Job, Reader};

/// One expert to read: its pack offset, and the unit memory to fill.
pub struct Target {
    pub offset: u64,
    pub unit: *mut u8,
    pub len: usize,
}

struct Batch(Vec<Target>);

// SAFETY: a batch only carries addresses; `Worker::submit`'s contract makes
// the worker their only user until the reply.
unsafe impl Send for Batch {}

/// The index of a failed read and its error.
type Reply = Result<(), (usize, io::Error)>;

/// Reads one batch at a time on its own thread with its own [`Reader`].
pub struct Worker {
    batches: Option<Sender<Batch>>,
    replies: Receiver<Reply>,
    thread: Option<JoinHandle<()>>,
}

impl Worker {
    /// Starts the thread and opens `path` there; Windows handles of an
    /// overlapped reader stay on the thread that opened them.
    pub fn spawn(path: &Path, backend: Backend, depth: usize) -> io::Result<Self> {
        let (batches, inbox) = channel::<Batch>();
        let (outbox, replies) = channel::<Reply>();
        let (ready, opened) = channel();
        let path = path.to_owned();
        let thread = std::thread::Builder::new()
            .name("hotset-ahead".into())
            .spawn(move || {
                let mut reader = match Reader::open(&path, backend, depth) {
                    Ok(reader) => reader,
                    Err(e) => {
                        let _ = ready.send(Err(e));
                        return;
                    }
                };
                let _ = ready.send(Ok(()));
                for Batch(targets) in inbox {
                    let mut jobs: Vec<Job<'_>> = Vec::with_capacity(targets.len());
                    for t in &targets {
                        // SAFETY: `submit`'s caller keeps each unit committed,
                        // mapped and untouched until it receives the reply.
                        let unit = unsafe { std::slice::from_raw_parts_mut(t.unit, t.len) };
                        jobs.push((t.offset, unit));
                    }
                    if outbox.send(reader.read(&mut jobs)).is_err() {
                        return;
                    }
                }
            })?;
        let gone = || io::Error::other("the read-ahead thread exited");
        opened.recv().map_err(|_| gone())??;
        Ok(Self {
            batches: Some(batches),
            replies,
            thread: Some(thread),
        })
    }

    /// Starts reading `targets`, the previous batch settled; `false` when
    /// the thread is gone.
    ///
    /// # Safety
    ///
    /// Each target's `len` bytes at `unit` must stay writable and unread
    /// by anyone else until [`Worker::settle`] returns or the worker drops.
    pub unsafe fn submit(&mut self, targets: Vec<Target>) -> bool {
        self.batches
            .as_ref()
            .is_some_and(|b| b.send(Batch(targets)).is_ok())
    }

    /// Waits for the batch a successful `submit` sent; `false` when it failed.
    pub fn settle(&mut self) -> bool {
        matches!(self.replies.recv(), Ok(Ok(())))
    }
}

impl Drop for Worker {
    fn drop(&mut self) {
        // Closing the channel ends the loop after the batch in flight.
        drop(self.batches.take());
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}
