//! Direct reads through overlapped requests on one unbuffered handle.

use std::cell::UnsafeCell;
use std::collections::VecDeque;
use std::fs::File;
use std::io;
use std::os::windows::fs::OpenOptionsExt;
use std::os::windows::io::AsRawHandle;
use std::path::Path;

use windows_sys::Win32::Foundation::{CloseHandle, ERROR_HANDLE_EOF, ERROR_IO_PENDING, HANDLE};
use windows_sys::Win32::Storage::FileSystem::{
    FILE_FLAG_NO_BUFFERING, FILE_FLAG_OVERLAPPED, ReadFile,
};
use windows_sys::Win32::System::IO::{GetOverlappedResult, OVERLAPPED};
use windows_sys::Win32::System::Threading::CreateEventW;

use crate::read::Job;

/// A handle and `depth` request slots, each with its own event.
pub struct Queue {
    file: File,
    /// Never reallocated: a pending request points into it, and the kernel
    /// writes its status there, so slots are only reached through pointers
    /// while a request is pending.
    slots: Box<[UnsafeCell<OVERLAPPED>]>,
    events: Vec<Event>,
}

// SAFETY: the handles are usable from any thread, and no request is pending
// between calls, so nothing refers to `slots` while the queue moves.
unsafe impl Send for Queue {}

// SAFETY: every method taking `&self` is private and called only from
// `read`, which holds `&mut self`; shared references never reach a slot.
unsafe impl Sync for Queue {}

/// A manual-reset event handle, closed on drop.
struct Event(HANDLE);

impl Drop for Event {
    fn drop(&mut self) {
        // SAFETY: the handle came from CreateEventW and is closed once.
        unsafe { CloseHandle(self.0) };
    }
}

impl Queue {
    pub fn open(path: &Path, depth: usize) -> io::Result<Self> {
        let file = std::fs::OpenOptions::new()
            .read(true)
            .custom_flags(FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED)
            .open(path)?;
        let events = (0..depth)
            .map(|_| {
                // SAFETY: null attributes and name are allowed; manual reset,
                // initially unset.
                let event = unsafe { CreateEventW(std::ptr::null(), 1, 0, std::ptr::null()) };
                if event.is_null() {
                    return Err(io::Error::last_os_error());
                }
                Ok(Event(event))
            })
            .collect::<io::Result<Vec<_>>>()?;
        Ok(Self {
            file,
            slots: (0..depth)
                .map(|_| UnsafeCell::new(OVERLAPPED::default()))
                .collect(),
            events,
        })
    }

    pub fn read(&mut self, jobs: &mut [Job<'_>]) -> Result<(), (usize, io::Error)> {
        let depth = self.slots.len();
        // Job `j` uses slot `j % depth`; waiting oldest first frees slots in
        // the order they are reused.
        let mut pending = VecDeque::with_capacity(depth);
        let mut failed = None;
        for j in 0..jobs.len() {
            if pending.len() == depth {
                let k = pending.pop_front().expect("the queue is full");
                self.wait(k, jobs[k].1.len(), &mut failed);
            }
            if failed.is_some() {
                break;
            }
            match self.issue(j, &mut jobs[j]) {
                Ok(()) => pending.push_back(j),
                Err(e) => failed = Some((j, e)),
            }
        }
        while let Some(k) = pending.pop_front() {
            self.wait(k, jobs[k].1.len(), &mut failed);
        }
        failed.map_or(Ok(()), Err)
    }

    /// Starts job `j`; on success it is pending until [`Queue::wait`].
    fn issue(&mut self, j: usize, (offset, buf): &mut Job<'_>) -> io::Result<()> {
        let len = u32::try_from(buf.len()).map_err(io::Error::other)?;
        let slot = j % self.slots.len();
        let mut request = OVERLAPPED {
            hEvent: self.events[slot].0,
            ..OVERLAPPED::default()
        };
        #[expect(clippy::cast_possible_truncation, reason = "the offset's two halves")]
        {
            request.Anonymous.Anonymous.Offset = *offset as u32;
            request.Anonymous.Anonymous.OffsetHigh = (*offset >> 32) as u32;
        }
        // The slot's previous request completed, so nothing else refers to it.
        *self.slots[slot].get_mut() = request;
        // SAFETY: the buffer and the slot stay in place until `wait` reports
        // the request complete; `read` waits for every started request
        // before it returns.
        let ok = unsafe {
            ReadFile(
                self.handle(),
                buf.as_mut_ptr(),
                len,
                std::ptr::null_mut(),
                self.slots[slot].get(),
            )
        };
        if ok == 0 {
            let e = last_error();
            if e.raw_os_error() != i32::try_from(ERROR_IO_PENDING).ok() {
                return Err(e);
            }
        }
        Ok(())
    }

    /// Blocks until job `k` completes and records its failure, if first.
    fn wait(&self, k: usize, len: usize, failed: &mut Option<(usize, io::Error)>) {
        let mut n = 0u32;
        // SAFETY: the slot holds the request started for job `k`; waiting
        // returns once the request is no longer pending.
        let ok = unsafe {
            GetOverlappedResult(
                self.handle(),
                self.slots[k % self.slots.len()].get(),
                &raw mut n,
                1,
            )
        };
        if failed.is_some() {
            return;
        }
        if ok == 0 {
            *failed = Some((k, last_error()));
        } else if n as usize != len {
            // Unbuffered reads of a regular file come back short only at its
            // end.
            *failed = Some((k, io::ErrorKind::UnexpectedEof.into()));
        }
    }

    fn handle(&self) -> HANDLE {
        self.file.as_raw_handle()
    }
}

/// The calling thread's last error, with end of file reported as the other
/// backends do.
fn last_error() -> io::Error {
    let e = io::Error::last_os_error();
    if e.raw_os_error() == i32::try_from(ERROR_HANDLE_EOF).ok() {
        return io::ErrorKind::UnexpectedEof.into();
    }
    e
}
