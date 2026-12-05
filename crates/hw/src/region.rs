//! Address space reserved up front and backed by memory one unit at a time.

use std::io;
use std::ptr::NonNull;

/// `units` equal, adjacent ranges of reserved address space. A unit holds
/// memory once committed; touching an uncommitted unit faults.
pub struct Region {
    base: NonNull<u8>,
    unit: usize,
    committed: Vec<bool>,
}

// SAFETY: the region owns its mapping, and `&self` methods only read
// committed units.
unsafe impl Send for Region {}
// SAFETY: as above; every change goes through `&mut self`.
unsafe impl Sync for Region {}

impl Region {
    /// Reserves `units` units of at least `unit` bytes each, rounded up to
    /// whole pages, none committed.
    pub fn reserve(units: usize, unit: usize) -> io::Result<Self> {
        let unit = Self::unit_bytes(unit);
        let len = units
            .checked_mul(unit)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "region too large"))?;
        Ok(Self {
            base: sys::reserve(len.max(unit))?,
            unit,
            committed: vec![false; units],
        })
    }

    /// Bytes per unit of a region reserved with `unit`-byte units.
    pub fn unit_bytes(unit: usize) -> usize {
        unit.max(1).next_multiple_of(sys::page_size())
    }

    /// Address of unit 0; unit `i` starts `i * unit` bytes after it.
    pub fn as_ptr(&self) -> *const u8 {
        self.base.as_ptr()
    }

    /// Bytes per unit, a whole number of pages.
    pub fn unit(&self) -> usize {
        self.unit
    }

    /// Units in the region.
    pub fn len(&self) -> usize {
        self.committed.len()
    }

    /// Whether the region has no units.
    pub fn is_empty(&self) -> bool {
        self.committed.is_empty()
    }

    /// Backs unit `i` with zeroed memory; a committed unit keeps its bytes.
    pub fn commit(&mut self, i: usize) -> io::Result<()> {
        if !self.committed[i] {
            sys::commit(self.at(i), self.unit)?;
            self.committed[i] = true;
        }
        Ok(())
    }

    /// Returns unit `i`'s memory to the system; its address space stays
    /// reserved, and touching it faults until the next commit.
    pub fn decommit(&mut self, i: usize) -> io::Result<()> {
        if self.committed[i] {
            sys::decommit(self.at(i), self.unit)?;
            self.committed[i] = false;
        }
        Ok(())
    }

    /// Committed units.
    pub fn committed(&self) -> usize {
        self.committed.iter().filter(|&&c| c).count()
    }

    /// Unit `i`'s bytes, if committed.
    pub fn get(&self, i: usize) -> Option<&[u8]> {
        // SAFETY: committed units are readable and only `&mut self` writes.
        self.committed[i].then(|| unsafe { std::slice::from_raw_parts(self.at(i), self.unit) })
    }

    /// Unit `i`'s address for writes from another thread, if committed.
    ///
    /// The `unit()` bytes there stay valid while the unit is committed and
    /// the region lives. Writing through it is sound only while no slice of
    /// that unit from [`Region::get`] or [`Region::units_mut`] is alive.
    pub fn unit_ptr(&mut self, i: usize) -> Option<*mut u8> {
        self.committed[i].then(|| self.at(i))
    }

    /// Every unit's bytes, `None` for uncommitted ones.
    pub fn units_mut(&mut self) -> Vec<Option<&mut [u8]>> {
        (0..self.len())
            .map(|i| {
                // SAFETY: units do not overlap, committed ones are writable,
                // and `&mut self` excludes every other access.
                self.committed[i]
                    .then(|| unsafe { std::slice::from_raw_parts_mut(self.at(i), self.unit) })
            })
            .collect()
    }

    fn at(&self, i: usize) -> *mut u8 {
        // SAFETY: `i < len`, so the offset stays inside the reservation.
        unsafe { self.base.as_ptr().add(i * self.unit) }
    }
}

impl Drop for Region {
    fn drop(&mut self) {
        sys::release(self.base, (self.len() * self.unit).max(self.unit));
    }
}

#[cfg(unix)]
mod sys {
    use std::io;
    use std::ptr::{self, NonNull};

    const FLAGS: libc::c_int = libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_NORESERVE;

    pub fn page_size() -> usize {
        // SAFETY: sysconf has no preconditions.
        let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
        usize::try_from(page).expect("the page size is positive")
    }

    pub fn reserve(len: usize) -> io::Result<NonNull<u8>> {
        // SAFETY: a fresh private mapping aliases nothing.
        let p = unsafe { libc::mmap(ptr::null_mut(), len, libc::PROT_NONE, FLAGS, -1, 0) };
        if p == libc::MAP_FAILED {
            return Err(io::Error::last_os_error());
        }
        Ok(NonNull::new(p.cast()).expect("mmap succeeded"))
    }

    pub fn commit(p: *mut u8, len: usize) -> io::Result<()> {
        // SAFETY: the range lies inside a reservation of this region.
        if unsafe { libc::mprotect(p.cast(), len, libc::PROT_READ | libc::PROT_WRITE) } != 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(())
    }

    pub fn decommit(p: *mut u8, len: usize) -> io::Result<()> {
        // SAFETY: the range lies inside a reservation of this region and
        // nothing borrows it; a fixed mapping over it drops its pages.
        let q = unsafe {
            libc::mmap(
                p.cast(),
                len,
                libc::PROT_NONE,
                FLAGS | libc::MAP_FIXED,
                -1,
                0,
            )
        };
        if q == libc::MAP_FAILED {
            return Err(io::Error::last_os_error());
        }
        Ok(())
    }

    pub fn release(base: NonNull<u8>, len: usize) {
        // SAFETY: `base` and `len` are the whole reservation, unmapped once.
        unsafe { libc::munmap(base.as_ptr().cast(), len) };
    }
}

#[cfg(windows)]
mod sys {
    use std::io;
    use std::ptr::{self, NonNull};

    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_DECOMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS, PAGE_READWRITE,
        VirtualAlloc, VirtualFree,
    };
    use windows_sys::Win32::System::SystemInformation::{GetSystemInfo, SYSTEM_INFO};

    pub fn page_size() -> usize {
        // SAFETY: GetSystemInfo fills the struct it is given.
        let info = unsafe {
            let mut info: SYSTEM_INFO = std::mem::zeroed();
            GetSystemInfo(&raw mut info);
            info
        };
        info.dwPageSize as usize
    }

    pub fn reserve(len: usize) -> io::Result<NonNull<u8>> {
        // SAFETY: a fresh reservation aliases nothing.
        let p = unsafe { VirtualAlloc(ptr::null(), len, MEM_RESERVE, PAGE_NOACCESS) };
        NonNull::new(p.cast()).ok_or_else(io::Error::last_os_error)
    }

    pub fn commit(p: *mut u8, len: usize) -> io::Result<()> {
        // SAFETY: the range lies inside a reservation of this region.
        if unsafe { VirtualAlloc(p.cast(), len, MEM_COMMIT, PAGE_READWRITE) }.is_null() {
            return Err(io::Error::last_os_error());
        }
        Ok(())
    }

    pub fn decommit(p: *mut u8, len: usize) -> io::Result<()> {
        // SAFETY: the range lies inside a reservation of this region and
        // nothing borrows it.
        if unsafe { VirtualFree(p.cast(), len, MEM_DECOMMIT) } == 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(())
    }

    pub fn release(base: NonNull<u8>, _len: usize) {
        // SAFETY: `base` is the reservation's start, released once.
        unsafe { VirtualFree(base.as_ptr().cast(), 0, MEM_RELEASE) };
    }
}
