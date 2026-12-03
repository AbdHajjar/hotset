//! Direct reads through every backend this OS offers.

use std::io;
use std::path::PathBuf;

use hotset_hw::{ALIGN, Backend, Job, Reader};

const BLOCKS: usize = 12;

/// A file of `BLOCKS` aligned blocks whose bytes encode their offset.
fn file(test: &str) -> PathBuf {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join(format!("hotset-hw-{}-{test}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("blocks.bin");
    let bytes: Vec<u8> = (0..BLOCKS * ALIGN).map(byte).collect();
    std::fs::write(&path, bytes).unwrap();
    path
}

#[expect(clippy::cast_possible_truncation, reason = "a byte pattern")]
fn byte(i: usize) -> u8 {
    (i / ALIGN * 31 + i % 251) as u8
}

/// `len` bytes of `raw` starting at an `ALIGN`-aligned address.
fn aligned(raw: &mut [u8], len: usize) -> &mut [u8] {
    let skip = raw.as_ptr().align_offset(ALIGN);
    &mut raw[skip..skip + len]
}

#[test]
fn every_usable_backend_fills_each_buffer_from_its_offset() {
    let path = file("fill");
    let usable = Backend::usable(&path);
    assert_eq!(usable[0], Backend::Threads);
    #[cfg(windows)]
    assert!(usable.contains(&Backend::Overlapped), "{usable:?}");
    // CI sets it where io_uring must run, so a refusing kernel fails the
    // job instead of silently testing threads only.
    #[cfg(target_os = "linux")]
    if std::env::var_os("HOTSET_REQUIRE_IO_URING").is_some() {
        assert!(
            usable.contains(&Backend::IoUring),
            "HOTSET_REQUIRE_IO_URING is set but the kernel refuses io_uring \
             (container seccomp or kernel.io_uring_disabled): {usable:?}"
        );
    }
    // (block, blocks): more jobs than the depth, uneven lengths, out of order.
    let reads = [(7, 2), (0, 1), (3, 3), (11, 1), (1, 1), (9, 2)];
    for backend in usable {
        for depth in [1, 2, 4] {
            let mut reader = Reader::open(&path, backend, depth).unwrap();
            let mut raws: Vec<Vec<u8>> = reads.iter().map(|_| vec![0; 4 * ALIGN]).collect();
            let mut jobs: Vec<Job> = raws
                .iter_mut()
                .zip(reads)
                .map(|(raw, (block, n))| ((block * ALIGN) as u64, aligned(raw, n * ALIGN)))
                .collect();
            reader.read(&mut jobs).unwrap();
            for ((offset, buf), _) in jobs.iter().zip(reads) {
                let start = usize::try_from(*offset).unwrap();
                assert!(
                    buf.iter().enumerate().all(|(i, &b)| b == byte(start + i)),
                    "{backend} at depth {depth}: wrong bytes at offset {offset}"
                );
            }
        }
    }
}

#[test]
fn a_read_past_the_end_reports_its_job_and_the_reader_stays_usable() {
    let path = file("eof");
    for backend in Backend::usable(&path) {
        let mut reader = Reader::open(&path, backend, 2).unwrap();
        let mut raws: Vec<Vec<u8>> = (0..4).map(|_| vec![0; 2 * ALIGN]).collect();
        let offsets = [0, ALIGN, BLOCKS * ALIGN, 2 * ALIGN];
        let mut jobs: Vec<Job> = raws
            .iter_mut()
            .zip(offsets)
            .map(|(raw, offset)| (offset as u64, aligned(raw, ALIGN)))
            .collect();
        let (job, err) = reader.read(&mut jobs).unwrap_err();
        assert_eq!(job, 2, "{backend}: {err}");
        assert_eq!(err.kind(), io::ErrorKind::UnexpectedEof, "{backend}: {err}");

        jobs.remove(2);
        reader.read(&mut jobs).unwrap();
        assert_eq!(jobs[2].1[0], byte(2 * ALIGN), "{backend}");
    }
}

#[test]
fn backends_parse_from_their_display_names() {
    for b in [Backend::Threads, Backend::IoUring, Backend::Overlapped] {
        assert_eq!(b.to_string().parse::<Backend>(), Ok(b));
    }
    let err = "pigeon".parse::<Backend>().unwrap_err();
    assert!(err.contains("threads, io_uring or overlapped"), "{err}");
}

#[cfg(not(target_os = "linux"))]
#[test]
fn a_backend_of_another_os_is_refused_as_unsupported() {
    let err = Reader::open(&file("other-os"), Backend::IoUring, 1)
        .err()
        .unwrap();
    assert_eq!(err.kind(), io::ErrorKind::Unsupported);
    assert!(err.to_string().contains("io_uring"), "{err}");
}
