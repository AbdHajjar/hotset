//! Probes on the test machine's temp directory with small sizes.

use std::path::PathBuf;

use hotset_hw::{Backend, Error, ProbeOptions, Source, probe};

fn scratch(test: &str) -> PathBuf {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join(format!("hotset-hw-{}-{test}", std::process::id()));
    // A run with a reused process id may have left files here.
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn small() -> ProbeOptions {
    ProbeOptions {
        file_bytes: 16 << 20,
        blocks: vec![256 << 10, 1 << 20, 8 << 20],
        depths: vec![1, 4],
        point_bytes: 4 << 20,
        ram_bytes: 8 << 20,
    }
}

#[test]
fn probe_measures_ram_and_the_ssd_and_removes_its_file() {
    let dir = scratch("probe");
    let profile = probe(&dir, &small()).unwrap();
    let [ram, ssd] = profile.tiers.as_slice() else {
        panic!("two tiers expected: {:?}", profile.tiers)
    };
    assert_eq!((ram.name.as_str(), ssd.name.as_str()), ("ram", "ssd"));
    assert!(ram.capacity_bytes > 0 && ram.read_gbps.unwrap() > 0.0);
    assert!(ssd.capacity_bytes > 0 && ssd.latency_us.unwrap() >= 2.0);
    // The probe file is gone; every available backend but one the kernel
    // refuses was measured.
    let backends = ssd.backends();
    assert_eq!(backends[0], Backend::Threads);
    assert!(backends.iter().all(|b| Backend::AVAILABLE.contains(b)));
    #[cfg(windows)]
    assert!(backends.contains(&Backend::Overlapped), "{backends:?}");
    for backend in ssd.backends() {
        let curve = ssd.with_backend(backend).curve;
        let points: Vec<(u64, u32)> = curve.iter().map(|p| (p.block, p.qd)).collect();
        // 8 MiB blocks exceed the 4 MiB read per point.
        assert_eq!(
            points,
            [(256 << 10, 1), (256 << 10, 4), (1 << 20, 1), (1 << 20, 4)],
            "{backend}"
        );
    }
    assert!(ssd.curve.iter().all(|p| p.gbps > 0.0));
    assert!(ram.source == Source::Measured && ssd.source == Source::Measured);
    assert!(profile.system.cores > 0);
    assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 0);

    let path = dir.join("hw.toml");
    profile.save(&path).unwrap();
    assert_eq!(hotset_hw::Profile::load(&path).unwrap(), profile);
}

#[test]
fn probe_refuses_blocks_that_are_not_sector_multiples() {
    let options = ProbeOptions {
        blocks: vec![1000],
        ..small()
    };
    let err = probe(&scratch("blocks"), &options).unwrap_err();
    assert!(err.to_string().contains("multiples of 4096"), "{err}");
}

#[cfg(target_os = "linux")]
#[test]
fn probe_refuses_a_directory_in_ram() {
    let err = probe(std::path::Path::new("/dev/shm"), &small()).unwrap_err();
    assert!(matches!(err, Error::RamBacked { .. }), "{err}");
}

#[test]
fn probe_reports_a_missing_directory() {
    let err = probe(&scratch("missing").join("absent"), &small()).unwrap_err();
    assert!(matches!(err, Error::Io { .. }), "{err}");
}
