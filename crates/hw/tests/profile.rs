//! Profile TOML round trip, curve lookup, calibration and validation.

use std::path::PathBuf;

use hotset_hw::{Backend, Calibration, CurvePoint, Link, Profile, Source, System, Tier};

fn scratch(test: &str) -> PathBuf {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join(format!("hotset-hw-{}-{test}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn example() -> Profile {
    Profile {
        tiers: vec![
            Tier {
                name: "vram".into(),
                capacity_bytes: 8 << 30,
                read_gbps: Some(400.0),
                compute_gbps: None,
                curve: vec![],
                latency_us: None,
                source: Source::Datasheet,
            },
            Tier {
                name: "ssd".into(),
                capacity_bytes: 1 << 40,
                read_gbps: Some(6.0),
                compute_gbps: None,
                curve: vec![
                    CurvePoint {
                        block: 256 << 10,
                        qd: 1,
                        gbps: 1.0,
                        backend: Backend::Threads,
                    },
                    CurvePoint {
                        block: 4 << 20,
                        qd: 16,
                        gbps: 6.5,
                        backend: Backend::Threads,
                    },
                ],
                latency_us: Some(80.0),
                source: Source::Measured,
            },
        ],
        links: vec![Link {
            from: "ssd".into(),
            to: "vram".into(),
            gbps: 5.0,
            source: Source::User,
        }],
        system: System {
            unified_memory: false,
            cpu_isa: vec!["avx2".into()],
            cores: 16,
        },
        calibrations: vec![],
    }
}

#[test]
fn profiles_survive_a_toml_round_trip() {
    let path = scratch("round-trip").join("hw.toml");
    let profile = example();
    profile.save(&path).unwrap();
    assert_eq!(Profile::load(&path).unwrap(), profile);
    let text = std::fs::read_to_string(&path).unwrap();
    assert!(text.contains("[[tier]]") && text.contains("source = \"measured\""));
}

#[test]
fn curve_lookup_takes_the_nearest_point_on_a_log_scale() {
    let ssd = &example().tiers[1];
    assert!((ssd.gbps_at(256 << 10, 1) - 1.0).abs() < 1e-12);
    assert!((ssd.gbps_at(8 << 20, 32) - 6.5).abs() < 1e-12);
    assert!((ssd.peak_gbps() - 6.5).abs() < 1e-12);
    let vram = &example().tiers[0];
    assert!((vram.gbps_at(1 << 20, 1) - 400.0).abs() < 1e-12);
}

#[test]
fn curves_of_several_backends_split_and_ties_go_to_the_faster() {
    let mut ssd = example().tiers[1].clone();
    let threads_text = toml::to_string(&example()).unwrap();
    assert!(!threads_text.contains("backend"), "{threads_text}");
    ssd.curve.push(CurvePoint {
        block: 256 << 10,
        qd: 1,
        gbps: 1.5,
        backend: Backend::Overlapped,
    });
    assert_eq!(ssd.backends(), [Backend::Threads, Backend::Overlapped]);
    assert!((ssd.gbps_at(256 << 10, 1) - 1.5).abs() < 1e-12);
    let threads = ssd.with_backend(Backend::Threads);
    assert!((threads.gbps_at(256 << 10, 1) - 1.0).abs() < 1e-12);
    assert_eq!(threads.curve.len(), 2);
    let overlapped = ssd.with_backend(Backend::Overlapped);
    assert!((overlapped.gbps_at(4 << 20, 16) - 1.5).abs() < 1e-12);

    let path = scratch("backends").join("hw.toml");
    let mut profile = example();
    profile.tiers[1] = ssd;
    profile.save(&path).unwrap();
    assert_eq!(Profile::load(&path).unwrap(), profile);
    let text = std::fs::read_to_string(&path).unwrap();
    assert_eq!(
        text.matches("backend = \"overlapped\"").count(),
        1,
        "{text}"
    );
}

#[test]
fn a_backend_without_its_own_curve_borrows_threads_only_when_threads_is_all_there_is() {
    let threads_only = example().tiers[1].clone();
    assert_eq!(
        threads_only.curve_for(Backend::Overlapped).as_ref(),
        Some(&threads_only)
    );

    let mut both = threads_only.clone();
    both.curve.push(CurvePoint {
        block: 256 << 10,
        qd: 1,
        gbps: 1.5,
        backend: Backend::Overlapped,
    });
    let overlapped = both.curve_for(Backend::Overlapped).unwrap();
    assert_eq!(overlapped.backends(), [Backend::Overlapped]);
    assert_eq!(both.curve_for(Backend::IoUring), None);

    let mut unmeasured = threads_only;
    unmeasured.curve.clear();
    assert!(
        unmeasured
            .curve_for(Backend::IoUring)
            .unwrap()
            .curve
            .is_empty()
    );
}

#[test]
fn fingerprint_ignores_calibration_runs_but_not_hardware() {
    let mut profile = example();
    let before = profile.fingerprint();
    assert_eq!(before.len(), 16);
    profile.calibrations.push(Calibration {
        predicted_tps: 10.0,
        measured_tps: 8.0,
        note: "run".into(),
    });
    assert_eq!(profile.fingerprint(), before);
    profile.tiers[0].capacity_bytes += 1;
    assert_ne!(profile.fingerprint(), before);
}

#[test]
fn efficiency_is_the_geometric_mean_with_its_range() {
    let mut profile = example();
    assert!(profile.efficiency().is_none());
    for (predicted_tps, measured_tps) in [(10.0, 5.0), (10.0, 20.0)] {
        profile.calibrations.push(Calibration {
            predicted_tps,
            measured_tps,
            note: String::new(),
        });
    }
    let e = profile.efficiency().unwrap();
    assert!((e.center - 1.0).abs() < 1e-12);
    assert!((e.low - 0.5).abs() < 1e-12 && (e.high - 2.0).abs() < 1e-12);
    assert_eq!(e.runs, 2);
}

#[test]
fn invalid_profiles_are_refused_with_the_reason() {
    type Spoil = fn(&mut Profile);
    let dir = scratch("invalid");
    let cases: [(&str, Spoil); 6] = [
        ("listed twice", |p| p.tiers[1].name = "vram".into()),
        ("no tier `ram`", |p| p.links[0].from = "ram".into()),
        ("positive number", |p| p.tiers[0].read_gbps = Some(f64::NAN)),
        ("compute_gbps of tier `vram`", |p| {
            p.tiers[0].compute_gbps = Some(0.0);
        }),
        ("needs read_gbps or a curve", |p| {
            p.tiers[0].read_gbps = None;
        }),
        ("zero block", |p| p.tiers[1].curve[0].qd = 0),
    ];
    for (i, (reason, spoil)) in cases.into_iter().enumerate() {
        let mut profile = example();
        spoil(&mut profile);
        let path = dir.join(format!("{i}.toml"));
        profile.save(&path).unwrap();
        let err = Profile::load(&path).unwrap_err().to_string();
        assert!(err.contains(reason), "{reason}: {err}");
    }
}

#[test]
fn unknown_keys_are_refused() {
    let path = scratch("unknown").join("hw.toml");
    std::fs::write(
        &path,
        "[system]\nunified_memory = false\ncpu_isa = []\ncores = 1\nspeed = 3\n",
    )
    .unwrap();
    let err = Profile::load(&path).unwrap_err().to_string();
    assert!(err.contains("speed"), "{err}");
}

#[test]
fn recording_a_run_appends_it_and_keeps_the_file_as_written() {
    let path = scratch("record").join("hw.toml");
    example().save(&path).unwrap();
    let written = format!(
        "# measured by hand\n{}",
        std::fs::read_to_string(&path).unwrap()
    );
    std::fs::write(&path, &written).unwrap();
    let run = |measured_tps| Calibration {
        predicted_tps: 10.0,
        measured_tps,
        note: "engine b1234".into(),
    };
    for measured in [8.0, 12.0] {
        Profile::record(&path, &run(measured)).unwrap();
    }
    let text = std::fs::read_to_string(&path).unwrap();
    assert!(text.starts_with(&written), "{text}");
    let profile = Profile::load(&path).unwrap();
    assert_eq!(profile.calibrations, [run(8.0), run(12.0)]);
    assert_eq!(profile.fingerprint(), example().fingerprint());

    assert!(Profile::record(&path, &run(f64::NAN)).is_err());
    assert_eq!(std::fs::read_to_string(&path).unwrap(), text);
}

#[test]
fn recording_next_to_an_inline_calibration_array_says_how_to_fix_it() {
    let path = scratch("inline").join("hw.toml");
    example().save(&path).unwrap();
    let text = format!(
        "calibration = []\n{}",
        std::fs::read_to_string(&path).unwrap()
    );
    std::fs::write(&path, &text).unwrap();
    let run = Calibration {
        predicted_tps: 10.0,
        measured_tps: 8.0,
        note: String::new(),
    };
    let e = Profile::record(&path, &run).unwrap_err().to_string();
    assert!(
        e.contains("write the existing runs as [[calibration]] tables"),
        "{e}"
    );
    assert_eq!(std::fs::read_to_string(&path).unwrap(), text);
}
