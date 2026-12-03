//! Latency of one all-miss request of four experts read in parallel.

use std::path::{Path, PathBuf};

use criterion::{BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};
use hotset_hw::Backend;
use hotset_runtime::{Config, Runtime};
use hotset_sim::Policy;
use hotset_synth::Moe;

const EXPERTS: u32 = 16;

/// A one-layer pack whose experts are `embd * ff * 3` `Q8_0` weights each.
fn pack(embd: u32, ff: u32) -> PathBuf {
    // Under target/, so direct reads hit a disk filesystem, not tmpfs.
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("hotset-bench-{embd}x{ff}"));
    std::fs::create_dir_all(&dir).unwrap();
    let model = dir.join("m.gguf");
    Moe {
        blocks: 1,
        experts: EXPERTS,
        embd,
        ff,
        ..Moe::default()
    }
    .gguf()
    .write(&model)
    .unwrap();
    let out = dir.join("m.hspack");
    hotset_pack::write(&model, &out, hotset_pack::ALIGNMENT).unwrap();
    out
}

fn request(c: &mut Criterion) {
    let mut group = c.benchmark_group("request");
    for (embd, ff) in [(128, 64), (1024, 320)] {
        let path = pack(embd, ff);
        for backend in Backend::usable(&path) {
            // No slots: every request misses and reads into staging.
            let mut rt = Runtime::open(
                &path,
                Policy::Lru,
                &[0],
                Config {
                    backend,
                    depth: 4,
                    ..Config::default()
                },
            )
            .unwrap();
            let bytes: usize = rt
                .request(0, &[0, 1, 2, 3])
                .unwrap()
                .iter()
                .map(|e| e.len())
                .sum();
            group.throughput(Throughput::Bytes(bytes as u64));
            let mut ids = [0u32, 1, 2, 3];
            group.bench_function(
                BenchmarkId::new(backend.to_string(), format!("4x{}KiB", bytes / 4 / 1024)),
                |b| {
                    b.iter(|| {
                        // Rotate through all experts so no read repeats the last one.
                        for id in &mut ids {
                            *id = (*id + 4) % EXPERTS;
                        }
                        rt.request(0, &ids).unwrap().len()
                    });
                },
            );
        }
    }
    group.finish();
}

criterion_group!(benches, request);
criterion_main!(benches);
