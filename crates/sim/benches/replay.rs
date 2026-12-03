//! Replay throughput on a synthetic skewed trace.

use criterion::{Criterion, Throughput, criterion_group, criterion_main};
use hotset_sim::{Policy, Pool, Replay, Semantics};
use hotset_trace::{LayerMeta, Meta, Phase, Provenance, Tokens, Trace};

const LAYERS: u32 = 24;
const EXPERTS: u32 = 128;
const TOP_K: u32 = 8;
const TOKENS: u32 = 4096;

/// Batch-1 decode with a skewed expert popularity, from a fixed seed.
fn trace() -> Trace {
    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    let mut uniform = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        u16::try_from(state % u64::from(EXPERTS)).unwrap()
    };
    // The smaller of two uniform draws favors low expert ids.
    let mut draw = || uniform().min(uniform());
    let mut tokens = Tokens::new(LAYERS as usize);
    for t in 0..TOKENS {
        let ids: Vec<Vec<u16>> = (0..LAYERS)
            .map(|_| {
                let mut ids = Vec::new();
                while ids.len() < TOP_K as usize {
                    let e = draw();
                    if !ids.contains(&e) {
                        ids.push(e);
                    }
                }
                ids
            })
            .collect();
        tokens.push(0, t, Phase::Decode, t, ids.iter().map(Vec::as_slice));
    }
    Trace {
        meta: Meta {
            fingerprint: None,
            arch: None,
            layers: (0..LAYERS)
                .map(|block| LayerMeta {
                    block,
                    experts: EXPERTS,
                    top_k: TOP_K,
                })
                .collect(),
            provenance: Provenance::TeacherForced,
            source: "bench".into(),
            engine: None,
            sampler: None,
            prompt_set_hash: None,
            created_unix: None,
            sequences: vec![Default::default()],
        },
        tokens,
    }
}

fn replay(c: &mut Criterion) {
    let trace = trace();
    let pools = || {
        vec![Pool {
            layers: (0..LAYERS as usize).collect(),
            slots: (LAYERS * EXPERTS / 4) as usize,
        }]
    };
    let mut group = c.benchmark_group("replay");
    group.throughput(Throughput::Elements(u64::from(LAYERS * TOP_K * TOKENS)));
    group.bench_function("build", |b| {
        b.iter(|| Replay::new(&trace, pools()).unwrap());
    });
    let replay = Replay::new(&trace, pools()).unwrap();
    let pins = replay.top_requested();
    let policies = [
        ("lru", Policy::Lru),
        ("lfu", Policy::Lfu),
        (
            "decayed_lfu",
            Policy::DecayedLfu {
                half_life: 16.0,
                admit: 0.0,
            },
        ),
        ("min", Policy::Min),
        ("static", Policy::Static(&pins)),
    ];
    for (name, policy) in policies {
        for semantics in [Semantics::Fetch, Semantics::Bypass] {
            let id = format!("{name}/{semantics:?}").to_lowercase();
            group.bench_function(id, |b| b.iter(|| replay.run(policy, semantics).unwrap()));
        }
    }
    group.finish();
}

criterion_group!(benches, replay);
criterion_main!(benches);
