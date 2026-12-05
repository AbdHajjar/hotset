//! Round trips through `.hst` and JSONL, validation, the split and the merge.

use std::fs;

use hotset_trace::{
    Error, LayerMeta, Meta, Phase, Provenance, Sequence, Tokens, Trace, hst, jsonl, merge, split,
};
use proptest::prelude::*;

fn meta(layers: &[(u32, u32)], sequences: usize) -> Meta {
    Meta {
        fingerprint: None,
        arch: Some("qwen3moe".into()),
        layers: (0u32..)
            .zip(layers)
            .map(|(block, &(experts, top_k))| LayerMeta {
                block,
                experts,
                top_k,
            })
            .collect(),
        provenance: Provenance::SelfGreedy,
        source: "test".into(),
        engine: None,
        sampler: None,
        prompt_set_hash: None,
        created_unix: Some(1_700_000_000),
        sequences: (0..sequences)
            .map(|i| Sequence {
                domain: Some(["code", "chat"][i % 2].into()),
            })
            .collect(),
    }
}

/// Tokens of `sequences` sequences in round-robin order, expert ids from `pick`.
fn trace(layers: &[(u32, u32)], sequences: u32, n: u32, pick: impl Fn(u32, u32) -> u32) -> Trace {
    let meta = meta(layers, sequences as usize);
    let mut tokens = Tokens::new(layers.len());
    for i in 0..n {
        let ids: Vec<Vec<u16>> = layers
            .iter()
            .map(|&(experts, k)| {
                (0..k)
                    .map(|j| u16::try_from((pick(i, j) + j) % experts).unwrap())
                    .collect()
            })
            .collect();
        let phase = if i < 2 * sequences {
            Phase::Prefill
        } else {
            Phase::Decode
        };
        tokens.push(
            i % sequences,
            i / sequences,
            phase,
            i,
            ids.iter().map(Vec::as_slice),
        );
    }
    Trace { meta, tokens }
}

fn to_hst(t: &Trace) -> Vec<u8> {
    let mut bytes = Vec::new();
    hst::write_to(&mut bytes, t).unwrap();
    bytes
}

fn arb_trace() -> impl Strategy<Value = Trace> {
    let layer = (1u32..40).prop_flat_map(|experts| (Just(experts), 1..=experts.min(6)));
    (prop::collection::vec(layer, 1..4), 1usize..5, 0usize..200).prop_flat_map(
        |(layers, sequences, n)| {
            let token = (
                0..u32::try_from(sequences).unwrap(),
                any::<bool>(),
                0u32..3,
                layers
                    .iter()
                    .map(|&(e, k)| {
                        prop::sample::subsequence(
                            (0..e)
                                .map(|x| u16::try_from(x).unwrap())
                                .collect::<Vec<_>>(),
                            k as usize,
                        )
                        .prop_shuffle()
                    })
                    .collect::<Vec<_>>(),
            );
            prop::collection::vec(token, n).prop_map(move |rows| {
                let mut tokens = Tokens::new(layers.len());
                let mut next_pos = vec![0u32; sequences];
                for (i, (seq, decode, gap, ids)) in (0u32..).zip(rows) {
                    let pos = &mut next_pos[seq as usize];
                    let phase = if decode {
                        Phase::Decode
                    } else {
                        Phase::Prefill
                    };
                    tokens.push(seq, *pos, phase, i, ids.iter().map(Vec::as_slice));
                    *pos += 1 + gap;
                }
                Trace {
                    meta: meta(&layers, sequences),
                    tokens,
                }
            })
        },
    )
}

proptest! {
    #[test]
    fn hst_and_jsonl_round_trip_any_valid_trace(t in arb_trace()) {
        prop_assert_eq!(&hst::read_bytes(&to_hst(&t)).unwrap(), &t);
        let mut text = Vec::new();
        jsonl::write(&mut text, &t).unwrap();
        prop_assert_eq!(&jsonl::read(text.as_slice()).unwrap(), &t);
    }

    #[test]
    fn split_keeps_every_token_and_holds_out_whole_sequences(t in arb_trace(), every in 2u32..5) {
        let mut per_domain = std::collections::BTreeMap::new();
        for s in &t.meta.sequences {
            *per_domain.entry(&s.domain).or_insert(0u32) += 1;
        }
        let held: u32 = per_domain.values().map(|n| n / every).sum();
        let all = u32::try_from(t.meta.sequences.len()).unwrap();
        if held == 0 || held == all {
            prop_assert!(matches!(split(&t, every), Err(Error::Invalid(_))));
            return Ok(());
        }
        let (train, holdout) = split(&t, every).unwrap();
        prop_assert_eq!(u32::try_from(holdout.meta.sequences.len()).unwrap(), held);
        train.validate().unwrap();
        holdout.validate().unwrap();
        prop_assert_eq!(train.tokens.len() + holdout.tokens.len(), t.tokens.len());
        prop_assert_eq!(
            train.meta.sequences.len() + holdout.meta.sequences.len(),
            t.meta.sequences.len()
        );
    }

    #[test]
    fn merge_keeps_every_token_and_each_input_in_its_own_sequences(t in arb_trace()) {
        let merged = merge(&[t.clone(), t.clone()]).unwrap();
        merged.validate().unwrap();
        let (n, seqs) = (t.tokens.len(), t.meta.sequences.len());
        prop_assert_eq!(merged.tokens.len(), 2 * n);
        prop_assert_eq!(merged.meta.sequences.len(), 2 * seqs);
        let seqs = u32::try_from(seqs).unwrap();
        for i in 0..n {
            prop_assert_eq!(merged.tokens.seq[n + i], t.tokens.seq[i] + seqs);
            for l in 0..t.meta.layers.len() {
                prop_assert_eq!(merged.experts(l, n + i), t.experts(l, i));
            }
        }
        let last = t.tokens.ubatch.iter().max().copied().unwrap_or(0);
        prop_assert!(merged.tokens.ubatch[n..].iter().all(|&u| u > last));
    }
}

#[test]
fn merge_refuses_traces_of_another_model() {
    let t = trace(&[(8, 2)], 1, 4, |i, k| (i + k) % 8);
    let mut other = t.clone();
    other.meta.fingerprint = Some("other".into());
    let err = merge(&[t, other]).unwrap_err();
    assert!(
        matches!(&err, Error::Invalid(m) if m.contains("trace 2") && m.contains("model fingerprint")),
        "{err}"
    );
}

#[test]
fn traces_longer_than_one_chunk_round_trip() {
    let t = trace(&[(8, 2)], 1, 70_000, |i, _| i % 7);
    assert_eq!(hst::read_bytes(&to_hst(&t)).unwrap(), t);
}

#[test]
fn every_truncation_and_byte_flip_is_rejected_without_panic() {
    let t = trace(&[(8, 2), (4, 1)], 2, 40, |i, _| i % 5);
    let bytes = to_hst(&t);
    for len in 0..bytes.len() {
        assert!(
            hst::read_bytes(&bytes[..len]).is_err(),
            "prefix of {len} bytes"
        );
    }
    for at in 0..bytes.len() {
        let mut bad = bytes.clone();
        bad[at] ^= 0x55;
        if let Ok(read) = hst::read_bytes(&bad) {
            read.validate().unwrap();
        }
    }
}

#[test]
fn invalid_routing_is_rejected_with_its_location() {
    let ok = trace(&[(8, 2)], 1, 3, |i, _| i);
    let reason = |t: &Trace| match t.validate() {
        Err(Error::Invalid(r)) => r,
        other => panic!("expected an invalid trace, got {other:?}"),
    };

    let mut twice = ok.clone();
    twice.tokens.experts[0][3] = twice.tokens.experts[0][2];
    assert!(reason(&twice).contains("sequence 0 position 1: expert 1 selected twice"));

    let mut range = ok.clone();
    range.tokens.experts[0][0] = 8;
    assert!(reason(&range).contains("expert 8 out of 8 experts"));

    let mut back = ok.clone();
    back.tokens.pos[2] = 1;
    assert!(reason(&back).contains("position 1 does not follow position 1"));

    let mut seq = ok.clone();
    seq.tokens.seq[0] = 1;
    assert!(reason(&seq).contains("names sequence 1"));

    let mut order = ok;
    order.meta.layers.push(LayerMeta {
        block: 0,
        experts: 8,
        top_k: 2,
    });
    assert!(reason(&order).contains("increasing block order"));
}

#[test]
fn writing_an_invalid_trace_fails_before_any_byte_is_written() {
    let mut t = trace(&[(8, 2)], 1, 3, |i, _| i);
    t.tokens.experts[0][0] = 9;
    let mut bytes = Vec::new();
    assert!(hst::write_to(&mut bytes, &t).is_err());
    assert!(bytes.is_empty());
}

#[test]
fn a_write_failing_after_its_checks_keeps_the_old_trace() {
    let dir = std::env::temp_dir().join(format!("hotset-trace-{}-keep", std::process::id()));
    fs::create_dir_all(&dir).unwrap();
    let path = dir.join("t.hst");
    let old = trace(&[(8, 2)], 1, 3, |i, _| i);
    hst::write(&path, &old).unwrap();
    // Valid, but one token holds more routing data than a chunk allows.
    let huge = trace(&[(1 << 16, 1 << 16); 513], 0, 0, |_, _| 0);

    let err = hst::write(&path, &huge).unwrap_err();

    assert!(err.to_string().contains("bytes of routing data"), "{err}");
    assert_eq!(hst::read(&path).unwrap(), old);
    assert!(!dir.join("t.hst.tmp").exists());
}

#[test]
fn a_write_fails_without_touching_a_file_named_like_its_temp() {
    let dir = std::env::temp_dir().join(format!("hotset-trace-{}-tmp", std::process::id()));
    fs::create_dir_all(&dir).unwrap();
    let path = dir.join("t.hst");
    let tmp = dir.join("t.hst.tmp");
    fs::write(&tmp, b"someone else's file").unwrap();

    let err = hst::write(&path, &trace(&[(8, 2)], 1, 3, |i, _| i)).unwrap_err();

    assert!(
        matches!(&err, Error::Io { path, .. } if *path == tmp),
        "{err}"
    );
    assert_eq!(fs::read(&tmp).unwrap(), b"someone else's file");
    assert!(!path.exists());
}

#[test]
fn a_write_replaces_the_temp_an_interrupted_write_left() {
    let dir = std::env::temp_dir().join(format!("hotset-trace-{}-stale", std::process::id()));
    fs::create_dir_all(&dir).unwrap();
    let path = dir.join("t.hst");
    let t = trace(&[(8, 2)], 1, 3, |i, _| i);
    let mut partial = Vec::new();
    hst::write_to(&mut partial, &t).unwrap();
    partial.truncate(20);
    fs::write(dir.join("t.hst.tmp"), &partial).unwrap();

    hst::write(&path, &t).unwrap();

    assert_eq!(hst::read(&path).unwrap(), t);
    assert!(!dir.join("t.hst.tmp").exists());
}

#[test]
fn jsonl_rejects_unknown_fields_and_wrong_widths() {
    let t = trace(&[(8, 2)], 1, 2, |i, _| i);
    let mut text = Vec::new();
    jsonl::write(&mut text, &t).unwrap();
    let text = String::from_utf8(text).unwrap();

    let typo = text.replacen("\"ubatch\"", "\"ubatches\"", 1);
    let err = jsonl::read(typo.as_bytes()).unwrap_err().to_string();
    assert!(err.contains("line 2") && err.contains("ubatches"), "{err}");

    let narrow = text.replacen("[[0,1]]", "[[0]]", 1);
    let err = jsonl::read(narrow.as_bytes()).unwrap_err().to_string();
    assert!(err.contains("line 2: experts must hold"), "{err}");
}

#[test]
fn split_sends_every_nth_sequence_of_each_domain_to_holdout() {
    // Domains alternate code, chat, code, chat, ...
    let t = trace(&[(8, 1)], 6, 12, |i, _| i);
    let (train, holdout) = split(&t, 2).unwrap();
    assert_eq!(train.meta.sequences.len(), 4);
    assert_eq!(holdout.meta.sequences.len(), 2);
    let domains: Vec<_> = holdout
        .meta
        .sequences
        .iter()
        .map(|s| s.domain.as_deref().unwrap())
        .collect();
    assert_eq!(domains, ["code", "chat"]);
    // Sequence 2 (the second code sequence) becomes holdout sequence 0.
    assert_eq!(holdout.tokens.seq, [0, 1, 0, 1]);
    assert_eq!(holdout.tokens.ubatch, [2, 3, 8, 9]);
    let empty = |every| match split(&t, every) {
        Err(Error::Invalid(m)) => m,
        other => panic!("{other:?}"),
    };
    assert!(empty(1).ends_with("leaves the train part empty"));
    assert!(empty(4).ends_with("leaves the holdout part empty"));
}

#[test]
fn merge_rejects_traces_of_different_layers_or_nothing() {
    let a = trace(&[(8, 2)], 2, 6, |i, _| i);
    let b = trace(&[(8, 2), (8, 2)], 2, 6, |i, _| i);
    let Err(Error::Invalid(reason)) = merge(&[a, b]) else {
        panic!("merged traces of different layers");
    };
    assert!(
        reason.contains("trace 2") && reason.contains("layers"),
        "{reason}"
    );
    assert!(matches!(merge(&[]), Err(Error::Invalid(_))));
}
