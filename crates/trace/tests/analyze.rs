//! The locality report against hand-computed values and a golden file.

use hotset_trace::analyze::analyze;
use hotset_trace::{LayerMeta, Meta, Phase, Provenance, Sequence, Tokens, Trace};

/// One sequence; the first token is the prompt.
fn one_layer(experts: &[u16]) -> Trace {
    let rows: Vec<_> = (0u32..)
        .zip(experts)
        .map(|(pos, &e)| {
            let phase = if pos == 0 {
                Phase::Prefill
            } else {
                Phase::Decode
            };
            (0, phase, e)
        })
        .collect();
    tokens(&rows)
}

/// Tokens as `(sequence, phase, expert)` in trace order, one top-1 layer.
fn tokens(rows: &[(u32, Phase, u16)]) -> Trace {
    let mut tokens = Tokens::new(1);
    let mut next_pos = Vec::new();
    for (ubatch, &(seq, phase, e)) in (0u32..).zip(rows) {
        let seq_index = seq as usize;
        if next_pos.len() <= seq_index {
            next_pos.resize(seq_index + 1, 0);
        }
        tokens.push(
            seq,
            next_pos[seq_index],
            phase,
            ubatch,
            [std::slice::from_ref(&e)],
        );
        next_pos[seq_index] += 1;
    }
    let sequences = vec![Sequence::default(); next_pos.len()];
    Trace {
        meta: Meta {
            fingerprint: None,
            arch: None,
            layers: vec![LayerMeta {
                block: 5,
                experts: 4,
                top_k: 1,
            }],
            provenance: Provenance::TeacherForced,
            source: "test".into(),
            engine: None,
            sampler: None,
            prompt_set_hash: None,
            created_unix: None,
            sequences,
        },
        tokens,
    }
}

#[test]
fn statistics_cover_decode_tokens_and_match_hand_computation() {
    // Prompt 0; decode 0 1 0 2. The first decode 0 reuses the prompt's 0 at
    // distance 1, the second decode 0 reuses at distance 2.
    let r = analyze(&one_layer(&[0, 0, 1, 0, 2]));
    let l = &r.layers[0];
    assert_eq!((r.tokens, r.decode_tokens, l.accesses), (5, 4, 4));
    assert_eq!(l.reuse, [0.25, 0.5, 0.5, 0.5]);
    assert_eq!(l.top_tenth_share, 0.5);
    // Frequencies 1/2, 1/4, 1/4 of 4 experts: H = 1.5 ln 2, max ln 4.
    assert!((l.entropy - 0.75).abs() < 1e-12);
}

#[test]
fn ratios_are_undefined_without_decode_tokens() {
    let r = analyze(&one_layer(&[3]));
    assert_eq!(r.layers[0].accesses, 0);
    assert!(r.layers[0].reuse[0].is_nan() && r.layers[0].entropy.is_nan());
}

#[test]
fn text_report_matches_the_golden_file() {
    let text = analyze(&one_layer(&[0, 0, 1, 0, 2])).to_string();
    assert_eq!(text, include_str!("golden/analyze.txt"));
}

#[test]
fn reuse_is_counted_within_each_sequence_only() {
    // Sequence 0: 0 1 0, sequence 1: 1 1, interleaved. Sequence 0's decode 1
    // directly follows sequence 1's prompt 1 but is not a reuse.
    let (p, d) = (Phase::Prefill, Phase::Decode);
    let r = analyze(&tokens(&[
        (0, p, 0),
        (1, p, 1),
        (0, d, 1),
        (1, d, 1),
        (0, d, 0),
    ]));
    let (third, two_thirds) = (1.0 / 3.0, 2.0 / 3.0);
    assert_eq!(
        r.layers[0].reuse,
        [third, two_thirds, two_thirds, two_thirds]
    );
}
