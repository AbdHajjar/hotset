//! Every policy replayed on one trace against MIN, with predicted speeds
//! when a hardware profile is given.

use hotset_hw::{Efficiency, Profile};
use hotset_model::ModelLayout;
use hotset_trace::Trace;
use serde::Serialize;

use crate::{Error, LayerCounts, Policy, Pool, Replay, Scope, Semantics, Tiers, Timing};

/// What a comparison replays.
#[derive(Debug, Clone, Copy)]
pub struct Settings {
    /// Fast-tier bytes for experts.
    pub budget: u64,
    /// How the budget is divided between layers.
    pub scope: Scope,
    /// What a miss does.
    pub semantics: Semantics,
    /// Decayed LFU half-life in steps.
    pub half_life: f64,
    /// Decayed LFU admission threshold.
    pub admit: f64,
    /// Share of next-layer misses predicted and read ahead, under fetch;
    /// `None` reads every miss on demand.
    pub prefetch: Option<f64>,
}

/// Totals of one policy over all layers.
#[derive(Debug, Clone, Serialize)]
pub struct Row {
    /// Policy name: static, lru, lfu, decayed-lfu or min.
    pub policy: &'static str,
    /// Expert requests.
    pub requests: u64,
    /// Requests that found the expert resident.
    pub hits: u64,
    /// Requests that did not.
    pub misses: u64,
    /// Experts copied into the fast tier.
    pub admissions: u64,
    /// Fetch: every miss; bypass: every admission.
    pub bytes_moved: u64,
    /// Predicted decode time, with a hardware profile.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub timing: Option<Timing>,
    /// Predicted tokens per second scaled by the lowest and highest
    /// calibration ratio.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub expected_tps: Option<[f64; 2]>,
}

/// The tiers a timed replay ran on and the bound for them.
#[derive(Debug, Clone, Serialize)]
pub struct Hardware {
    /// Fingerprint of the profile.
    pub profile: String,
    /// Fast tier name.
    pub fast: String,
    /// Slow tier name.
    pub slow: String,
    /// Speed-of-light decode seconds.
    pub bound_seconds: f64,
    /// Speed-of-light decode tokens per second.
    pub bound_tokens_per_second: f64,
    /// Absent until `hotset calibrate` records a run.
    pub calibration: Option<Efficiency>,
}

/// The result of [`compare`].
#[derive(Debug, Clone, Serialize)]
pub struct Comparison {
    /// Fast-tier bytes for experts.
    pub budget: u64,
    /// How the budget was divided.
    pub scope: Scope,
    /// What a miss did.
    pub semantics: Semantics,
    /// Share of next-layer misses read ahead in the timing.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prefetch: Option<f64>,
    /// The pools the budget became.
    pub pools: Vec<Pool>,
    /// One row per policy, MIN last.
    pub policies: Vec<Row>,
    /// Bound and tiers, with a hardware profile.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub hardware: Option<Hardware>,
}

/// Replays `trace` under every policy; static pins are the experts most
/// requested in `pins_from`, or in `trace` itself.
///
/// With `hw`, each policy is also timed on those tiers. Both traces must
/// already match `model`.
pub fn compare(
    model: &ModelLayout,
    trace: &Trace,
    pins_from: Option<&Trace>,
    settings: &Settings,
    hw: Option<(&Profile, Tiers<'_>)>,
) -> Result<Comparison, Error> {
    let pools = settings.scope.pools(model, settings.budget);
    let replay = Replay::new(trace, pools.clone())?;
    let pins = match pins_from {
        Some(t) => Replay::new(t, pools.clone())?.top_requested(),
        None => replay.top_requested(),
    };
    if hw.is_some() && replay.tokens() == 0 {
        return Err(Error::NoTokens);
    }
    let tiers = hw.map(|(_, t)| t);
    let calibration = hw.and_then(|(p, _)| p.efficiency());
    let semantics = settings.semantics;
    if settings.prefetch.is_some() && semantics == Semantics::Bypass {
        return Err(Error::Policy(
            "prefetch reads misses ahead under fetch; bypass computes them in place".into(),
        ));
    }
    if settings.prefetch.is_some() && hw.is_none() {
        return Err(Error::Policy(
            "prefetch times reads ahead, so it needs a hardware profile".into(),
        ));
    }

    let policies = [
        ("static", Policy::Static(&pins)),
        ("lru", Policy::Lru),
        ("lfu", Policy::Lfu),
        (
            "decayed-lfu",
            Policy::DecayedLfu {
                half_life: settings.half_life,
                admit: settings.admit,
            },
        ),
        ("min", Policy::Min),
    ];
    let mut rows = Vec::new();
    for (policy, p) in policies {
        let counts = replay.run(p, semantics)?;
        let timing = tiers
            .map(|t| match settings.prefetch {
                Some(accuracy) => replay.prefetched(p, model, &t, accuracy),
                None => replay.timed(p, semantics, model, &t),
            })
            .transpose()?;
        let sum = |f: fn(&LayerCounts) -> u64| counts.iter().map(f).sum::<u64>();
        let bytes_moved = counts
            .iter()
            .zip(&model.moe_layers)
            .map(|(c, l)| {
                l.expert_bytes()
                    * match semantics {
                        Semantics::Fetch => c.misses(),
                        Semantics::Bypass => c.admissions,
                    }
            })
            .sum();
        rows.push(Row {
            policy,
            requests: sum(|c| c.requests),
            hits: sum(|c| c.hits),
            misses: sum(LayerCounts::misses),
            admissions: sum(|c| c.admissions),
            bytes_moved,
            timing,
            expected_tps: calibration.zip(timing).map(|(e, t)| {
                let tps = t.tokens_per_second();
                [tps * e.low, tps * e.high]
            }),
        });
    }
    let hardware = match hw {
        Some((profile, t)) => {
            let seconds = replay.bound(model, &t)?;
            #[expect(clippy::cast_precision_loss, reason = "a rate")]
            let bound_tokens_per_second = replay.tokens() as f64 / seconds;
            Some(Hardware {
                profile: profile.fingerprint(),
                fast: t.fast.name.clone(),
                slow: t.slow.name.clone(),
                bound_seconds: seconds,
                bound_tokens_per_second,
                calibration,
            })
        }
        None => None,
    };
    Ok(Comparison {
        budget: settings.budget,
        scope: settings.scope,
        semantics,
        prefetch: settings.prefetch,
        pools,
        policies: rows,
        hardware,
    })
}
