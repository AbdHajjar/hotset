use std::collections::BTreeMap;
use std::path::Path;
use std::time::Instant;

use anyhow::{Context as _, bail};
use hotset_hw::{Backend, Profile};
use hotset_model::ModelLayout;
use hotset_plan::{Placement, Plan};
use hotset_runtime::{Runtime, fastest_backend};
use hotset_sim::{Pool, Replay, Semantics, Tiers};
use hotset_trace::hst;
use serde::Serialize;

use crate::inspect::bytes;

pub struct Args<'a> {
    pub model: &'a Path,
    pub pack: &'a Path,
    pub plan: &'a Path,
    pub trace: &'a Path,
    pub hw: &'a Path,
    pub fast: &'a str,
    pub slow: &'a str,
    pub backend: &'a str,
    pub depth: usize,
    pub json: bool,
}

#[derive(Serialize)]
struct Report {
    tokens: u64,
    micro_batches: usize,
    placement: &'static str,
    backend: Backend,
    /// Predicted read time of each candidate backend, chosen one included.
    predicted_by_backend: BTreeMap<Backend, f64>,
    depth: usize,
    requests: u64,
    hits: u64,
    misses: u64,
    simulated_hits: u64,
    simulated_misses: u64,
    bytes_read: u64,
    /// Simulator's slow-to-fast copy time under fetch.
    predicted_seconds: f64,
    /// Time the runtime spent in reads.
    measured_seconds: f64,
    measured_over_predicted: f64,
    /// Whole replay, request bookkeeping included.
    wall_seconds: f64,
}

pub fn replay_io(args: &Args<'_>) -> anyhow::Result<()> {
    let named = match args.backend {
        "auto" => None,
        name => Some(name.parse::<Backend>().map_err(anyhow::Error::msg)?),
    };
    let model = ModelLayout::open(args.model)
        .with_context(|| format!("reading {}", args.model.display()))?;
    let plan = Plan::read(args.plan)?;
    let trace = hst::read(args.trace)?;
    trace.check_model(&model)?;
    let placed = plan.placement(&model)?;
    let placement = match placed {
        Placement::Cache(_) => "decayed LFU cache",
        Placement::Pins(_) => "pins",
    };
    let (policy, slots) = (placed.policy(), placed.slots());
    let hw = Profile::load(args.hw)?;
    let tiers = Tiers::pick(&hw, Some(args.fast), Some(args.slow))?;
    let pools = (0..slots.len())
        .map(|l| Pool {
            layers: vec![l],
            slots: slots[l],
        })
        .collect();
    let replay = Replay::new(&trace, pools)?;
    if replay.tokens() == 0 {
        bail!("the trace has no decode tokens to replay");
    }
    // A missing pack would otherwise surface as a missing curve: the auto
    // choice falls back to threads when it cannot open the pack.
    hotset_pack::Pack::open(args.pack)?;
    // The backend an engine picks, the way hotset_open picks it.
    let backend =
        named.unwrap_or_else(|| fastest_backend(&model, tiers.slow, args.pack, args.depth));
    let mut candidates: Vec<Backend> = tiers
        .slow
        .backends()
        .into_iter()
        .filter(|b| Backend::AVAILABLE.contains(b))
        .collect();
    if !candidates.contains(&backend) {
        candidates.push(backend);
    }
    // The runtime fetches every miss; the plan's admission ratio only
    // matters under bypass.
    let mut predicted_by_backend = BTreeMap::new();
    for &candidate in &candidates {
        let Some(slow) = tiers.slow.curve_for(candidate) else {
            bail!(
                "the profile has no {candidate} curve for tier `{}`; probe again on this machine",
                tiers.slow.name
            );
        };
        let tiers = Tiers {
            slow: &slow,
            ..tiers
        };
        let transfer = replay
            .timed(policy, Semantics::Fetch, &model, &tiers)?
            .transfer;
        predicted_by_backend.insert(candidate, transfer);
    }
    let predicted = predicted_by_backend[&backend];
    if predicted == 0.0 {
        bail!("the plan keeps every requested expert resident, so nothing is read");
    }
    let simulated = replay.run(policy, Semantics::Fetch)?;

    let mut rt = Runtime::open_model(&model, args.pack, policy, &slots, backend, args.depth)?;
    // One pool per layer, so pool ids are expert ids and every pool holds
    // one step per micro-batch.
    let mut steps: Vec<_> = (0..slots.len()).map(|l| replay.steps(l)).collect();
    let start = Instant::now();
    let mut micro_batches = 0;
    'replay: loop {
        for (layer, steps) in steps.iter_mut().enumerate() {
            let Some(ids) = steps.next() else {
                break 'replay;
            };
            rt.request(layer, ids)?;
        }
        micro_batches += 1;
    }
    let wall_seconds = start.elapsed().as_secs_f64();

    let stats = rt.stats();
    let measured_seconds: f64 = stats.iter().map(|s| s.read_seconds).sum();
    let report = Report {
        tokens: replay.tokens(),
        micro_batches,
        placement,
        backend,
        predicted_by_backend,
        depth: args.depth,
        requests: stats.iter().map(|s| s.requests).sum(),
        hits: stats.iter().map(|s| s.hits).sum(),
        misses: stats.iter().map(|s| s.misses).sum(),
        simulated_hits: simulated.iter().map(|c| c.hits).sum(),
        simulated_misses: simulated.iter().map(|c| c.requests - c.hits).sum(),
        bytes_read: stats.iter().map(|s| s.bytes_read).sum(),
        predicted_seconds: predicted,
        measured_seconds,
        measured_over_predicted: measured_seconds / predicted,
        wall_seconds,
    };
    if args.json {
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else {
        print!("{}", table(&report, args.slow));
    }
    if (report.hits, report.misses) != (report.simulated_hits, report.simulated_misses) {
        bail!("the runtime's hits and misses differ from the simulator's");
    }
    Ok(())
}

#[expect(clippy::cast_precision_loss, reason = "a rate")]
fn table(r: &Report, slow: &str) -> String {
    let gbps = |seconds: f64| r.bytes_read as f64 / seconds / 1e9;
    let candidates: Vec<String> = r
        .predicted_by_backend
        .iter()
        .map(|(b, s)| format!("{b} {s:.2} s"))
        .collect();
    format!(
        "{} decode tokens, {} micro-batches, {}\n\
         backend {} at depth {} (predicted: {})\n\
         requests {}: {} hits, {} misses (simulator: {} hits, {} misses)\n\
         read {} from the pack\n\
         predicted read time ({slow}): {:.2} s ({:.2} GB/s)\n\
         measured read time:  {:.2} s ({:.2} GB/s), {:.3}x the prediction\n\
         replay wall time:    {:.2} s\n",
        r.tokens,
        r.micro_batches,
        r.placement,
        r.backend,
        r.depth,
        candidates.join(", "),
        r.requests,
        r.hits,
        r.misses,
        r.simulated_hits,
        r.simulated_misses,
        bytes(r.bytes_read),
        r.predicted_seconds,
        gbps(r.predicted_seconds),
        r.measured_seconds,
        gbps(r.measured_seconds),
        r.measured_over_predicted,
        r.wall_seconds,
    )
}
