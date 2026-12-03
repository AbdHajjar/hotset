//! Importer for moe-cache-lab routing JSONL (`moe-cache-lab.routing-jsonl`).
//!
//! Each file is one sequence. Version 1 is imported fully. Version 2 is
//! imported when its only routing stage is `decoder` and every event is
//! assigned: GGUF models are decoder-only and route every token, so encoder
//! stages and capacity-dropped events are rejected. The reader is as strict as
//! the format: unknown fields, duplicate keys and out-of-order events fail.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use hotset_model::ModelLayout;
use serde::Deserialize;
use serde::de::DeserializeOwned;

use super::{check_width, lines, slot};
use crate::{Error, Meta, Phase, Provenance, Sequence, Tokens, Trace};

const FORMAT: &str = "moe-cache-lab.routing-jsonl";

#[derive(Deserialize)]
struct Version {
    format_version: u32,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct MetaV1 {
    record_type: String,
    format: String,
    #[serde(rename = "format_version")]
    _version: u32,
    model_id: String,
    num_experts: Option<u32>,
    experts_per_token: Option<usize>,
    #[serde(rename = "source_text")]
    _source_text: Option<String>,
    #[serde(rename = "generated_text")]
    _generated_text: Option<String>,
    #[serde(rename = "capture_method")]
    _capture_method: Option<String>,
    #[serde(rename = "created_at")]
    _created_at: Option<String>,
    #[serde(rename = "transformers_version")]
    _transformers_version: Option<String>,
    #[serde(rename = "model_revision")]
    _model_revision: Option<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct MetaV2 {
    record_type: String,
    format: String,
    #[serde(rename = "format_version")]
    _version: u32,
    model_id: String,
    routing_stages: Vec<Stage>,
    #[serde(rename = "source_text")]
    _source_text: Option<String>,
    #[serde(rename = "generated_text")]
    _generated_text: Option<String>,
    #[serde(rename = "capture_method")]
    _capture_method: Option<String>,
    #[serde(rename = "created_at")]
    _created_at: Option<String>,
    #[serde(rename = "transformers_version")]
    _transformers_version: Option<String>,
    #[serde(rename = "model_revision")]
    _model_revision: Option<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Stage {
    routing_stage: String,
    num_experts: u32,
    assigned_experts_per_token: usize,
    #[serde(rename = "allows_unassigned")]
    _allows_unassigned: bool,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct EventV1 {
    record_type: String,
    phase: String,
    token_position: u32,
    layer: u32,
    selected_experts: Vec<u32>,
    #[serde(rename = "token_id")]
    _token_id: Option<u64>,
    #[serde(default)]
    selected_probabilities: Vec<f64>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct EventV2 {
    record_type: String,
    routing_stage: String,
    phase: String,
    token_position: u32,
    layer: u32,
    assignment_state: String,
    selected_experts: Vec<u32>,
    selected_probabilities: Vec<f64>,
    #[serde(rename = "token_id")]
    _token_id: Option<u64>,
    unassigned_reason: Option<String>,
}

/// One routing event in the shape shared by both versions.
struct Event {
    prompt: bool,
    pos: u32,
    layer: u32,
    experts: Vec<u32>,
    probabilities: Vec<f64>,
}

/// Per-file limits from the metadata.
struct Limits {
    experts: Option<u32>,
    width: Option<usize>,
}

/// Imports one sequence per file, in the given order.
pub fn import(files: &[PathBuf], model: &ModelLayout) -> Result<Trace, Error> {
    let mut tokens = Tokens::new(model.moe_layers.len());
    let mut model_ids = Vec::new();
    let mut next_ubatch = 0;
    for (seq, path) in (0u32..).zip(files) {
        let (model_id, routes) = read_file(path, model)?;
        if !model_ids.contains(&model_id) {
            model_ids.push(model_id);
        }
        let prompt_ubatch = next_ubatch;
        next_ubatch += u32::from(routes.values().any(|(prompt, _)| *prompt));
        for (pos, (prompt, layers)) in routes {
            let ubatch = if prompt {
                prompt_ubatch
            } else {
                next_ubatch += 1;
                next_ubatch - 1
            };
            let phase = if prompt {
                Phase::Prefill
            } else {
                Phase::Decode
            };
            let mut ids = Vec::with_capacity(layers.len());
            for (layer, experts) in model.moe_layers.iter().zip(layers) {
                let experts = experts.ok_or_else(|| {
                    Error::Invalid(format!(
                        "{}: position {pos} has no routing for block {}",
                        path.display(),
                        layer.block
                    ))
                })?;
                ids.push(experts);
            }
            tokens.push(seq, pos, phase, ubatch, ids.iter().map(Vec::as_slice));
        }
    }
    let mut meta = Meta::for_model(
        model,
        Provenance::Runtime,
        format!("moe-cache-lab ({})", model_ids.join(", ")),
    );
    meta.sequences = vec![Sequence::default(); files.len()];
    let trace = Trace { meta, tokens };
    trace.validate()?;
    Ok(trace)
}

/// Per position: whether it is a prompt token, and its experts per MoE layer.
type Routes = BTreeMap<u32, (bool, Vec<Option<Vec<u16>>>)>;

/// Reads one file into its model id and routes, checking the format rules.
fn read_file(path: &Path, model: &ModelLayout) -> Result<(String, Routes), Error> {
    let fail = |line: usize, reason: String| Error::Malformed {
        what: "moe-cache-lab trace",
        reason: format!("{} line {line}: {reason}", path.display()),
    };
    let mut lines = lines(path)?;
    let (n, first) = lines
        .next()
        .ok_or_else(|| fail(1, "the file is empty".into()))??;
    let version: Version = parse(&first).map_err(|e| fail(n, e))?;
    let (model_id, limits) = match version.format_version {
        1 => {
            let m: MetaV1 = parse(&first).map_err(|e| fail(n, e))?;
            check_header(&m.record_type, &m.format).map_err(|e| fail(n, e))?;
            let limits = Limits {
                experts: m.num_experts,
                width: m.experts_per_token,
            };
            (m.model_id, limits)
        }
        2 => {
            let m: MetaV2 = parse(&first).map_err(|e| fail(n, e))?;
            check_header(&m.record_type, &m.format).map_err(|e| fail(n, e))?;
            let [stage] = m.routing_stages.as_slice() else {
                return Err(unsupported(
                    path,
                    "only single-stage decoder traces are imported",
                ));
            };
            if stage.routing_stage != "decoder" {
                return Err(unsupported(path, "encoder routing stages are not imported"));
            }
            let limits = Limits {
                experts: Some(stage.num_experts),
                width: Some(stage.assigned_experts_per_token),
            };
            (m.model_id, limits)
        }
        v => return Err(unsupported(path, &format!("format_version {v}"))),
    };
    if model_id.is_empty() {
        return Err(fail(n, "model_id is empty".into()));
    }

    let mut routes = Routes::new();
    let mut last: Option<(bool, u32, u32)> = None;
    let mut max_prompt_pos = None;
    for line in lines {
        let (n, line) = line?;
        let event = if version.format_version == 1 {
            event_v1(&line).map(Some)
        } else {
            event_v2(&line)
        }
        .map_err(|e| fail(n, e))?
        .ok_or_else(|| {
            unsupported(
                path,
                "capacity-dropped (unassigned) events are not imported",
            )
        })?;
        // Binding to the model first bounds the event width for check_event.
        let s = slot(model, event.layer)?;
        let layer = &model.moe_layers[s];
        if let Some(experts) = limits.experts.filter(|&e| e != layer.n_experts) {
            return Err(Error::Model(format!(
                "block {} has {experts} experts in the trace, {} in the model",
                layer.block, layer.n_experts
            )));
        }
        check_width(model, s, event.experts.len())?;
        check_event(&event, &limits).map_err(|e| fail(n, e))?;

        // Prompt events are layer-major, generated events token-major, and
        // all prompt positions come before all generated positions.
        let key = if event.prompt {
            (event.layer, event.pos)
        } else {
            (event.pos, event.layer)
        };
        let in_order = match last {
            None => true,
            Some((prompt, a, b)) if prompt == event.prompt => (a, b) < key,
            Some((prompt, ..)) => prompt && max_prompt_pos.is_none_or(|p| p < event.pos),
        };
        if !in_order {
            return Err(fail(
                n,
                format!(
                    "event at position {} layer {} is out of order",
                    event.pos, event.layer
                ),
            ));
        }
        last = Some((event.prompt, key.0, key.1));
        if event.prompt {
            max_prompt_pos = max_prompt_pos.max(Some(event.pos));
        }

        let ids = event
            .experts
            .iter()
            .map(|&e| u16::try_from(e))
            .collect::<Result<_, _>>()
            .map_err(|_| fail(n, "expert id above 65535".into()))?;
        let (_, layers) = routes
            .entry(event.pos)
            .or_insert_with(|| (event.prompt, vec![None; model.moe_layers.len()]));
        layers[s] = Some(ids);
    }
    if routes.is_empty() {
        return Err(fail(n, "the trace has no routing events".into()));
    }
    Ok((model_id, routes))
}

fn parse<T: DeserializeOwned>(line: &str) -> Result<T, String> {
    serde_json::from_str(line).map_err(|e| e.to_string())
}

fn check_header(record_type: &str, format: &str) -> Result<(), String> {
    if record_type != "metadata" || format != FORMAT {
        return Err(format!(
            "expected a `metadata` record of format {FORMAT}, found `{record_type}` of `{format}`"
        ));
    }
    Ok(())
}

fn event_v1(line: &str) -> Result<Event, String> {
    let e: EventV1 = parse(line)?;
    check_record_type(&e.record_type)?;
    let prompt = match e.phase.as_str() {
        "prompt" => true,
        "generated" => false,
        p => return Err(format!("unknown phase `{p}`")),
    };
    Ok(Event {
        prompt,
        pos: e.token_position,
        layer: e.layer,
        experts: e.selected_experts,
        probabilities: e.selected_probabilities,
    })
}

/// The event, or `None` for a capacity-dropped event.
fn event_v2(line: &str) -> Result<Option<Event>, String> {
    let e: EventV2 = parse(line)?;
    check_record_type(&e.record_type)?;
    if e.routing_stage != "decoder" {
        return Err(format!(
            "routing stage `{}` is not declared",
            e.routing_stage
        ));
    }
    match (e.assignment_state.as_str(), e.unassigned_reason.as_deref()) {
        ("assigned", None) => {}
        ("unassigned", Some("capacity")) => return Ok(None),
        (state, reason) => {
            return Err(format!(
                "assignment_state `{state}` with unassigned_reason {reason:?}"
            ));
        }
    }
    let prompt = match e.phase.as_str() {
        "decoder_prompt" => true,
        "decoder_generated" => false,
        p => return Err(format!("unknown decoder phase `{p}`")),
    };
    Ok(Some(Event {
        prompt,
        pos: e.token_position,
        layer: e.layer,
        experts: e.selected_experts,
        probabilities: e.selected_probabilities,
    }))
}

fn check_record_type(record_type: &str) -> Result<(), String> {
    if record_type == "routing_selection" {
        Ok(())
    } else {
        Err(format!(
            "expected a `routing_selection` record, found `{record_type}`"
        ))
    }
}

fn check_event(e: &Event, limits: &Limits) -> Result<(), String> {
    let width = e.experts.len();
    if width == 0 || limits.width.is_some_and(|w| w != width) {
        return Err(format!(
            "{width} selected experts, expected {:?}",
            limits.width
        ));
    }
    for (i, &x) in e.experts.iter().enumerate() {
        if e.experts[..i].contains(&x) || limits.experts.is_some_and(|n| x >= n) {
            return Err(format!("selected expert {x} is repeated or out of range"));
        }
    }
    let probabilities_ok = (e.probabilities.is_empty() || e.probabilities.len() == width)
        && e.probabilities.iter().all(|p| (0.0..=1.0).contains(p));
    if !probabilities_ok {
        return Err("selected_probabilities must be empty or one value in 0..=1 per expert".into());
    }
    Ok(())
}

fn unsupported(path: &Path, reason: &str) -> Error {
    Error::Unsupported(format!("{}: {reason}", path.display()))
}
