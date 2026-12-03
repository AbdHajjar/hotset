//! Python bindings to hotset's simulator and planner.
//!
//! Each function takes file paths and returns the report `hotset ... --json`
//! prints, as a dict.

use std::error::Error;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use hotset_hw::Profile;
use hotset_model::ModelLayout;
use hotset_plan::{Inputs, Plan, Planner, Traces};
use hotset_sim::{Comparison, Scope, Semantics, Settings, Tiers};
use hotset_trace::Trace;
use pyo3::create_exception;
use pyo3::exceptions::PyException;
use pyo3::prelude::*;
use serde::Serialize;

create_exception!(
    hotset,
    HotsetError,
    PyException,
    "Raised when hotset cannot read or use an input."
);

/// `e` and its sources as a `HotsetError`, after `context` if given.
fn fail(context: Option<&Path>, e: &dyn Error) -> PyErr {
    let mut msg = context.map_or_else(String::new, |p| format!("{}: ", p.display()));
    let _ = write!(msg, "{e}");
    let mut source = e.source();
    while let Some(s) = source {
        let text = s.to_string();
        // Some errors already print their source.
        if !msg.ends_with(&text) {
            let _ = write!(msg, ": {text}");
        }
        source = s.source();
    }
    HotsetError::new_err(msg)
}

fn model(path: &Path) -> PyResult<ModelLayout> {
    ModelLayout::open(path).map_err(|e| fail(Some(path), &e))
}

fn profile(path: &Path) -> PyResult<Profile> {
    Profile::load(path).map_err(|e| fail(None, &e))
}

/// The trace at `path`, checked against `model`, and the hash of its file.
fn trace(path: &Path, model: &ModelLayout) -> PyResult<(Trace, String)> {
    let (trace, hash) = Traces::read(path).map_err(|e| fail(None, &e))?;
    trace.check_model(model).map_err(|e| fail(Some(path), &e))?;
    Ok((trace, hash))
}

fn tiers<'a>(hw: &'a Profile, fast: Option<&str>, slow: Option<&str>) -> PyResult<Tiers<'a>> {
    Tiers::pick(hw, fast, slow).map_err(|e| fail(None, &e))
}

/// `value` as a Python object, through JSON.
fn to_python<'py>(py: Python<'py>, value: &impl Serialize) -> PyResult<Bound<'py, PyAny>> {
    let text = serde_json::to_string(value).map_err(|e| fail(None, &e))?;
    py.import("json")?.call_method1("loads", (text,))
}

#[derive(Serialize)]
struct Report {
    #[serde(flatten)]
    comparison: Comparison,
    static_pins_from: String,
}

/// Replays a trace under every cache policy and MIN, timed on `hw` if given.
#[pyfunction]
#[pyo3(signature = (
    trace, model, budget, *, scope = "layer".into(), semantics = "fetch".into(), pins_from = None,
    half_life = 16.0, admit = 0.0, prefetch = None, hw = None, fast = None, slow = None
))]
#[expect(clippy::too_many_arguments, reason = "mirrors `hotset simulate`")]
fn simulate<'py>(
    py: Python<'py>,
    trace: PathBuf,
    model: PathBuf,
    budget: u64,
    scope: String,
    semantics: String,
    pins_from: Option<PathBuf>,
    half_life: f64,
    admit: f64,
    prefetch: Option<f64>,
    hw: Option<PathBuf>,
    fast: Option<String>,
    slow: Option<String>,
) -> PyResult<Bound<'py, PyAny>> {
    let settings = Settings {
        budget,
        scope: scope.parse::<Scope>().map_err(|e| fail(None, &e))?,
        semantics: semantics.parse::<Semantics>().map_err(|e| fail(None, &e))?,
        half_life,
        admit,
        prefetch,
    };
    let report = py.detach(|| {
        let layout = self::model(&model)?;
        let (replayed, _) = self::trace(&trace, &layout)?;
        let pins = pins_from
            .as_deref()
            .map(|p| self::trace(p, &layout))
            .transpose()?;
        let hw = hw.as_deref().map(profile).transpose()?;
        let tiers = hw
            .as_ref()
            .map(|hw| tiers(hw, fast.as_deref(), slow.as_deref()))
            .transpose()?;
        let comparison = hotset_sim::compare(
            &layout,
            &replayed,
            pins.as_ref().map(|(t, _)| t),
            &settings,
            hw.as_ref().zip(tiers),
        )
        .map_err(|e| fail(None, &e))?;
        PyResult::Ok(Report {
            comparison,
            static_pins_from: pins_from
                .as_deref()
                .map_or("this trace".into(), |p| p.display().to_string()),
        })
    })?;
    to_python(py, &report)
}

/// Places experts within `budget` bytes of the fast tier and scores the
/// placement on the train trace and, if given, the holdout trace.
#[pyfunction]
#[pyo3(signature = (
    model, hw, train, budget, *, holdout = None, planner = "layers".into(), fast = None,
    slow = None, semantics = "bypass".into()
))]
#[expect(clippy::too_many_arguments, reason = "mirrors `hotset plan`")]
fn plan<'py>(
    py: Python<'py>,
    model: PathBuf,
    hw: PathBuf,
    train: PathBuf,
    budget: u64,
    holdout: Option<PathBuf>,
    planner: String,
    fast: Option<String>,
    slow: Option<String>,
    semantics: String,
) -> PyResult<Bound<'py, PyAny>> {
    let semantics = semantics.parse::<Semantics>().map_err(|e| fail(None, &e))?;
    let planner = planner.parse::<Planner>().map_err(|e| fail(None, &e))?;
    let plan = py.detach(|| {
        let layout = self::model(&model)?;
        let profile = profile(&hw)?;
        let tiers = tiers(&profile, fast.as_deref(), slow.as_deref())?;
        let (train, train_hash) = trace(&train, &layout)?;
        let holdout = holdout.as_deref().map(|p| trace(p, &layout)).transpose()?;
        let inputs = Inputs {
            model: &layout,
            profile: &profile,
            tiers,
            budget,
            semantics,
            train: &train,
            holdout: holdout.as_ref().map(|(t, _)| t),
        };
        let traces = Traces {
            train: train_hash,
            holdout: holdout.as_ref().map(|(_, h)| h.clone()),
        };
        hotset_plan::plan(planner, &inputs, traces).map_err(|e| fail(None, &e))
    })?;
    to_python(py, &plan)
}

/// Mutates the plan at `parent` and keeps the child if it decodes the
/// holdout trace faster; the result says whether it was promoted.
#[pyfunction]
#[pyo3(signature = (model, hw, parent, train, holdout, *, generations = 40, seed = 0))]
#[expect(clippy::too_many_arguments, reason = "mirrors `hotset evolve`")]
fn evolve<'py>(
    py: Python<'py>,
    model: PathBuf,
    hw: PathBuf,
    parent: PathBuf,
    train: PathBuf,
    holdout: PathBuf,
    generations: u32,
    seed: u64,
) -> PyResult<Bound<'py, PyAny>> {
    let outcome = py.detach(|| {
        let layout = self::model(&model)?;
        let profile = profile(&hw)?;
        let plan = Plan::read(&parent).map_err(|e| fail(None, &e))?;
        let tiers = tiers(&profile, Some(&plan.fast), Some(&plan.slow))?;
        let (train, train_hash) = trace(&train, &layout)?;
        let (holdout, holdout_hash) = trace(&holdout, &layout)?;
        let inputs = Inputs {
            model: &layout,
            profile: &profile,
            tiers,
            budget: plan.budget,
            semantics: plan.semantics,
            train: &train,
            holdout: Some(&holdout),
        };
        // Lineage links plans by file name within one directory, as the CLI does.
        let parent_file = parent.file_name().map_or_else(
            || parent.display().to_string(),
            |n| n.to_string_lossy().into_owned(),
        );
        hotset_plan::evolve(
            &inputs,
            &plan,
            &parent_file,
            hotset_plan::Evolution { generations, seed },
            Traces {
                train: train_hash,
                holdout: Some(holdout_hash),
            },
        )
        .map_err(|e| fail(None, &e))
    })?;
    to_python(py, &outcome)
}

#[pymodule]
fn hotset(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("HotsetError", m.py().get_type::<HotsetError>())?;
    m.add_function(wrap_pyfunction!(simulate, m)?)?;
    m.add_function(wrap_pyfunction!(plan, m)?)?;
    m.add_function(wrap_pyfunction!(evolve, m)?)?;
    Ok(())
}
