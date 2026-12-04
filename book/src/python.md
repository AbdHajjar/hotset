# Python

The `hotset` Python package exposes the simulator and the planner. It reads
the same files the command-line tool writes (traces, hardware profiles,
plans) and returns the reports of the matching `--json` commands as
dictionaries.

```sh
pip install hotset
```

Wheels are built for CPython 3.9 and later (abi3) on Linux, macOS and
Windows. Recording traces, probing hardware and packing experts need the
command-line tool.

## Example

```python
import json
import hotset

GiB = 1 << 30

# Compare cache policies for a 2.5 GiB fast tier, timed on a hardware profile.
report = hotset.simulate("holdout.hst", "model.gguf", int(2.5 * GiB), hw="hw.toml")
for row in report["policies"]:
    print(row["policy"], row["hits"] / row["requests"])

# Plan a placement for the hotset runtime and score it on held-out routing.
plan = hotset.plan("model.gguf", "hw.toml", "train.hst", int(2.5 * GiB),
                   holdout="holdout.hst", planner="greedy", semantics="fetch")
print(plan["fitness"]["holdout"]["tokens_per_second"])
with open("gen0.json", "w") as f:
    json.dump(plan, f)

# Evolve it into a per-layer cache; keep the child only if it was promoted.
outcome = hotset.evolve("model.gguf", "hw.toml", "gen0.json",
                        "train.hst", "holdout.hst", generations=40, seed=0)
if outcome["promoted"]:
    with open("gen1.json", "w") as f:
        json.dump(outcome["child"], f)
```

## Functions

Budgets are bytes. Paths can be strings or `pathlib.Path`. Keyword
arguments mirror the options of the command of the same name;
`pins_from` is `--profile` there.

### `simulate(trace, model, budget, *, ...)`

Replays a trace under every cache policy and Belady's MIN.

| argument | default | meaning |
|---|---|---|
| `scope` | `"layer"` | `"layer"` or `"global"` |
| `semantics` | `"fetch"` | `"fetch"` or `"bypass"` |
| `pins_from` | `None` | trace whose most requested experts the static policy pins; the replayed trace when `None` |
| `half_life` | `16.0` | decayed LFU's half-life in decode micro-batches |
| `admit` | `0.0` | admission ratio under bypass |
| `prefetch` | `None` | time each layer's misses as read ahead while the layer before computes, with this share predicted right (0 to 1) |
| `hw` | `None` | hardware profile; adds predicted timing to each row |
| `fast`, `slow` | `None` | tier names; the profile's first two when `None` |

Returns a dict with `budget`, `scope`, `semantics`, `pools`, `policies`,
`static_pins_from`, with `hw` also `hardware`, and, when set, `prefetch`.
Each row of `policies` has `policy`, `requests`, `hits`, `misses`,
`admissions`, `bytes_moved`, with `hw` also `timing`, and, with a
calibrated profile, `expected_tps`.

### `plan(model, hw, train, budget, *, ...)`

Places experts within the budget and scores the placement.

| argument | default | meaning |
|---|---|---|
| `holdout` | `None` | trace to score the plan on besides `train` |
| `planner` | `"layers"` | `"layers"` or `"greedy"` |
| `semantics` | `"bypass"` | `"fetch"` for the hotset runtime, `"bypass"` for llama.cpp |
| `fast`, `slow` | `None` | tier names |

Returns the plan as a dict, in the format `hotset plan` writes; dump it as
JSON to use it with the other tools. `plan["fitness"]` holds the
predicted `tokens_per_second`, `hit_rate` and `of_bound` on each trace and
for the block baseline.

### `evolve(model, hw, parent, train, holdout, *, generations=40, seed=0)`

Evolves the plan at `parent` into a per-layer cache. Returns a dict with
`child` (the plan), `parent` (the parent's fitness on the same inputs) and
`promoted`. Unlike `hotset evolve`, it writes nothing.

## Errors

Every function raises `hotset.HotsetError` with the file and the cause when
an input cannot be read or does not match the model:

```python
try:
    hotset.plan("missing.gguf", "hw.toml", "train.hst", 1 << 30)
except hotset.HotsetError as e:
    print(e)  # missing.gguf: cannot read missing.gguf: ...
```

The functions release the GIL while they work, so they can run in threads.
