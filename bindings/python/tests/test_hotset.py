import json

import pytest

import hotset

# Two expert slots per layer.
BUDGET = 30_000


def test_simulate_compares_every_policy_against_min(fixture_dir):
    report = hotset.simulate(fixture_dir / "train.hst", fixture_dir / "model.gguf", BUDGET)
    names = [row["policy"] for row in report["policies"]]
    assert names == ["static", "lru", "lfu", "decayed-lfu", "min"]
    assert report["scope"] == "layer"
    assert "hardware" not in report
    assert report["static_pins_from"] == "this trace"
    # Static pins start resident; every other policy starts cold like MIN.
    min_misses = report["policies"][-1]["misses"]
    assert all(row["misses"] >= min_misses for row in report["policies"][1:])


def test_simulate_times_policies_with_a_profile(fixture_dir):
    report = hotset.simulate(
        str(fixture_dir / "holdout.hst"),
        str(fixture_dir / "model.gguf"),
        BUDGET,
        semantics="bypass",
        pins_from=fixture_dir / "train.hst",
        hw=fixture_dir / "hw.toml",
    )
    assert report["hardware"]["fast"] == "vram"
    assert report["hardware"]["slow"] == "ram"
    assert report["static_pins_from"].endswith("train.hst")
    assert all(row["timing"]["seconds"] > 0 for row in report["policies"])



def test_simulate_times_reads_ahead_no_slower_than_on_demand(fixture_dir):
    args = (fixture_dir / "holdout.hst", fixture_dir / "model.gguf", BUDGET)
    plain = hotset.simulate(*args, hw=fixture_dir / "hw.toml")
    ahead = hotset.simulate(*args, hw=fixture_dir / "hw.toml", prefetch=1.0)
    assert ahead["prefetch"] == 1.0
    for a, p in zip(ahead["policies"], plain["policies"]):
        assert a["timing"]["seconds"] <= p["timing"]["seconds"]


def test_plan_scores_train_and_holdout(fixture_dir):
    plan = hotset.plan(
        fixture_dir / "model.gguf",
        fixture_dir / "hw.toml",
        fixture_dir / "train.hst",
        BUDGET,
        holdout=fixture_dir / "holdout.hst",
        planner="greedy",
    )
    assert plan["planner"] == "greedy"
    assert plan["fitness"]["train"]["tokens_per_second"] > 0
    assert plan["fitness"]["holdout"]["tokens_per_second"] > 0
    assert plan["traces"]["holdout"] is not None


def test_evolve_judges_a_child_against_its_parent(fixture_dir, tmp_path):
    parent = hotset.plan(
        fixture_dir / "model.gguf",
        fixture_dir / "hw.toml",
        fixture_dir / "train.hst",
        BUDGET,
    )
    assert parent["planner"] == "greedy"
    assert parent["semantics"] == "fetch"
    parent_file = tmp_path / "gen0.json"
    parent_file.write_text(json.dumps(parent))
    outcome = hotset.evolve(
        fixture_dir / "model.gguf",
        fixture_dir / "hw.toml",
        parent_file,
        fixture_dir / "train.hst",
        fixture_dir / "holdout.hst",
        generations=5,
        seed=1,
    )
    assert isinstance(outcome["promoted"], bool)
    assert outcome["child"]["parent"] == "gen0.json"
    assert outcome["child"]["generation"] == parent["generation"] + 1
    assert outcome["parent"]["holdout"] is not None


def test_fetch_plans_record_their_semantics_and_evolve_under_them(fixture_dir, tmp_path):
    parent = hotset.plan(
        fixture_dir / "model.gguf",
        fixture_dir / "hw.toml",
        fixture_dir / "train.hst",
        BUDGET,
        semantics="fetch",
    )
    assert parent["semantics"] == "fetch"
    parent_file = tmp_path / "gen0.json"
    parent_file.write_text(json.dumps(parent))
    outcome = hotset.evolve(
        fixture_dir / "model.gguf",
        fixture_dir / "hw.toml",
        parent_file,
        fixture_dir / "train.hst",
        fixture_dir / "holdout.hst",
        generations=2,
    )
    assert outcome["child"]["semantics"] == "fetch"


def test_bad_inputs_raise_hotset_error(fixture_dir):
    with pytest.raises(hotset.HotsetError, match="model.gguf"):
        hotset.simulate(fixture_dir / "train.hst", fixture_dir / "missing" / "model.gguf", BUDGET)
    with pytest.raises(hotset.HotsetError, match="scope"):
        hotset.simulate(fixture_dir / "train.hst", fixture_dir / "model.gguf", BUDGET, scope="nope")
    with pytest.raises(hotset.HotsetError, match="no tier `hbm`"):
        hotset.plan(
            fixture_dir / "model.gguf",
            fixture_dir / "hw.toml",
            fixture_dir / "train.hst",
            BUDGET,
            fast="hbm",
        )
    with pytest.raises(hotset.HotsetError, match="semantics"):
        hotset.plan(
            fixture_dir / "model.gguf",
            fixture_dir / "hw.toml",
            fixture_dir / "train.hst",
            BUDGET,
            semantics="nope",
        )
