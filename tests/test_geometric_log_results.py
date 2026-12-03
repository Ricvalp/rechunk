"""Archived telemetry follows the same source, data and stage lineage as a live fit."""

import pytest

from rechunk.artifacts import read, write_json
from rechunk.geometric import pipeline, protocol
from rechunk.geometric.data import prepare


def test_only_the_verified_logging_upgrade_can_reuse_old_plans():
    versions = protocol._telemetry_versions()
    old = versions["implementation"]["before"]
    new = versions["implementation"]["after"]
    assert old != new and protocol.compatible_code(old, new)
    assert not protocol.compatible_code(new, old)
    assert not protocol.compatible_code(old, "unknown")
    assert not protocol.compatible_code("unknown", new)
    assert protocol.policy_source_hash("unknown") == "unknown"


def test_replay_verifies_original_stage_before_publishing(tmp_path, monkeypatch):
    cfg = protocol.REPO / "configs/geometric/pendulum_smoke.yaml"
    run = tmp_path / "run"
    data = prepare("pendulum_recovery", tmp_path)
    protocol.plan(cfg, tmp_path, run, "cpu")
    p = protocol.checked(run / "plan.json")
    stage = protocol.stagepath(run, 17, "fit")
    stage.mkdir(parents=True)
    write_json(stage / "index.json", {"models": [], "proposers": []})
    write_json(
        stage / "receipt.json",
        protocol.signed(
            {
                "parents": {"plan": p["checksum"]},
                "files": protocol.footprint(stage),
                "status": "completed",
                "stage": "fit",
                "seed": 17,
            }
        ),
    )
    visited = []

    def visit(run_dir, out, saved_plan, loaded_data, stage_name, seed, *, backfill):
        assert loaded_data.ids == data.ids and saved_plan == p
        assert run_dir == run and out == stage and seed == 17 and backfill
        visited.append(stage_name)

    monkeypatch.setattr(pipeline, "_log_stage_result", visit)
    pipeline.log_results(run, "evaluate")
    assert visited == ["fit"]
    assert not (protocol.stagepath(run, 17, "screen")).exists()
    assert read(run / "plan.json") == p
    (stage / "index.json").write_text("{}")
    with pytest.raises(ValueError, match="Corrupt or missing"):
        pipeline.log_results(run, "fit")
    assert visited == ["fit"]
