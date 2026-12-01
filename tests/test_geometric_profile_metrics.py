"""Metrics used by real teacher attempts and by the frozen experiment plan."""

from pathlib import Path

import numpy as np
import pytest
import yaml

from rechunk.artifacts import digest
from rechunk.geometric.banks import Case, Support, calibrate, ccil_draw, make_bank
from rechunk.geometric.data import prepare
from rechunk.geometric.models import HistoryMap
from rechunk.geometric.protocol import FROZEN, config_at


class Policy:
    def sample(self, history, seed):
        return np.zeros((16, 1)), np.zeros((16, 1))


def test_configured_case_geometry_and_generated_history_semantics(tmp_path):
    data = prepare("pendulum_recovery", tmp_path)
    c = config_at(Path("configs/geometric/pendulum_smoke.yaml"))
    Q = 0.01 * np.array([[1.0, 0.1, 0.0], [0.1, 2.0, 0.2], [0.0, 0.2, 1.0]])
    R = np.array(
        [[4.0, 0.3, 0.2, 0.0], [0.3, 1.0, 0.1, 0.2], [0.2, 0.1, 2.0, 0.4], [0.0, 0.2, 0.4, 3.0]]
    )
    c.update(history_metric=Q.tolist(), action_metrics={4: R.tolist()})
    config = tmp_path / "weighted.yaml"
    config.write_text(yaml.safe_dump(c))
    c = config_at(config)
    assert {"history_metric", "action_metrics"} <= set(FROZEN)
    bank = make_bank(data, Policy(), "fm", 17, "train", 1, c, "test-proposer")[0]
    idx = bank["episode_id"]
    bank.update(t=8, q=12, history=data.history(idx, 8))
    actions = data.episode(idx).actions
    bank.update(expert_prefix=actions[8:12], applied_prefix=actions[8:12] + 0.01)
    model = HistoryMap(data, "oracle", 1).double().eval().requires_grad_(False)
    support = Support(data, c)
    cal = calibrate(data, model, c, 4, support)

    def case(cfg):
        return Case(data, model, bank, 4, cfg, "oracle", cal, support, "privileged-oracle-fixture")

    weighted = case(c)
    identity = case({**c, "history_metric": "identity", "action_metrics": {}})
    np.testing.assert_array_equal(weighted.p.Q, Q)
    np.testing.assert_array_equal(weighted.p.R, R)
    np.testing.assert_array_equal(identity.p.R, np.eye(4))
    row = weighted.attempt("direct")
    plain = identity.attempt("direct")
    assert row["solver"]["success"] and plain["solver"]["success"]
    assert row["metrics"]["Q"]["sha256"] == digest(Q)
    assert row["metrics"]["R"]["sha256"] == digest(R)
    assert row["metric_hash"] != plain["metric_hash"]
    assert not np.allclose(row["solver"]["U"], plain["solver"]["U"], rtol=0, atol=1e-6)
    assert row["label"]["metric_hash"] == row["metric_hash"]

    method = "ccil_block_disturbed_action"
    draw = ccil_draw(data, bank, 4, 0.02)
    generated = weighted.attempt(method, draw=draw)
    assert generated["solver"]["success"]
    displacement = np.asarray(generated["generated_history"]) - generated["initialization_history"]
    dist_Q = np.sqrt(displacement @ Q @ displacement)
    dist_l2 = np.linalg.norm(displacement)
    assert 0 < dist_Q < dist_l2
    assert generated["history_displacement_Q"] == pytest.approx(dist_Q)
    assert generated["query_deviation"] == pytest.approx(dist_l2)
    assert generated["predicted_query"] == generated["history"] == generated["generated_history"]
    assert generated["model_anchor"] == generated["initialization_history"]
    narrow = case({**c, "ccil_history_radius": 0.5 * (dist_Q + dist_l2)}).attempt(method, draw=draw)
    assert narrow["accepted"], narrow["reasons"]
    assert narrow["solver"]["history_displacement_Q"] == pytest.approx(
        narrow["history_displacement_Q"]
    )
    failed = case({**c, "ccil_history_radius": 0.0}).attempt(method, draw=draw)
    assert not failed["solver"]["success"] and not failed["accepted"]
    assert failed["model_anchor"] == failed["initialization_history"]
    assert failed["expert_replay"] and failed["proposed_normalized"] == draw["normalized"]
    for field in (
        "generated_history",
        "predicted_query",
        "query_deviation",
        "history",
        "history_displacement_Q",
        "already_adequate",
        "unchanged_norm",
        "unchanged_path",
    ):
        assert failed[field] is None


@pytest.mark.parametrize(
    "changes",
    [
        dict(history_metric=[[1.0]]),
        dict(history_metric="euclidean"),
        dict(action_metrics={"4": np.diag([1.0, 1.0, -1.0, 2.0]).tolist()}),
        dict(action_metrics={4: "identity", "4": "identity"}),
        dict(action_metrics={"0": "identity"}),
        dict(action_metrics={"4": np.ones((2, 2)).tolist()}),
    ],
)
def test_bad_metric_profile_refused_before_fitting(tmp_path, changes):
    c = config_at(Path("configs/geometric/pendulum_smoke.yaml"))
    path = tmp_path / "profile.yaml"
    path.write_text(yaml.safe_dump({**c, **changes}))
    with pytest.raises(ValueError):
        config_at(path)


def test_natural_bank_checks_and_preserves_every_policy_draw(tmp_path):
    data = prepare("pendulum_recovery", tmp_path)
    config = config_at(Path("configs/geometric/pendulum_smoke.yaml"))
    intended = np.arange(16, dtype=float)[:, None]
    projected = data.project(intended)
    draws = iter(
        [
            (intended, projected),
            (intended[:, 0], projected),
            (intended, projected[:-1]),
            (intended, np.zeros_like(projected)),
            (intended, intended),
            (np.full_like(intended, np.nan), projected),
        ]
    )

    class Draws:
        def sample(self, history, seed):
            return next(draws)

    records = make_bank(data, Draws(), "fm", 17, "train", 6, config, "fixture")
    assert len({r["id"] for r in records}) == 6
    assert records[0]["status"] == "sampled"
    np.testing.assert_array_equal(records[0]["applied_chunk"], projected)
    for r in records[1:]:
        assert r["status"] == "invalid_proposal" and r["applied_prefix"] is None
        assert r["error"] and "intended_chunk" in r and "applied_chunk" in r
    assert records[-1]["intended_chunk"][0] == [None]
