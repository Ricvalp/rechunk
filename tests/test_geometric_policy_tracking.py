"""Observed policy losses, isolated validation, legacy backfill and evaluation denominators."""

import json
import shutil
import sqlite3

import numpy as np
import pytest
import torch

from rechunk.artifacts import read, write_json
from rechunk.geometric import policies
from rechunk.geometric.data import prepare
from rechunk.geometric.policy_logging import log_saved_evaluation, log_saved_policy
from rechunk.geometric.tracking import tracking_options


def _events(directory):
    with sqlite3.connect(directory / "metrics.sqlite3") as db:
        return {
            step: json.loads(body)["metrics"]
            for step, body in db.execute("SELECT step, body FROM event ORDER BY step")
        }


@pytest.fixture(scope="module")
def original(tmp_path_factory):
    return prepare("pendulum_recovery", tmp_path_factory.mktemp("policy-tracking-data"))


@pytest.mark.parametrize("family", ["fm", "dp"])
def test_policy_validation_and_sparse_backfill(original, tmp_path, monkeypatch, family):
    torch.set_num_threads(1)
    cfg = {
        "H": 16,
        "K": 4,
        "M": 2,
        "fm_steps": 4,
        "dp_steps": 4,
        "policy_batch": 5,
        "policy_width": 8,
        "synthetic_fraction": 0.25,
        "policy_checkpoint_every": 3,
    }
    episodes_read = set()
    get_episode = original.episode

    def episode(eid):
        episodes_read.add(eid)
        return get_episode(eid)

    monkeypatch.setattr(original, "episode", episode)
    out = tmp_path / "live"
    with tracking_options(mode="disabled", log_every=2):
        path = policies.fit_policy(original, family, cfg, 30, out, "cpu")
    meta = read(out / "manifest.json")
    sidecar = tmp_path / ".geometric-telemetry" / "live"
    events = _events(sidecar)
    assert set(events) == {1, 2, 4}
    assert "validation/ema_loss" not in events[2]
    assert events[1]["validation/examples"] == events[4]["validation/examples"] == 128
    for step, metrics in events.items():
        assert 0 < metrics["optimizer/preclip_gradient_norm"] < float("inf")
        assert metrics["optimizer/ema_decay"] == min(
            meta["settings"]["ema_decay"], (step - 1) / step
        )
        assert metrics["optimizer/learning_rate"] == meta["settings"]["lr"]
        assert metrics["train/original_presentations"] == step * cfg["policy_batch"]
        assert (
            metrics["train/synthetic_presentations"] == metrics["train/distinct_labels_seen"] == 0
        )
    assert all(
        events[p["step"]]["train/loss"] == p["loss"]
        for p in meta["loss_curve"]
        if p["step"] in events
    )
    assert episodes_read == set(original.split["train"]) | set(original.split["validation"])
    p = policies.load_policy(original, path)
    episodes_read.clear()
    torch_state = torch.get_rng_state()
    probe = policies._validation_probe(original, p.cfg, 30, "cpu")
    assert episodes_read == set(original.split["validation"])
    assert policies._validation_loss(p.net, p.cfg, probe) == events[4]["validation/ema_loss"]
    assert policies._validation_loss(p.net, p.cfg, probe) == events[4]["validation/ema_loss"]
    assert torch.equal(torch.get_rng_state(), torch_state)
    assert np.isfinite(events[1]["validation/ema_loss"])
    assert read(sidecar / "summary.json")["metrics"]["checkpoint/sha256"] == meta["sha256"]

    # A legacy output has the scientific manifest/checkpoint but no rich journal.
    legacy = tmp_path / "legacy"
    legacy.mkdir()
    for filename in ("manifest.json", "policy.pt"):
        shutil.copyfile(out / filename, legacy / filename)
    with tracking_options(mode="disabled"):
        log_saved_policy(legacy)
        log_saved_policy(out)
    archive = tmp_path / ".geometric-telemetry" / "legacy"
    assert _events(archive) == {
        p["step"]: {"train/loss": p["loss"], "optimizer_step": p["step"]}
        for p in meta["loss_curve"]
    }
    assert read(archive / "run.json")["signature"] == read(sidecar / "run.json")["signature"]
    assert _events(sidecar) == events
    before_backfill = _events(archive)
    assert "validation/selected_ema_loss_cpu" not in read(archive / "summary.json")["metrics"]
    episodes_read.clear()
    with tracking_options(mode="disabled"):
        log_saved_policy(legacy, data=original)
    selected = read(archive / "summary.json")["metrics"]
    assert episodes_read == set(original.split["validation"])
    assert selected["validation/selected_ema_loss_cpu"] == events[4]["validation/ema_loss"]
    assert selected["validation/selected_ema_examples"] == 128
    assert selected["validation/selected_ema_family"] == family
    assert selected["validation/selected_ema_noise_seed"] == str(probe[2])
    assert _events(archive) == before_backfill

    monkeypatch.setitem(original.split, "validation", original.split["test"])
    with pytest.raises(ValueError, match="original split or normalization changed"):
        log_saved_policy(legacy, data=original)


def test_evaluation_logging_matches_scientific_denominators(tmp_path):
    out = tmp_path / "eval"

    def case(case_id, exposure, success, **kwargs):
        return dict(
            case_id=case_id,
            family="fm",
            model_kind="original",
            condition="demo",
            mode="closed_loop",
            bias=0.2,
            physical_available=True,
            exposure=exposure,
            success=success,
            score=float(success),
            **kwargs,
        )

    biased = [case("a", "full", False), case("b", "none", True)]
    nominal = [
        {
            **biased[0],
            "case_id": "c",
            "bias": 0.0,
            "nominal_primary": True,
            "nominal_success": True,
            "nominal_score": 0.8,
        },
        {**biased[1], "case_id": "d", "bias": 0.0, "nominal_primary": False},
    ]
    write_json(
        out / "evaluation.json",
        {
            "task": "pendulum_recovery",
            "seed": 30,
            "split": "test",
            "scope": "smoke",
            "data_ids": {"original": "fixture"},
            "parent_signature": "example",
            "rollouts": biased + nominal,
            "matched_prefixes": [],
            "audits": [{"physical_available": True}, {"physical_available": False}],
        },
    )
    with tracking_options(mode="disabled"):
        log_saved_evaluation(out)
    m = _events(tmp_path / ".geometric-telemetry" / "eval")[1]
    assert m["evaluation_pass"] == 1
    assert m["eval/rollout_cases"] == 4 and m["eval/teacher_audit_available"] == 1
    assert m["eval/teacher_audit_attempts"] == 2 and m["eval/matched_prefixes"] == 0
    prefix = "eval/fm/original/demo/"
    assert m[prefix + "closed_loop/success_rate"] == 0.5
    assert m[prefix + "closed_loop/full_exposure_success_rate"] == 0
    assert m[prefix + "closed_loop/paired_full_exposure_count"] == 1
    assert m[prefix + "nominal/success_rate"] == m[prefix + "nominal/cases"] == 1
    assert m[prefix + "nominal/mean_task_score"] == 0.8
