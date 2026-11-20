"""Executable scientific integrity fixtures. Nothing produced here enters a study manifest."""

import json

import numpy as np
import pytest
import torch

from rechunk.data import Dataset, Episode, Normalizer
from rechunk.policies import generate_proposals, load_policy, train_policy
from rechunk.policies.network import flow_source
from rechunk.policies.records import (
    Anchors,
    NoAcceptedLabels,
    data_ids,
    file_digest,
    load_labels,
    make_batch,
)
from rechunk.policies.sampling import FrozenPolicy, build_chains
from rechunk.policies.training import resolved


class TinyData(Dataset):
    meta = {"source_kind": "original_demonstrations"}
    task = "single_route"
    dataset_hash, split_hash, norm_hash = "fixture-data", "fixture-split", "fixture-norm"
    split = {"train": [0, 1, 2], "validation": [3], "test": [4]}
    norm = Normalizer(
        dict(task=task, obs_mean=[0] * 4, obs_std=[1] * 4, action_mean=[0, 0], action_std=[1, 1])
    )

    def episode(self, e):
        rows = 12 + e
        x = np.arange(rows, dtype=np.float32)
        return Episode(
            np.stack((x / 10, e + x / 10, x / 20, -x / 10), -1), np.stack((x / 10, -x / 20), -1)
        )

    def require_train(self, e):
        if e not in self.split["train"]:
            raise ValueError("held-out fixture parent")


class Constant(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.calls = 0

    def forward(self, time, x, hist, cache, mask):
        self.calls += 1
        return torch.ones_like(x) * 0.3


def test_flow_source_and_fully_editable_suffix():
    ds = TinyData()
    cfg = resolved(dict(method="R", H=6, K=2, M=3))
    net = Constant()
    p = FrozenPolicy(net, ds, cfg, "cpu")
    noise = np.zeros((6, 2), np.float32)
    chunk = p.sample(np.zeros(13), np.full((4, 2), 0.1), noise)
    np.testing.assert_allclose(chunk[:4], 0.4, rtol=1e-6)
    np.testing.assert_allclose(chunk[4:], 0.3, rtol=1e-6)
    assert net.calls == 3
    fresh = torch.randn(3, 6, 2)
    assert torch.equal(flow_source(fresh, fresh * 2, torch.zeros(3, 6, 1), 0.1), fresh)
    anchors = Anchors.recorded(ds, [0], 2, 6, 2)
    bank, outputs = build_chains(p, anchors, 541, anchors.ids)
    assert outputs[(0, 0)]["source_cache"] == []
    for (e, t), saved in outputs.items():
        if t:
            np.testing.assert_array_equal(saved["source_cache"], outputs[(e, t - 2)]["chunk"][2:])
    assert not bank[0].any()
    for m in (2, 4, 8, 32):
        net.calls = 0
        dp = FrozenPolicy(net, ds, resolved(dict(method="DP", H=6, K=2)), "cpu")
        assert np.isfinite(dp.sample(np.zeros(13), None, noise, m)).all()
        assert net.calls == m


def write_fixture_labels(path, ds, episode=1, count=1):
    path.mkdir(parents=True, exist_ok=True)
    parents = dict(
        source_kind="model_generated_training_target",
        source_split="train",
        world_model_checkpoint_hash="test-fixture-world",
        proposal_checkpoint_hash="test-fixture-R",
        teacher_config_hash="test-fixture-config",
        **data_ids(ds),
    )
    row = dict(
        episode_id=episode,
        example_id="test-only",
        L=2,
        H=6,
        K=2,
        B=2,
        L_f=2,
        accepted=True,
        history=[0.1] * 10,
        history_mask=[1] * 3,
        t=2,
        q=4,
        cache=[[0.2, 0.3]] * 4,
        target=[[0.2, -0.1]] * 6,
        reference_target=[[0.25, -0.05]] * 6,
        **parents,
    )
    payload = path / "accepted.jsonl"
    payload.write_text(json.dumps(row) + "\n" if count else "")
    m = path / "manifest.json"
    m.write_text(
        json.dumps(dict(examples=payload.name, sha256=file_digest(payload), count=count, **parents))
    )
    return m


def test_shared_augmented_targets_and_provenance(tmp_path):
    torch.set_num_threads(1)
    ds = TinyData()
    cfg = resolved(dict(method="R+C", H=6, K=2, width=8, M=2, batch_size=4, steps=3, seed=7))
    genuine = write_fixture_labels(tmp_path / "synthetic_training", ds)
    labels = load_labels(genuine, ds, cfg)
    orig, syn = [1, 4, 6], [0]
    anchors = Anchors.recorded(ds, ds.split["train"], 2, 6, 2)
    bank = np.full((len(anchors.ids), 4, 2), 0.5, np.float32)
    fresh = make_batch(anchors, None, labels, orig, syn, {**cfg, "method": "F+C"})
    rev = make_batch(anchors, bank, labels, orig, syn, cfg)
    np.testing.assert_array_equal(fresh[0], rev[0])
    np.testing.assert_array_equal(fresh[3], rev[3])
    assert fresh[2].sum() == 0 and rev[2].sum() > 0
    assert np.array_equal(rev[1][-1, :4], labels["cache"][0])
    warm = train_policy(ds, {**cfg, "method": "W0"}, tmp_path / "warm")
    for method in ("R+C", "F+C", "R+E"):
        train_policy(
            ds, {**cfg, "method": method}, tmp_path / method, warm_start=warm, labels=genuine
        )

    def info(method):
        return json.loads((tmp_path / method / "manifest.json").read_text())

    assert (
        info("F+C")["sampling_trace"]
        == info("R+C")["sampling_trace"]
        == info("R+E")["sampling_trace"]
    )
    assert info("R+C")["original_targets"] == 9 and info("F+C")["synthetic_targets"] == 3
    for path, episode in [
        ("development_diagnostics", 1),
        ("final_policy_tests", 1),
        ("bad_episode", 4),
    ]:
        with pytest.raises(ValueError):
            load_labels(write_fixture_labels(tmp_path / path, ds, episode), ds, cfg)
    with pytest.raises(NoAcceptedLabels):
        load_labels(write_fixture_labels(tmp_path / "empty", ds, count=0), ds, cfg)


def test_resume_matches_optimizer_ema_sampling_and_cache(tmp_path):
    torch.set_num_threads(1)
    ds = TinyData()
    cfg = dict(H=6, K=2, M=2, steps=5, width=8, batch_size=4, seed=123, bank_refresh=3)
    warm = train_policy(ds, dict(**cfg, method="W0"), tmp_path / "warm")
    train_policy(ds, dict(**cfg, method="R"), tmp_path / "part", warm_start=warm, stop_after=2)
    with pytest.raises(ValueError):
        load_policy(tmp_path / "part" / "checkpoint.pt", ds)
    resumed = train_policy(
        ds, dict(**cfg, method="R"), tmp_path / "part", warm_start=warm, resume=True
    )
    direct = train_policy(ds, dict(**cfg, method="R"), tmp_path / "direct", warm_start=warm)
    a, b = (torch.load(p, weights_only=True) for p in (resumed, direct))
    for k in ("model", "ema"):
        assert all(torch.equal(v, b[k][name]) for name, v in a[k].items())
    assert torch.equal(a["bank"], b["bank"]) and a["sampling_trace"] == b["sampling_trace"]
    assert [x["ema_hash"] for x in a["bank_history"]] == [x["ema_hash"] for x in b["bank_history"]]
    assert a["stage_targets"] == 20 and a["step"] == b["step"] == a["scheduler"]["last_epoch"]
    for i, state in a["optimizer"]["state"].items():
        assert all(torch.equal(v, b["optimizer"]["state"][i][k]) for k, v in state.items())
    rows = generate_proposals(ds, resumed, [(1, 0), (1, 2)], seed=789)
    np.testing.assert_array_equal(rows[1]["source_cache"], rows[0]["chunk"][2:])
    assert rows[1]["proposal_checkpoint_hash"] == file_digest(resumed)
    with pytest.raises(ValueError):
        generate_proposals(ds, resumed, [(4, 0)], seed=0)


def test_heldout_imitation_uses_paired_noise_and_generation_trace():
    from rechunk.policies.diagnostics import generation_trace, evaluate_student, paired_contrasts

    ds = TinyData()
    p = FrozenPolicy(Constant(), ds, resolved(dict(method="R", H=6, K=2, M=2)), "cpu")
    row = dict(
        episode_id=3,
        t=2,
        example_id="case",
        history=[0.2] * 10,
        history_mask=[1] * 3,
        cache=[[0.3, 0.1]] * 4,
        final_commands=[[0.4, 0.3]] * 2,
        accepted=False,
    )
    result = evaluate_student(p, ds, [row], seed=52, actual_histories={"case": row["history"]})
    case = result["rows"][0]
    assert case["history_induced_command_rmse"] == 0.0
    gen = generation_trace(
        p, [*row["history"], *row["history_mask"]], row["cache"], case["evaluation_noise"]
    )
    assert len(gen["normalized_iterates"]) == 3 and gen["evaluations"] == 2
    np.testing.assert_array_equal(
        case["comparison"]["predicted_history"]["commands"], gen["projected_chunk"][:2]
    )
    pair = dict(task="single_route", H=6, K=2, M=2, disturbance=0, pipeline_seed=7, success=False)
    records = [
        dict(pair, method=m, seed=s, success=(s < (2 if m == "R" else 1)))
        for m in ("F", "R")
        for s in range(4)
    ]
    effect = next(
        r for r in paired_contrasts(records)["within_seed"] if r["contrast"] == "R minus F"
    )
    assert effect["shared_initializations"] == 4 and effect["success_difference"] == 0.25


def test_one_factor_suite_reuses_explicit_parents_and_checks_caps(tmp_path):
    from pathlib import Path
    from rechunk.artifacts import read
    from rechunk.policies.pilot_axes import make_suite, inherited_names
    from rechunk.planning import build

    source = Path("configs/experiments/policy_axes.yaml")
    path, suite = make_suite(source, tmp_path)
    assert path.exists() and len(suite["entries"]) == 8
    assert not suite["over_budget"] and suite["estimated"]["max_concurrent_jobs"] == 1
    by_name = {entry["name"]: read(tmp_path / entry["path"]) for entry in suite["entries"]}
    control = by_name["unchanged-target"]
    assert control["estimated"]["training_runs"] == 1
    assert "labels" in inherited_names(control["config"])
    assert "R+E" not in inherited_names(control["config"])
    assert set(control["jobs"][-2]["dependencies"]) >= {"pusht/s17/R+C", "pusht/s17/R+E"}
    low = by_name["two-evaluations"]
    assert low["config"]["condition"]["M"] == 2 and "R" not in inherited_names(low["config"])
    assert "labels" not in inherited_names(by_name["short-K"]["config"])
    assert by_name["short-K"]["config"]["condition"]["B"] == 2
    cap = {**control["config"]["caps"], "training_runs": 0}
    assert "training_runs" in build({**control["config"], "caps": cap})["over_budget"]


def test_final_student_rollout_references_validation_only_after_probe():
    from rechunk.policies.diagnostics import evaluate_student

    ds = TinyData()
    p = FrozenPolicy(Constant(), ds, resolved(dict(method="R", H=6, K=2, M=2)), "cpu")
    row = dict(
        episode_id=3,
        t=2,
        example_id="source-B-case",
        history=[0.2] * 10,
        history_mask=[1] * 3,
        cache=[[0.1, 0.3]] * 4,
        final_commands=[[0.4, 0.2]] * 2,
        source_split="validation",
        evaluation_source="B",
        physical_cohort="test",
        reference_split="validation",
        attempted_demo_episode=4,
        verified_rollout_seed=8051,
        probe_verified=True,
    )

    def final(r):
        return evaluate_student(p, ds, [r], seed=58, split="test", final_frozen=True)

    assert (
        final(row)["summary"]["predicted_history"]["by_source"]["B"]["cluster_unit"]
        == "physical reset"
    )
    with pytest.raises(ValueError):
        final(dict(row, probe_verified=False))
    with pytest.raises(ValueError):
        final(dict(row, evaluation_source="A"))
    with pytest.raises(ValueError):
        final(dict(row, episode_id=0))


def test_confirmation_requires_explicit_reset_pairing_before_seed_means():
    from types import SimpleNamespace
    from rechunk.reporting.confirmation import validate_cohort

    methods = ("F", "R", "F+C", "R+C", "DP")
    cfg = dict(
        condition=dict(H=16, K=4), evaluation_seed_base=90, rollout_cases=2, evaluation_M=[8]
    )
    job = dict(id="pusht/s3/evaluate", seed=3, task="pusht")
    run = SimpleNamespace(
        c=cfg,
        record=lambda name: dict(
            status="completed", outputs={"policy": {"sha256": name.rsplit("/", 1)[1]}}
        ),
    )
    entries = [
        dict(
            method=m,
            training_seed=3,
            seed=s,
            H=16,
            K=4,
            M=8,
            disturbance=d,
            success=False,
            status="completed",
            checkpoint_hash=m,
        )
        for m in methods
        for s in (90, 91)
        for d in (0, 10)
    ]
    validate_cohort(run, job, entries)
    # Equal marginal denominators alone would miss this duplicated ID.
    with pytest.raises(ValueError, match="incomplete or duplicate"):
        validate_cohort(run, job, [*entries[:-1], dict(entries[-1], seed=90)])
    with pytest.raises(ValueError, match="checkpoint"):
        validate_cohort(run, job, [*entries[:-1], dict(entries[-1], checkpoint_hash="other")])
