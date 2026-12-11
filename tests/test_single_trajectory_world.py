"""Analytic controller, causal clocks, native JVP scaling, sparse gates and exact resume."""

from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from rechunk.data.core import Episode, Normalizer
from rechunk.environments.pusht import PushT
from rechunk.geometric.data import PUSHT
from rechunk.single_trajectory.data import Pool
from rechunk.single_trajectory.model import (
    Windows,
    load_teacher,
    make_map,
    rollout,
    train_models,
    wm_settings,
)
from rechunk.single_trajectory.protocol import PROFILES, config_at
from rechunk.single_trajectory.readiness import gate_settings, grade_variant, weights
from rechunk.single_trajectory.wm_evaluation import (
    action_response,
    implementation_check,
    native_errors,
    required_horizons,
)


def data_spec():
    return {
        "task": "pusht",
        "obs_dim": 6,
        "spec": PUSHT,
        "action_dim": 2,
        "norm": Normalizer(
            {
                "task": "pusht",
                "obs_mean": [177.0, 122.0, 160.0, 234.0],
                "obs_std": [62.0, 41.0, 78.0, 89.0],
                "action_mean": [251.0, 197.0],
                "action_std": [88.0, 45.0],
            }
        ),
    }


def native_episode():
    # Physical branch originates at seed reset with causal past. No pose-only resets.
    env = PushT(139)
    try:
        pos = env.state[:2].copy()
        actions = pos + np.array(
            [
                [11.0, -2.0],
                [-5.0, -12.0],
                [1.0, 8.0],
                [20.0, 0.0],
                [-3.0, 2.0],
                [0.0, 0.0],
            ]
        )
        obs = [env.state.copy()]
        for u in actions:
            obs.append(env.step(u)[0])
        return np.stack(obs), actions
    finally:
        env.close()


def test_native_controller_and_differentiable_shift():
    spec = SimpleNamespace(**data_spec())
    obs, actions = native_episode()
    h = torch.tensor(
        np.r_[
            spec.norm.obs(obs[0]), spec.norm.obs(obs[1]), spec.norm.action(actions[0])
        ]
    )
    a = torch.tensor(spec.norm.action(actions[1:]))
    m = make_map(spec, "kinematic", 8).double().eval().requires_grad_(False)
    tr = rollout(m, h, a)
    native = spec.norm.decode_obs(tr[:, 6:12]).detach().numpy()
    np.testing.assert_allclose(native[:, :2], obs[2:, :2], atol=2e-8, rtol=0)
    torch.testing.assert_close(tr[0, :6], h[6:12])
    torch.testing.assert_close(tr[1:, :6], tr[:-1, 6:12])
    torch.testing.assert_close(tr[:, 12:], a)
    torch.testing.assert_close(
        tr[:, 10:12].norm(dim=-1), torch.ones(len(a), dtype=a.dtype)
    )
    row = {
        "id": "free",
        "previous_obs": obs[0],
        "previous_action": actions[0],
        "obs": obs[1:],
        "actions": actions[1:],
    }
    assert implementation_check(spec, m, [row], 45)["passed"]
    assert native_errors([0, 0, 0, 0, np.pi - 1e-4], [0, 0, 0, 0, -np.pi + 1e-4])[
        -1
    ] == pytest.approx(np.rad2deg(2e-4))


def test_action_response_normalized_against_analytic_physical_map():
    spec = SimpleNamespace(**data_spec())

    # Plant p_next=p+0.2*(u-p); block follows p with diagonal gain, angle changes in radians.
    # This independent native function includes the unambiguous terminal action and both poses.
    def native(o, u):
        delta = u - o[:2]
        return np.r_[
            o[:2] + 0.2 * delta, o[2:4] + [0.4, -0.3] * delta, o[4] + 0.01 * sum(delta)
        ]

    def model(h, a):
        o = spec.norm.decode_obs(h[6:12])
        u = spec.norm.decode_action(a)
        delta = u - o[:2]
        nxt = torch.cat(
            [
                o[:2] + 0.2 * delta,
                o[2:4] + delta * h.new_tensor([0.4, -0.3]),
                o[4:] + 0.01 * delta.sum(),
            ]
        )
        return torch.cat([h[6:12], spec.norm.obs(nxt), a])

    a = np.array([[280.0, 220.0], [271.0, 221.0], [278.0, 233.0]])
    d = np.array([[1.0, 0.0], [0.0, 0.5], [-0.3, -0.6]])
    o = np.array([279.0, 209.0, 230.0, 189.0, np.pi - 0.01])

    def scene(u):
        s = [o]
        for x in u:
            s.append(native(s[-1], x))
        s = np.stack(s)
        s[:, 4] = (s[:, 4] + np.pi) % (2 * np.pi) - np.pi
        return s

    eps = 0.6
    row = {
        "id": "analytic",
        "group": "g",
        "episode_id": 0,
        "t": 3,
        "B": 3,
        "kind": "action",
        "epsilon": eps,
        "previous_obs": o,
        "previous_action": a[0],
        "obs": scene(a),
        "plus": scene(a + eps * d),
        "minus": scene(a - eps * d),
        "direction": d,
        "actions": a,
        "contacts": [1] * 4,
        "contacts_plus": [1] * 4,
        "contacts_minus": [1] * 4,
    }
    cfg = config_at(PROFILES / "smoke.yaml")
    res = action_response(spec, model, row, gate_settings(cfg))
    for component in ("translation", "rotation", "block", "last_command"):
        assert res["metrics"][component]["cosine"] == pytest.approx(1.0, abs=1e-10)
        assert res["metrics"][component]["relative_error"] < 1e-10
    assert res["regime"] == "sustained"
    r = action_response(
        spec, model, dict(row, contacts_plus=[1, 0, 1, 1]), gate_settings(cfg)
    )
    assert r["regime"] == "switch"
    np.testing.assert_allclose(r["finite_errors_plus"], 0, atol=1e-10)


def test_scoped_readiness_and_sparse_hard_cohorts():
    cfg = config_at(PROFILES / "smoke.yaml")
    cfg["gate"].update(min_origins=1, min_groups=1)
    cfg["domain"].update(prefix_magnitudes_px=[5], interpolation_fractions=[0.5])
    cfg["gate"]["sensitivity_epsilons"] = [25]
    bs = [4, 16]
    cohorts = ["free", "sustained", "rotation", "onset", "separation", "recontact"]
    scores = []
    for h in sorted({h for b in bs for h in required_horizons(cfg, b)}):
        for d in (
            "recorded",
            "perturbed",
            "query",
            "interpolation",
            "contact_balanced",
        ):
            for cohort in cohorts:
                scores.append(
                    {
                        "model": "v",
                        "distribution": d,
                        "horizon": h,
                        "cohorts": [cohort],
                        "group": cohort,
                        "episode_id": 0,
                        "t": 1,
                        "prefix_scale": 0.5,
                        "magnitude": 5,
                        "end": [0, 0, 20] if h == 28 else [0] * 3,
                    }
                )
    records = []
    for b in bs:
        for kind, origin in (
            ("action", "recorded"),
            ("action", "perturbed_query"),
            ("prefix", "recorded"),
        ):
            for regime in ("sustained", "switch"):
                records.append(
                    {
                        "B": b,
                        "kind": kind,
                        "origin_kind": origin,
                        "epsilon": 25,
                        "regime": regime,
                        "episode_id": 0,
                        "t": 1,
                        "group": "a",
                        "metrics": {
                            k: {"near_zero": False, "relative_error": 0, "cosine": 1}
                            for k in ("block", "rotation", "translation")
                        },
                        "finite_errors_plus": [0] * 3,
                        "finite_errors_minus": [0] * 3,
                    }
                )
    ev = {
        "scores": scores,
        "responses": {"v": records},
        "implementation": {"v": {"passed": True}},
    }
    assert grade_variant(ev, cfg, "v", 4)["status"] == "passed"
    assert grade_variant(ev, cfg, "v", 16)["status"] == "failed"
    assert required_horizons(cfg, 4) == [1, 4, 8, 16, 20]
    assert 20 in required_horizons(cfg, 16) and 28 in required_horizons(cfg, 16)
    ev["scores"] = [r for r in scores if "recontact" not in r["cohorts"]]
    result = grade_variant(ev, cfg, "v", 4)
    assert result["checks"]["cohort/recontact/h20"]["status"] == "insufficient_evidence"
    assert result["status"] == "insufficient_evidence"
    r = [{"group": "a", "episode_id": 1, "t": 2}] * 10 + [
        {"group": "b", "episode_id": 2, "t": 1}
    ]
    w, no, ng = weights(r)
    assert no == ng == 2 and sum(w[:10]) == pytest.approx(0.5)


class MemoryPool(Pool):
    def __init__(self):
        for k, v in data_spec().items():
            setattr(self, k, v)
        self.split = {"train": [0, 1], "validation": [2], "test": [3]}
        self.ids = {
            "dataset_hash": "dummy-measured",
            "split_hash": "dummy-split",
            "normalizer_hash": "dummy-norm",
        }
        self.eps = []
        rng = np.random.default_rng(42)
        for e in range(4):
            self.eps.append(
                Episode(rng.normal(size=(38, 5)) + e, rng.normal(size=(37, 2)))
            )

    def episode(self, e):
        return self.eps[e]

    def metadata(self, e):
        return {"family": str(e)}


def test_training_resume_and_reject_wrong_normalizer(tmp_path, monkeypatch):
    cfg = config_at(PROFILES / "smoke.yaml")
    cfg["wm"].update(steps=4, batch=4, validation_cases=2, validation_every=2)
    d = MemoryPool()
    parameters = wm_settings(cfg)
    w = Windows(d, "train", parameters)
    # Last admissible row from the first stored episode uses its terminal observation at 37.
    i = w.starts[28][8]
    _h, a, o = w.get([i], 28, "cpu")
    np.testing.assert_allclose(
        a[0, -1], d.norm.action(d.episode(int(w.groups[0])).actions[-1]), rtol=1e-6
    )
    np.testing.assert_allclose(
        o[0, -1], d.norm.obs(d.episode(int(w.groups[0])).obs[-1]), rtol=1e-6
    )
    monkeypatch.setattr(
        "rechunk.single_trajectory.wm_report.training_preview", lambda *a: None
    )
    monkeypatch.setenv("WANDB_MODE", "disabled")
    a, b = tmp_path / "a", tmp_path / "b"
    assert all(train_models(d, a, cfg).values())
    assert not any(train_models(d, b, cfg, stop_after=1).values())
    assert all(train_models(d, b, cfg).values())
    for name in parameters["widths"]:
        x = torch.load(a / name / "last.pt", weights_only=True)
        y = torch.load(b / name / "last.pt", weights_only=True)
        for k, v in x["model"].items():
            torch.testing.assert_close(v, y["model"][k], atol=0, rtol=0)
        assert x["best_at"] == y["best_at"] and x["best"] == y["best"]
    m = load_teacher(d, b / "kinematic/selected.pt")
    assert all(not w.requires_grad for w in m.parameters())
    bad = deepcopy(d)
    bad.ids["split_hash"] = "other"
    with pytest.raises(ValueError):
        load_teacher(bad, b / "kinematic/selected.pt")


def test_one_step_caps_apply_jointly_to_each_native_case():
    from rechunk.single_trajectory.readiness import _forecast

    cfg = config_at(PROFILES / "smoke.yaml")
    gate = gate_settings(cfg)
    # Each margin has 4% misses, on disjoint families. Only 88% meet all three caps.
    rows = []
    for i in range(100):
        end = [0.0, 0.0, 0.0]
        if i < 12:
            end[i // 4] = 100.0
        rows.append({"episode_id": i, "group": str(i), "t": 1, "end": end})
    result = _forecast(rows, gate["one_step_caps"], 0.95, gate, one_step=True)
    assert result["p95"] == [0.0, 0.0, 0.0]
    assert result["joint_rate"] == pytest.approx(0.88)
    assert result["status"] == "failed"


def test_object_contact_protocol_cannot_grade_an_aggregate_or_detached_bank(tmp_path):
    from rechunk.single_trajectory.protocol import immutable
    from rechunk.single_trajectory.wm_evaluation import verified_bank

    pool = MemoryPool()
    cfg = config_at(PROFILES / "smoke.yaml")
    raw = tmp_path / "development.json"
    immutable(raw, {"data_ids": pool.ids})
    with pytest.raises(ValueError, match="object-contact-verified"):
        verified_bank(pool, raw, cfg)
    detached = tmp_path / "object_development.json"
    immutable(detached, {"data_ids": pool.ids, "contact_audit_checksum": "invented"})
    with pytest.raises(FileNotFoundError):
        verified_bank(pool, detached, cfg)
    legacy = {k: v for k, v in cfg.items() if k != "contact_sensor"}
    with pytest.raises(ValueError, match="matching"):
        verified_bank(pool, detached, legacy)
