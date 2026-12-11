"""Small analytic fixtures for teacher clocks, full terminal coordinates, and policy provenance."""

import copy
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
import torch

from rechunk.artifacts import digest, write_json
from rechunk.data.core import Episode
from rechunk.geometric.data import Data, PUSHT, PushTNormalizer
from rechunk.geometric.protocol import checked, signed
from rechunk.policies.sampling import model_digest
from rechunk.single_trajectory import teacher
from rechunk.single_trajectory.policy import (
    _fit,
    fit_proposer,
    fit_students,
    load_student,
    original_windows,
)
from rechunk.single_trajectory.protocol import config_at
from rechunk.single_trajectory.teacher_audit import audit_case


class AnalyticMap(torch.nn.Module):
    checkpoint_hash = "analytic-test-only"

    def forward(self, h, u):
        # The same command affects pusher and block positions, with two distinct
        # response times. Both the previous pose and last issued action are constraints.
        cur = h[6:12]
        nxt = torch.cat([0.45 * cur[:2] + 0.55 * u, 0.7 * cur[2:4] + 0.30 * u, cur[4:]])
        return torch.cat([cur, nxt, u])


class Fixture(Data):
    task = "pusht"
    spec = PUSHT
    action_dim = 2
    obs_dim = 6
    ids = {"scope": "fixture"}
    demo_id = 1
    project = PUSHT.project
    demo_manifest = {"checksum": "test_only"}

    def __init__(self):
        self.norm = PushTNormalizer(
            dict(
                task="pusht",
                obs_mean=[250.0] * 4,
                obs_std=[30.0] * 4,
                action_mean=[250.0] * 2,
                action_std=[30.0] * 2,
            )
        )
        u = np.array([[250 + i % 4, 249 + i % 3] for i in range(33)], dtype=float)
        poses = [np.array([250.0, 250.0, 250.0, 250.0, 0.5])]
        for a in u:
            p = poses[-1]
            poses.append(np.r_[0.45 * p[:2] + 0.55 * a, 0.7 * p[2:4] + 0.3 * a, p[4]])
        self.ep = Episode(np.stack(poses), u)
        self.split = dict(train=[1, 2], validation=[3], test=[])

    def episode(self, i):
        if i not in sum(self.split.values(), []):
            raise ValueError("outside admitted data scope")
        return self.ep

    def policy_view(self):
        d = copy.copy(self)
        d.split = dict(train=[1], validation=[], test=[])
        return d


@pytest.fixture
def fixture():
    c = config_at(Path(__file__).parents[1] / "configs/single_trajectory/smoke.yaml")
    c.update(
        # This affine fixture has no collision geometry.
        contact_sensor="aggregate_callback",
        H=6,
        K=2,
        L_f=3,
        B_panel=[4, 6],
        policy_steps=3,
        policy_batch=4,
        policy_checkpoint_every=1,
        student_seeds=[17, 84],
    )
    pool = Fixture()
    return pool, pool.policy_view(), c


def query(pool, c, dt=0.2, t=2):
    K, H = c["K"], c["H"]
    ep = pool.episode(pool.demo_id)
    q = t + K
    applied = ep.actions[t : t + H].copy()
    applied[:K, 0] += dt
    return dict(
        id=str(t),
        episode_id=pool.demo_id,
        t=t,
        q=q,
        expert_prefix=ep.actions[t:q],
        history=pool.history(pool.demo_id, t),
        issued_chunk=applied,
        applied_prefix=applied[:K],
        prefix_deviation_px=np.full(K, abs(dt)),
    )


@pytest.mark.parametrize("B,Lf", [(4, 0), (6, 3)])
@pytest.mark.parametrize("method", ["continuation", "direct"])
def test_full_history_anchor_and_half_open_label(fixture, B, Lf, method):
    pool, _, c = fixture
    c["L_f"] = Lf
    row = query(pool, c)
    # This analytic support fixture isolates the solver/label contract.
    sup = SimpleNamespace(threshold=1.0, distance=lambda x: np.zeros(len(x)))
    r = teacher._attempt(pool, AnalyticMap().double().eval(), row, B, c, method, sup)
    assert r["accepted"], r["reasons"]
    assert r["solver"]["residual_inf"] <= r["tolerance"]
    assert r["solver"]["reference"]["hE"] == pytest.approx(pool.history(1, row["q"]))
    assert r["expert_target"] == pytest.approx(pool.history(1, row["q"] + B))
    assert r["predicted_query"][-2:] == pytest.approx(pool.norm.action(row["applied_prefix"][-1]))
    assert r["baseline_endpoint_l2"] > 100 * r["endpoint_l2"]
    assert r["label"]["target"].shape == (c["H"], 2)
    assert len(r["predicted_path"]) == 1 + max(c["H"], B + Lf)
    np.testing.assert_array_equal(
        r["label"]["target"][B:], pool.ep.actions[row["q"] + B : row["q"] + c["H"]]
    )
    # Independent linear recurrence, in native command coordinates. At each
    # terminal pose slot j, the prefix displacement decays as rho**j, while
    # the effect of a per-command edit has a truncated geometric impulse response.
    constraints, rhs = [], []
    for rho in (0.45, 0.7):
        source_offset = (1 - rho ** c["K"]) * np.array([0.2, 0.0])
        for j in (B - 1, B):
            response = np.zeros(B)
            response[:j] = (1 - rho) * rho ** np.arange(j - 1, -1, -1)
            constraints.append(response)
            rhs.append(-(rho**j) * source_offset)
    constraints.append(np.eye(B)[-1])
    rhs.append(np.zeros(2))
    min_native_edit = np.linalg.lstsq(np.stack(constraints), np.stack(rhs), rcond=1e-12)[0]
    solved = r["candidate_actions"] - pool.ep.actions[row["q"] : row["q"] + B]
    np.testing.assert_allclose(solved, min_native_edit, rtol=0, atol=2e-10)
    if method == "continuation":
        assert r["solver"]["final_tangent"]["compatible"]


def test_rejection_reasons_and_residual_metrics(fixture):
    pool, _, c = fixture
    model = AnalyticMap().double().eval()
    row = query(pool, c, dt=0)
    sup = SimpleNamespace(threshold=0.5, distance=lambda x: np.ones(len(x)))
    r = teacher._attempt(pool, model, row, 4, c, "direct", sup)
    assert not r["accepted"] and r["label"] is None
    assert {"already_adequate", "inadmissible", "prefix_or_expert_support_domain"} <= set(
        r["reasons"]
    )
    bad = copy.deepcopy(row)
    bad["q"] += 1
    with pytest.raises(ValueError, match="clock"):
        teacher._attempt(pool, model, bad, 4, c, "direct", sup)


def test_one_demo_policy_resume_unchanged_control_and_budget(fixture, tmp_path, monkeypatch):
    torch.set_num_threads(1)
    pool, demo, c = fixture
    H = c["H"]
    h, y = original_windows(pool, demo, H)
    assert h.shape == (len(pool.ep.actions) - H + 1, 17)
    assert h[0, -3:].tolist() == [0, 1, 0] and np.all(h[1:, -3:] == 1)
    assert y[-1] == pytest.approx(demo.norm.action(pool.ep.actions[-H:]))
    with pytest.raises(ValueError):
        original_windows(pool, pool, H)
    raw = tmp_path / "interrupted"
    _fit(pool, demo, c, 17, raw, "cpu", "fm_single_demo", [], None, False, stop_after=1)
    resumed = _fit(pool, demo, c, 17, raw, "cpu", "fm_single_demo", [], None, False)
    proposer = fit_proposer(tmp_path, pool, demo, c)
    assert model_digest(load_student(pool, demo, resumed).net) == model_digest(
        load_student(pool, demo, proposer).net
    )
    cand = checked(teacher.candidate_bank(tmp_path, pool, demo, c, pilot=True, diagnostic=True))
    for row in cand["rows"]:
        raw, issued = load_student(pool, demo, proposer).sample(row["history"], row["noise_seed"])
        np.testing.assert_array_equal(raw, row["intended_chunk"])
        np.testing.assert_array_equal(issued[: c["K"]], row["applied_prefix"])
    label = dict(
        id="same-query",
        episode_id=1,
        q=3,
        history=h[3, :14].tolist(),
        target=pool.ep.actions[3 : 3 + H].tolist(),
    )
    corrected = copy.deepcopy(label)
    corrected["target"][0][0] += 0.5
    second = {**corrected, "id": "direct-only"}
    banks = teacher._paired_datasets(
        pool.ep,
        {"continuation": {"labels": [corrected]}, "direct": {"labels": [corrected, second]}},
        H,
    )
    assert banks["fm_single_demo_unchanged"] == [label]
    assert (
        banks["fm_single_demo_direct_common"] == [corrected]
        and len(banks["fm_single_demo_direct"]) == 2
    )

    # Positive training pipeline under explicit diagnostic supervision. This fixture has
    # no physical model or readiness evidence and is never admitted to a production bank.
    def diagnostic_fixture(*args):
        assert args[-1] is True
        return signed(dict(diagnostic=True, datasets=banks))

    monkeypatch.setattr(teacher, "validate_label_bank", diagnostic_fixture)
    registry = checked(fit_students(tmp_path, pool, demo, c, diagnostic=True))
    assert len(registry["conditions"]) == len(c["student_seeds"]) * 7
    comparison = [r for r in registry["conditions"] if r["seed"] == 17]
    assert len({r["initialization_hash"] for r in comparison}) == 1
    assert all(
        r["synthetic_presentations"] == 3 and r["original_presentations"] == 9
        for r in comparison
        if r["labels"]
    )
    m = checked(proposer.parent / "manifest.json")
    m["identity"]["episode_id"] = 2
    write_json(proposer.parent / "manifest.json", signed(m))
    with pytest.raises(ValueError):
        load_student(pool, demo, proposer)


def analytic_branches(pool):
    restored = []

    class Native:
        def __init__(self, t):
            self.state = pool.ep.obs[t].copy()
            self.steps = t
            self.done = False
            self.sim = SimpleNamespace(n_contact_points=0)

        def diagnostic_velocity(self):
            return self.state[:2] - self.state[2:4]

        def step(self, a):
            p = self.state
            self.state = np.r_[0.45 * p[:2] + 0.55 * a, 0.7 * p[2:4] + 0.3 * a, p[4]]
            self.steps += 1
            return self.state.copy(), 0.0, False, dict(issued_action=a.copy(), coverage=0.0)

        def close(self):
            pass

    def restore(e, t):
        restored.append((e, t))
        return Native(t)

    pool.restore = restore
    return restored


def test_independent_physical_audit_query_error_and_reference(fixture):
    pool, _, c = fixture
    r = query(pool, c, t=3)
    restored = analytic_branches(pool)
    out = teacher._attempt(
        pool,
        AnalyticMap().double().eval(),
        r,
        4,
        c,
        "direct",
        SimpleNamespace(threshold=1, distance=lambda x: np.zeros(len(x))),
    )
    assert out["accepted"]
    audit = audit_case(pool, r, out, c)
    assert (
        restored == [(1, 3)] * 3 and audit["status"] == "compared" and audit["deployment_relevant"]
    )
    assert audit["query_error"]["full_normalized_l2"] < 1e-12
    assert audit["branches"]["corrected"]["physical_errors"]["4"]["full_normalized_l2"] < 1e-12
    assert not audit["physical_useful"]  # a subpixel correction misses the declared block benefit
    expected = digest([pool.ep.obs[3], pool.ep.obs[3, :2] - pool.ep.obs[3, 2:4], 3])
    assert audit["branches"]["expert"]["start_hash"] == expected


def test_incompatible_terminal_previous_pose_and_command(fixture):
    pool, _, c = fixture
    row = query(pool, c)
    sup = SimpleNamespace(threshold=1.0, distance=lambda x: np.zeros(len(x)))
    r = teacher._attempt(pool, AnalyticMap().double().eval(), row, 1, c, "continuation", sup)
    assert r["solver"]["status"] == "incompatible_direction" and r["label"] is None
    assert r["solver"]["compatibility_residual"] > r["solver"]["compatibility_tolerance"]
    assert r["solver"]["work"]["source_jvps"] == 1


def test_last_issued_command_not_a_measured_successor(fixture, tmp_path):
    torch.set_num_threads(1)
    pool, demo, c = fixture
    extra = np.array([[400.0, 401.0]])
    demo.ep = Episode(demo.ep.obs, np.concatenate([demo.ep.actions, extra]))
    h, targets = original_windows(pool, demo, c["H"])
    assert len(h) == len(pool.ep.actions) + 2 - c["H"]
    np.testing.assert_allclose(demo.norm.decode_action(targets[-1, -1]), extra[0], rtol=1e-6)
    c.update(pilot_candidates=len(demo.ep.actions))
    bank = checked(teacher.candidate_bank(tmp_path, pool, demo, c, pilot=True, diagnostic=True))
    end = max(r["q"] for r in bank["rows"]) + max(c["H"], max(c["B_panel"]) + c["L_f"])
    assert end == len(demo.ep.obs) - 1


def test_signed_full_bank_lineage_and_production_denial(fixture, tmp_path, monkeypatch):
    # Positive labels from an exactly known analytic transition test fixture.
    # This gate stub denies production; the full run below remains diagnostic.
    import rechunk.single_trajectory.model as models
    from rechunk.single_trajectory.report_teacher import render_teacher_report

    pool, demo, c = fixture
    c.update(
        B_panel=[4],
        pilot_candidates=2,
        train_candidates=2,
        teacher_audit_cases=2,
        policy_steps=1,
        student_seeds=[17],
        policy_checkpoint_every=1,
    )
    pool.norm.record.update(action_std=[0.2] * 2, obs_std=[0.2] * 4)
    torch.set_num_threads(1)
    analytic_branches(pool)
    sup = SimpleNamespace(
        threshold=1.0, distance=lambda x: np.zeros(len(x)), record={"source": "analytic_fixture"}
    )
    monkeypatch.setattr(teacher, "Support", lambda pool, c: sup)
    monkeypatch.setattr(models, "load_teacher", lambda *a: AnalyticMap().double().eval())

    def denied(run, pool, c, B, diagnostic):
        if not diagnostic:
            raise PermissionError("test fixture cannot authorize production")
        return Path("fixture-only"), {"checksum": "explicit-analytic-fixture"}

    monkeypatch.setattr(teacher, "_gate", denied)
    for diagnostic in (True, False):
        teacher.candidate_bank(tmp_path, pool, demo, c, pilot=True, diagnostic=diagnostic)
        s = checked(teacher.teacher_pilot(tmp_path, pool, demo, c, diagnostic=diagnostic))
        if not diagnostic:
            assert s["selected_B"] is None
            with pytest.raises(PermissionError):
                teacher.generate_labels(tmp_path, pool, demo, c)
            continue
        assert s["status"] == "diagnostic_fallback_unvalidated"
        teacher.candidate_bank(tmp_path, pool, demo, c, pilot=False, diagnostic=True)
        path = teacher.generate_labels(tmp_path, pool, demo, c, diagnostic=True)
        lab = checked(path)
        assert all(len(v) == 2 for v in lab["datasets"].values())
        index = checked(fit_students(tmp_path, pool, demo, c, diagnostic=True))
        assert all(v["status"] == "completed" for v in index["conditions"])
        rendered = render_teacher_report(tmp_path, diagnostic=True)
        assert (rendered / "physical_example.png").stat().st_size > 10000
        # Editing and re-signing a label file cannot bypass provenance checks.
        lab["datasets"]["fm_single_demo_unchanged"][0]["target"][0][0] += 0.01
        write_json(path, signed(lab))
        with pytest.raises(ValueError, match="paired|pairwise"):
            teacher.validate_label_bank(tmp_path, pool, demo, c, True)


def test_physical_branch_observes_preceding_tick_and_wall_separately(fixture, monkeypatch):
    from rechunk.single_trajectory import collision_audit, teacher_audit

    pool, _, c = fixture
    r = query(pool, c, t=3)
    restored = analytic_branches(pool)
    closed = []

    class AlternatingContacts:
        def __init__(self, env):
            self.env = env
            self.touch = self.wall = False

        def step(self, command):
            out = self.env.step(command)
            self.wall = self.env.steps % 2 == 1
            self.touch = not self.wall
            return out

        def close(self):
            closed.append(True)

    monkeypatch.setattr(collision_audit, "ObjectContacts", AlternatingContacts)
    tail = pool.ep.actions[5:7]
    b = teacher_audit._branch(pool, r, r["applied_prefix"], tail, object_contacts=True)
    assert restored == [(1, 2)] and closed == [True]
    assert b["native_steps"] == 7 and len(b["obs"]) == 5
    assert b["contact_sensor"] == "pusher_T"
    assert b["contact"] == [False, True, False, True, False]
    assert b["wall_contact"] == [True, False, True, False, True]
    legacy = teacher_audit._branch(pool, r, r["applied_prefix"], tail, object_contacts=False)
    assert restored[-1] == (1, 3)
    assert legacy["contact_sensor"] == "aggregate_callback" and legacy["wall_contact"] is None
    np.testing.assert_array_equal(legacy["obs"], b["obs"])
