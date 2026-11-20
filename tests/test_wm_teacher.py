"""Tests of scientific failure modes in synthetic target construction."""

import copy
import json

import numpy as np
import pytest
import torch
from rechunk.data import history, prepare_toy, project
from rechunk.models import diagnostic_model, forecast, load_predictor, train
from rechunk.models.dynamics import StateMLP, rotate_pair
from rechunk.models.training import Windows, lineage
from rechunk.models.visual import VisualPredictor, sigreg
from rechunk.teachers import JointSupport, build_candidate, build_labels, calibrate, teacher_config
from rechunk.teachers.optimization import Objective, feasible_project, feasibility


@pytest.fixture(scope="module")
def ds(tmp_path_factory):
    return prepare_toy(tmp_path_factory.mktemp("teacher-demos"))


def test_gradients_full_history_and_follow_through(ds):
    ep = ds.episode(ds.split["train"][0])
    model = StateMLP(ds.task, 3, 12).double().eval().requires_grad_(False)
    weights = copy.deepcopy(model.state_dict())
    cnf = teacher_config(ds, {"L": 3, "B": 2, "L_f": 2, "lambda_u": 0.15})
    q = 12
    h = torch.from_numpy(history(ep, q, 3, ds.norm)[0][None]).double()
    h[:, :4] += 0.05
    start = model.start(h)
    ref = torch.tensor(ep.actions[q : q + 2].copy()[None], dtype=torch.float64)
    fixed = torch.tensor(ep.actions[q + 2 : q + 4].copy()[None], dtype=torch.float64)
    tar_h = torch.tensor(history(ep, q + 2, 3, ds.norm)[0], dtype=torch.float64)[None]
    tar_y = torch.tensor(ds.norm.obs(ep.obs[q + 3 : q + 5]), dtype=torch.float64)[None]
    objective = Objective(ds, model, start, ref, fixed, tar_h, tar_y, cnf)
    u = (ref + 0.13).requires_grad_()
    components, traj = objective(u, True)
    torch.testing.assert_close(traj[1].h[:, -2:], ds.norm.action(u[:, 1]))
    for key in ("J", "terminal", "follow"):
        grad = torch.autograd.grad(components[key].sum(), u, retain_graph=True)[0]
        assert grad.abs().max() > 1e-7
        for i, j in ((0, 0), (1, 0), (1, 1)):
            dx = torch.zeros_like(u)
            dx[:, i, j] = 1e-5
            fd = (objective(u + dx)[key] - objective(u - dx)[key]) / 2e-5
            torch.testing.assert_close(grad[:, i, j], fd, rtol=1e-4, atol=1e-7)
    assert all(torch.equal(weights[k], v) for k, v in model.state_dict().items())
    assert all(p.grad is None for p in model.parameters())


def test_projected_box_corner_and_ball_constraints():
    rnd = torch.Generator().manual_seed(92)
    for task, r in (("pusht", 25.0), ("single_route", 0.6)):
        ref = (
            torch.tensor([[[500.0, 500.0], [1.0, 1.0]]])
            if task == "pusht"
            else torch.tensor([[[2.5, 0.0], [0.0, -2.5]]])
        )
        raw = torch.randn(30, 2, 2, generator=rnd) * 30 + ref
        candidates = feasible_project(task, raw, ref, r)
        native, edit = feasibility(task, candidates, ref, r)
        assert native >= -2e-5 and edit >= -2e-5
    ref = torch.zeros(1, 1, 2)
    bad = ref + 20
    assert feasibility("pusht", bad, ref, 25)[1] < 0
    repaired = feasible_project("pusht", bad, ref, 25)
    assert repaired.norm().item() == pytest.approx(25, abs=3e-6)


def test_cache_timestamps_solver_and_provenance(ds, tmp_path):
    i = ds.split["train"][0]
    t = 8
    ep = ds.episode(i)
    cfg = {
        "iterations": 3,
        "restarts": 2,
        "B": 2,
        "H": 8,
        "L": 2,
        "K": 4,
        "L_f": 2,
        "population": 8,
    }
    model = diagnostic_model(ds, "exact", 2).eval()
    chunk = project(ds.task, ep.actions[t : t + 8] + np.array([0.1, 0.03]))
    for method in ("adam", "cem"):
        settings = {**cfg, "optimizer": method}
        cal = calibrate(ds, settings, tmp_path / method)
        row = build_candidate(ds, i, t, chunk, model, cal, settings, 19)
        q = t + 4
        b = 2
        assert row["evaluation_only"]
        np.testing.assert_allclose(row["reference_history"], history(ep, q + b, 2, ds.norm)[0])
        np.testing.assert_allclose(row["target"][b:], ep.actions[q + b : q + 8])
        np.testing.assert_allclose(row["reference_follow_observations"][0], ep.obs[q + b + 1])
        np.testing.assert_allclose(row["cache"], chunk[4:], atol=1e-6)
        traj = forecast(ds, model, history(ep, t, 2, ds.norm)[0], chunk[:4])
        np.testing.assert_allclose(row["history"], traj["history"][-1], atol=1e-6)
        assert len(row["support"]["kth"]) == 8
        assert row["objectives"]["final"]["J"] <= row["objectives"]["initial"]["J"] + 1e-7
        np.testing.assert_allclose(row["objectives"]["final"]["J"], row["solver"]["return_J"])
        with pytest.raises(ValueError, match="fitted frozen"):
            build_labels(ds, [], model, cal, settings, tmp_path / "forbidden")
    with pytest.raises(ValueError):
        build_candidate(ds, i, len(ep.obs) - 3, chunk, model, cal, settings, 3)


def test_support_sampling_rejects_holdout_parents(ds, tmp_path, monkeypatch):
    idx = JointSupport(ds, 2, 5)
    before = idx.tree.data.copy()
    old = ds.episode

    def poison(e):
        if e in ds.split["validation"] + ds.split["test"]:
            raise AssertionError("held-out data read during index build")
        return old(e)

    monkeypatch.setattr(ds, "episode", poison)
    np.testing.assert_array_equal(JointSupport(ds, 2, 5).tree.data, before)
    with pytest.raises(ValueError, match="outside"):
        Windows(ds, ds.split["validation"], 2, 1, fitting=True)


def test_short_real_fit_and_invalid_synthetic_parents(ds, tmp_path, monkeypatch):
    # A real fitted predictor and optimizer state are used to test training boundaries.
    from rechunk.environments.toy import Toy

    def forbidden(*args, **kwargs):
        raise AssertionError("simulation during fit/label generation")

    monkeypatch.setattr(Toy, "step", forbidden)
    cfg = {"width": 8, "steps": 2, "batch_size": 6, "val_cases": 3, "rollout": 2, "seed": 77}
    m = load_predictor(train(ds, cfg, tmp_path / "fit"))
    t = 4
    i = ds.split["train"][0]
    ep = ds.episode(i)
    settings = {"H": 8, "iterations": 1, "restarts": 1}
    cal = calibrate(ds, settings, tmp_path / "cal")
    proposal = {
        **lineage(ds),
        "source_kind": "frozen_policy_proposal",
        "method": "R",
        "L": 2,
        "H": 8,
        "K": 4,
        "proposal_checkpoint_hash": "fixture-R",
        "source_split": "train",
        "episode_id": i,
        "t": t,
        "proposal_seed": 12,
        "chain_seed": 12,
        "source_cache": ep.actions[t : t + 4].tolist(),
        "chunk": ep.actions[t : t + 8].tolist(),
    }
    for override in (
        {"episode_id": ds.split["validation"][0]},
        {"source_kind": "simulator_audit"},
        {"source_split": "validation"},
        {"normalizer_hash": "other"},
    ):
        with pytest.raises(ValueError):
            build_labels(ds, [{**proposal, **override}], m, cal, settings, tmp_path / "bad")
    p = build_labels(ds, [proposal], m, cal, settings, tmp_path / "labels")
    record = json.loads(p.read_text())
    assert record["attempts"] == 1 and record["count"] in (0, 1)
    assert (
        json.loads((p.parent / "attempts.jsonl").read_text())["world_model_checkpoint_hash"]
        == m.checkpoint_hash
    )


def test_visual_latent_recursion_and_unit_circle():
    torch.manual_seed(43)
    model = VisualPredictor("pusht", 2, 16, 12, "lewm").eval().requires_grad_(False)
    images = np.zeros((1, 2, 96, 96, 3), np.uint8)
    h = torch.zeros((1, 14))
    c = model.start(h, images)
    a = torch.tensor([[0.3, -0.2]], requires_grad=True)
    c1 = model.advance(c, a)
    c2 = model.advance(c1, a)
    torch.testing.assert_close(c2.z[:, 0], c1.z[:, 1])
    state = model.current(c2.h)
    assert state[0, -2:].norm().item() == pytest.approx(1.0, abs=1e-6)
    assert torch.autograd.grad(state[:, :2].sum(), a)[0].norm() > 0
    with pytest.raises(ValueError):
        model.start(h, None)
    pair = rotate_pair(torch.tensor([[1e-6, -1.0]]), torch.tensor([2e-6]))
    assert pair.norm().item() == pytest.approx(1.0, abs=1e-6) and pair[0, 0] < 0
    torch.manual_seed(42)
    good = sigreg(torch.randn(256, 2, 16), 64)
    bad = sigreg(torch.zeros(256, 2, 16), 64)
    assert bad > 5 * good


def test_nonfinite_model_preserves_rejected_attempt_and_physical_controls(ds, tmp_path):
    from rechunk.evaluation.audit import Branch, audit_case
    from rechunk.evaluation.local import local_forecasts
    from rechunk.environments import verify_branch, verified_demo_env

    class NonfiniteMLP(StateMLP):
        def next_obs(self, ctx, a):
            obs, z = super().next_obs(ctx, a)
            return obs * float("nan"), z

    model = NonfiniteMLP(ds.task, 2, 8).eval().requires_grad_(False)
    model.lineage = lineage(ds)
    model.checkpoint_hash = "nonfinite-test-fixture"
    settings = teacher_config(
        ds, {"H": 8, "K": 2, "B": 2, "L_f": 2, "restarts": 1, "iterations": 2, "M": 2}
    )
    cal = calibrate(ds, settings, tmp_path / "cal", model)
    train_e = ds.split["train"][0]
    t = 4
    ep = ds.episode(train_e)
    p = {
        **lineage(ds),
        "source_kind": "frozen_policy_proposal",
        "method": "R",
        "L": 2,
        "H": 8,
        "K": 2,
        "source_split": "train",
        "episode_id": train_e,
        "t": t,
        "proposal_seed": 5,
        "chain_seed": 6,
        "source_cache": ep.actions[t : t + 6].tolist(),
        "chunk": ep.actions[t : t + 8].tolist(),
        "proposal_checkpoint_hash": "fixture-frozen-R",
    }
    output = build_labels(ds, [p], model, cal, settings, tmp_path / "labels")
    labels = json.loads(output.read_text())
    assert (
        labels["count"] == 0
        and labels["attempts"] == 1
        and labels["overlapping_rejections"]["nonfinite_prefix"] == 1
    )
    failed = json.loads((output.parent / "attempts.jsonl").read_text())
    assert (
        failed["final_commands"] is None
        and failed["target"] is None
        and failed["predicted_gain"] is None
    )
    assert failed["accepted"] is False and failed["candidate_status"] == "unavailable"

    e = ds.split["validation"][0]
    ref = ds.episode(e)
    verification = verify_branch(ds, e, t)
    assert verification["source_a_verified"]
    b = Branch(
        lambda: verified_demo_env(ds, e, t, verification),
        ref.obs[: t + 1],
        ref.actions[:t],
        history(ref, t, 2, ds.norm)[0],
        ref.actions[t : t + 8],
        ref.actions[t : t + 6],
        e,
        t,
        t,
        "A",
        verification,
    )
    audit = audit_case(ds, b, model, cal, settings, 42, ())
    assert audit["status"] == "partial" and "corrected" in audit["missing_branches"]
    assert set(audit["branches"]) == {"unchanged", "exact"}
    base = audit["branches"]["unchanged"]
    assert base["executed_steps"] == 6 and base["metrics"]["G"] is not None
    assert base["predicted"] is None and base["forecast_status"] == "unavailable"
    assert audit["delta_actual"] is None and audit["delta_pred"] is None
    np.testing.assert_allclose(base["native"], ref.obs[t + 1 : t + 7], atol=1e-11)

    class Fresh:
        def sample(self, *args):
            return ref.actions[t : t + 8]

    local = local_forecasts(ds, b, model, (), cal, settings, 42, Fresh(), audit["candidate"])
    assert local["optimizer"]["status"] == "not-run"
    assert local["unchanged"]["native_steps"] == 6
    assert local["unchanged"]["support_actual"] is not None
    assert local["unchanged"]["predicted"] is None and local["unchanged"]["physical_errors"] is None


def test_nonfinite_gradient_preserves_unchanged_objective(ds, tmp_path):
    class UndefinedGradient(StateMLP):
        def next_obs(self, ctx, a):
            obs, z = super().next_obs(ctx, a)
            # sqrt at zero is finite-valued with an undefined derivative here.
            return obs + (a[:, :1] - a[:, :1]).sqrt(), z

    model = UndefinedGradient(ds.task, 2, 8).eval().requires_grad_(False)
    model.lineage = lineage(ds)
    model.checkpoint_hash = "undefined-gradient-fixture"
    e = ds.split["train"][0]
    t = 4
    cfg = {"H": 8, "K": 2, "B": 2, "L_f": 2, "iterations": 3, "restarts": 1}
    cal = calibrate(ds, cfg, tmp_path, model)
    row = build_candidate(ds, e, t, ds.episode(e).actions[t : t + 8], model, cal, cfg, 1)
    assert row["candidate_status"] == "unavailable" and not row["accepted"]
    assert row["failure_stage"] == "numerical_optimization_failure"
    assert row["objectives"]["initial"]["G"] is not None and row["objectives"]["final"] is None
    assert row["history"] is not None and row["unchanged_native"] is not None
    assert row["target"] is None and row["final_commands"] is None


def test_world_model_signal_resumes_identically(ds, tmp_path, monkeypatch):
    """A stopped autoregressive fit repeats neither supervision nor RNG draws."""
    import os
    import signal
    from rechunk.models import training

    cfg = dict(
        family="state",
        seed=21,
        width=12,
        steps=6,
        rollout=2,
        batch_size=7,
        val_every=2,
        val_cases=4,
        val_horizon=3,
        bootstrap=True,
        device="cpu",
    )
    train(ds, cfg, tmp_path / "direct")
    actual_validate = training.validate
    calls = 0

    def interrupt_on_second_validation(*args, **kwargs):
        nonlocal calls
        result = actual_validate(*args, **kwargs)
        calls += 1
        if calls == 2:
            os.kill(os.getpid(), signal.SIGUSR1)
        return result

    with monkeypatch.context() as patch:
        patch.setattr(training, "validate", interrupt_on_second_validation)
        with pytest.raises(SystemExit, match="optimizer boundary"):
            train(ds, cfg, tmp_path / "resumed")
    interrupted = torch.load(tmp_path / "resumed/resume.pt", weights_only=False)
    assert interrupted["step"] == 2 and interrupted["targets"] == 14
    train(ds, cfg, tmp_path / "resumed")
    a, b = [
        torch.load(tmp_path / name / "resume.pt", weights_only=False)
        for name in ("resumed", "direct")
    ]
    for k in ("step", "targets", "selected_step", "best_score", "episode_sample", "rng", "curve"):
        assert a[k] == b[k]
    assert torch.equal(a["torch_rng"], b["torch_rng"])
    for k in a["model"]:
        torch.testing.assert_close(a["model"][k], b["model"][k], rtol=0, atol=0)
    for i, state in a["optimizer"]["state"].items():
        for k, value in state.items():
            torch.testing.assert_close(value, b["optimizer"]["state"][i][k], rtol=0, atol=0)
