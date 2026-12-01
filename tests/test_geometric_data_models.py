from pathlib import Path

import numpy as np
import pytest
import torch

from rechunk.artifacts import file_hash, read
from rechunk.geometric.data import pendulum_step, prepare
from rechunk.geometric.models import fit_model, load_model
from rechunk.geometric.oracle_regression import golden


@pytest.fixture
def pendulum(tmp_path):
    return prepare("pendulum_recovery", tmp_path)


def test_paired_data_clocks_and_lineage(pendulum, tmp_path):
    ds = pendulum
    assert [len(ds.split[k]) for k in ("train", "validation", "test")] == [40, 10, 40]
    groups = {k: {ds.metadata(e)["group_id"] for e in ids} for k, ids in ds.split.items()}
    assert len(set.union(*groups.values())) == sum(map(len, groups.values())) == 45
    for ids in ds.split.values():
        for e in ids:
            assert e ^ 1 in ids
            np.testing.assert_equal(ds.episode(e).obs[0], ds.episode(e ^ 1).obs[0])
    e = ds.split["train"][0]
    ep = ds.episode(e)
    assert ep.obs.shape == (81, 1) and ep.actions.shape == (80, 1)
    assert list(ds.correction_times(e)) == list(range(4, 61, 4))
    assert list(ds.model_times(e)) == list(range(1, 80))
    assert list(ds.model_times(e, 4)) == list(range(1, 77))
    assert list(ds.policy_times(e))[-1] == 64
    with pytest.raises(ValueError):
        ds.policy_history(e, 0)
    np.testing.assert_array_equal(ds.history(e, 1), ds.policy_history(e, 1)[:-3])
    np.testing.assert_allclose(ds.norm.decode_action(ds.history(e, 80)[-1:]), ep.actions[79])
    for t in (0, 15, 79):
        np.testing.assert_allclose(
            pendulum_step(ds.ep_state(e, t), ep.actions[t]), ds.ep_state(e, t + 1), atol=1e-14
        )
    measured = np.concatenate([ds.episode(i).obs for i in ds.split["train"]])
    np.testing.assert_allclose(ds.norm.record["obs_mean"], measured.mean(axis=0))
    assert prepare(ds.task, tmp_path).ids == ds.ids
    ds.split["train"][0] = ds.split["test"][0]
    with pytest.raises(ValueError, match="split"):
        fit_model(ds, "structured", {}, 17, tmp_path / "bad")


def test_structured_identification_oracle_derivatives_and_resume(pendulum, tmp_path):
    torch.set_num_threads(1)
    ds = pendulum
    e = ds.split["validation"][0]
    config = dict(wm_steps=6, wm_batch=4, wm_width=8, wm_val_every=2, wm_jacobian_cases=2)
    for kind in ("structured", "oracle"):
        path = fit_model(ds, kind, config, 17, tmp_path / kind)
        rec = read(path.parent / "manifest.json")
        assert rec["pools"]["train"]["1"]["count"] == 40 * 79
        assert rec["pools"]["train"]["4"]["count"] == 40 * 76
        if kind == "structured":
            d = rec["design"]
            np.testing.assert_allclose(d["coefficients"], [0.985, 0.981, 0.1], atol=1e-12)
            assert d["rank"] == 3 and d["singular_values"][-1] > 0
        model = load_model(ds, path)
        assert not model.training and all(not p.requires_grad for p in model.parameters())
        h = torch.tensor(ds.history(e, 1))
        a = torch.tensor(ds.norm.action(ds.episode(e).actions[1:5]))

        def endpoint(actions):
            out = h
            for u in actions:
                out = model(out, u)
            return out

        jac = torch.func.jacrev(endpoint)(a)[:, :, 0]
        np.testing.assert_allclose(endpoint(a), ds.history(e, 5), atol=1e-13)
        assert np.linalg.matrix_rank(jac.numpy()) == 3
        assert np.linalg.norm(jac[2].numpy() - [0, 0, 0, 1]) < 1e-11
        diagnostics = read(path.parent / "diagnostics.json")
        assert max(r["frobenius_error"] for r in diagnostics["action_jacobian"]["rows"]) < 2e-8
    for name in ("resumed", "full"):
        if name == "resumed":
            assert (
                fit_model(ds, "neural", config, 3, tmp_path / name, stop_after=3).name == "last.pt"
            )
            with pytest.raises(ValueError, match="resume"):
                fit_model(ds, "neural", {**config, "wm_batch": 5}, 3, tmp_path / name)
        result = fit_model(ds, "neural", config, 3, tmp_path / name)
        assert fit_model(ds, "neural", config, 3, tmp_path / name) == result
    for key in ("model", "best_model"):
        pair = [
            torch.load(tmp_path / k / "last.pt", weights_only=True)[key]
            for k in ("resumed", "full")
        ]
        assert all(torch.equal(pair[0][name], pair[1][name]) for name in pair[0])
    assert file_hash(tmp_path / "resumed" / "model.pt") == file_hash(tmp_path / "full" / "model.pt")
    a, b = (read(tmp_path / k / "manifest.json") for k in ("resumed", "full"))
    assert (
        a["validation_curve"] == b["validation_curve"]
        and a["selected_update"] == b["selected_update"]
    )


def test_original_pusht_contract(tmp_path):
    if not (
        Path(__file__).resolve().parents[1] / "artifacts/original_data/pusht/dataset.json"
    ).exists():
        pytest.skip("pinned original archive is not prepared on this host")
    ds = prepare("pusht", tmp_path)
    assert [len(ds.split[k]) for k in ("train", "validation", "test")] == [185, 10, 11]
    e = ds.split["train"][0]
    ep = ds.episode(e)
    n = len(ep.obs)
    assert len(ep.actions) == n and ds.spec.history_dim == 14
    assert ds.model_times(e)[-1] == n - 2 and ds.policy_times(e)[-1] == n - 16
    assert ds.correction_times(e, B=16)[-1] + 4 + 16 + 8 < n
    assert ds.correction_times(e, B=16)[-1] + 8 + 16 + 8 >= n
    np.testing.assert_array_equal(ds.policy_history(e, 0)[-3:], [0, 1, 0])
    np.testing.assert_array_equal(ds.policy_history(e, 0)[-5:-3], [0, 0])
    norm = ds.norm.obs(ep.obs)
    np.testing.assert_allclose(np.linalg.norm(norm[:, 4:], axis=1), 1.0, rtol=0, atol=4e-16)
    np.testing.assert_allclose(
        ds.norm.decode_action(ds.norm.action(ep.actions[1].tolist())), ep.actions[1]
    )
    path = fit_model(ds, "neural", dict(wm_steps=2, wm_width=8, wm_batch=4), 17, tmp_path / "fit")
    model = load_model(ds, path)
    h = torch.tensor(ds.history(e, 1))
    a = torch.tensor(ds.norm.action(ep.actions[1]))
    pred = model(h, a)
    assert pred.shape == (14,)
    np.testing.assert_allclose(pred[10:12].norm().item(), 1.0, atol=3e-15)
    jac = torch.func.jacrev(model, argnums=1)(h, a)
    np.testing.assert_equal(jac[-2:].numpy(), np.eye(2))
    assert read(path.parent / "diagnostics.json")["forecasts"][-1]["horizon"] == 28
    other = prepare("pendulum_recovery", tmp_path)
    with pytest.raises(ValueError, match="lineage"):
        load_model(other, path)


def test_independent_132_case_native_golden():
    result = golden()
    assert result["count"] == 132 and result["max_endpoint_residual"] < 4e-15
    assert abs(result["max_sampled_abs_torque"] - 7.2345319794) < 2e-9
    assert abs(result["min_last_three_minor"] - 0.1**4 * 0.985) < 1e-16
    row = next(
        r
        for r in result["cases"]
        if np.isclose(r["initial_angle"], 0.4)
        and (r["kp"], r["kd"], r["t"], r["bias"]) == (4, 4, 8, 0.5)
    )
    np.testing.assert_allclose(row["query_state"], [0.1686196129, 0.0881408234], atol=8e-11)
    np.testing.assert_allclose(
        row["corrected"], [-6.3687797796, -1.9233939473, 2.4621740549, -0.6166756634], atol=8e-10
    )
    np.testing.assert_allclose(
        row["endpoint"], [0.0748056232, 0.0653348668, -0.6166756634], atol=8e-11
    )
    np.testing.assert_allclose(
        row["unchanged_endpoint"], [0.2482555722, 0.3040193656, -0.6166756634], atol=8e-11
    )
