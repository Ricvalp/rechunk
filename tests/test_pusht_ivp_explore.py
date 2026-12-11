"""Independent checks for prefix-coordinate transport and its weighted native action metric."""

import csv

import numpy as np
import torch

from rechunk.artifacts import write_json
from rechunk.geometric.solvers import solve
from rechunk.single_trajectory.ivp_explore import (
    ReplayEndpointProblem,
    initial_tangent,
    solver_settings,
    write_targets,
)


def tensor(x):
    return torch.as_tensor(x, dtype=torch.float64)


def test_native_action_ivp_agrees_with_independent_weighted_inverse():
    # Two distinct intervening transitions: h advances through prefix; A couples
    # h into a two-coordinate final output; D uses both controls and both times.
    evolution = tensor([[1.0, 0.2], [-0.3, 0.7]])
    act = tensor([[0.2, -0.4], [0.5, 0.15]])
    a = tensor([[0.4, 0.1], [-0.2, 0.3]])
    d = tensor([[0.2, 0.7, -0.3, 0.5], [0.6, 0.4, 0.8, -0.25]])
    pe = tensor([[280.0, 232.0], [275.0, 228.0]])
    offset = tensor([[0.5, 2.0], [-1.0, -0.2]])
    ue = tensor([[264.0, 223.0], [258.0, 221.0]])

    def endpoint(prefix, commands):
        h = tensor([1.0, -3.0])
        for command in prefix:
            h = evolution @ h + act @ command
        return a @ h + d @ commands.flatten()

    metric = [3.0, 0.2]
    p = ReplayEndpointProblem(endpoint, pe, pe + offset, ue, metric, 25.0, "test")
    out = solve(p, "continuation", settings=solver_settings("full-history"))
    assert out["success"], out["status"]
    # Independent formula in NumPy using the original definition, not the solver's SVD.
    ah = a.numpy() @ (
        evolution.numpy() @ act.numpy() @ offset[0].numpy()
        + act.numpy() @ offset[1].numpy()
    )
    r_inv = np.diag(1 / np.tile(metric, 2))
    dd = d.numpy()
    delta = -r_inv @ dd.T @ np.linalg.solve(dd @ r_inv @ dd.T, ah)
    tangent = initial_tangent(p, out["settings"])
    np.testing.assert_allclose(tangent["A_dh_ds"], ah, atol=1e-12)
    np.testing.assert_allclose(tangent["D"], dd, atol=1e-12)
    np.testing.assert_allclose(tangent["dU_ds"].flatten(), delta, atol=1e-12)
    np.testing.assert_allclose(
        np.ravel(out["U"]), ue.flatten().numpy() + delta, atol=1e-10, rtol=0.0
    )
    for row in out["trace"]:
        assert row["accepted"] and row["compatible"]


def test_source_direction_outside_reachable_image_fails():
    def endpoint(prefix, controls):
        return torch.stack((controls.sum(), prefix.sum()))

    baseline = tensor([[200.0, 201.0]])
    p = ReplayEndpointProblem(
        endpoint, baseline, baseline + 1, baseline, [1.0, 1.0], 25.0, "test"
    )
    out = solve(p, "continuation", settings=solver_settings("full-history"))
    assert not out["success"] and out["U"] is None
    assert (
        out["status"] == "incompatible_direction"
        and out["trace"][0]["details"]["rank"] == 1
    )


def test_same_prefix_keeps_original_controls():
    pe = tensor([[210.0, 240.0]])
    p = ReplayEndpointProblem(
        lambda prefix, u: prefix.sum(0) + u.sum(0), pe, pe, pe, [5.0, 0.3], 25.0, "test"
    )
    out = solve(p, "continuation", settings=solver_settings("full-history"))
    assert out["success"]
    np.testing.assert_array_equal(out["U"], pe.numpy())


def test_target_export_uses_native_query_clock_and_never_promotes_failed_blocks(
    tmp_path,
):
    source = [[20.0, 10.0], [22.0, 14.0], [24.0, 13.0]]
    corrected = [[19.0, 11.0], [20.0, 16.0], source[2]]
    write_json(
        tmp_path / "run.json",
        {
            "q": 17,
            "B": 2,
            "model_names": ["local", "dino"],
            "expert_continuation": source,
            "models": {"local": {"target": corrected}, "dino": {"target": None}},
        },
    )
    write_targets(tmp_path)
    with (tmp_path / "targets.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    assert [int(r["archive_tick"]) for r in rows] == [17, 18, 19]
    assert [r["phase"] for r in rows] == ["corrective", "corrective", "expert_tail"]
    assert all(r["dino_x"] == r["dino_y"] == "" for r in rows)
    assert all(
        float(r["local_x"]) == xy[0] and float(r["local_y"]) == xy[1]
        for r, xy in zip(rows, corrected, strict=True)
    )
