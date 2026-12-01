"""Numerical references independent of the production endpoint differentiation and solvers."""

import json

import numpy as np
import pytest
import torch
from scipy.optimize import minimize

from rechunk.geometric.solvers import AngleChart, DEFAULTS, Problem, Run, solve


def d(x):
    return torch.as_tensor(x, dtype=torch.float64)


def result(p, method, **config):
    row = solve(p, method, config)
    json.dumps(row, allow_nan=False)
    assert row["success"], (row["status"], row.get("residual_inf"))
    return row


def linear_problem(S=None, V=None):
    """Build the same native affine problem in optionally changed coordinates."""
    S = np.eye(2) if S is None else S
    V = np.eye(2) if V is None else V
    A = np.array([[0.9, 0.2], [-0.1, 1.05]])
    G = np.array([[0.1, 0.6], [0.7, 0.4]])
    h0 = np.array([-0.8, 0.2])
    pe, ppi = np.array([[0.1, -0.2]]), np.array([[0.6, 0.3]])
    ue = np.array([[0.1, 0.2], [-0.3, 0.15]])
    Q = np.array([[2, -0.3], [-0.3, 1.0]])
    R = np.array(
        [[3.0, 0.3, -0.1, 0.4], [0.3, 2.0, 0.2, 0.5], [-0.1, 0.2, 1.0, 0.25], [0.4, 0.5, 0.25, 4.0]]
    )
    he, hq = (A @ h0 + G @ prefix[0] for prefix in (pe, ppi))
    D = np.hstack((A @ G, G))
    target_shift = -(A @ A) @ (hq - he)
    # Derive the unique minimizer from the saddle-point system, without pseudoinverses.
    K = np.block([[R, D.T], [D, np.zeros((2, 2))]])
    delta = np.linalg.solve(K, np.r_[np.zeros(4), target_shift])[:4]
    expected_energy = 0.5 * ((hq - he) @ Q @ (hq - he) + delta @ R @ delta)
    Si, Vi = np.linalg.inv(S), np.linalg.inv(V)
    T = np.kron(np.eye(2), Vi)
    Ac, Gc = d(S @ A @ Si), d(S @ G @ Vi)
    p = Problem(
        lambda h, u: Ac @ h + Gc @ u,
        S @ h0,
        pe @ V.T,
        ppi @ V.T,
        ue @ V.T,
        Q=Si.T @ Q @ Si,
        R=T.T @ R @ T,
    )
    return p, (ue + delta.reshape(2, 2)) @ V.T, expected_energy


@pytest.mark.parametrize("transformed", [False, True])
def test_weighted_affine_projection_and_geodesic_coordinate_invariance(transformed):
    S = np.array([[0.5, 0.4], [0, 2.0]]) if transformed else None
    V = np.array([[2.5, -0.4], [0.3, 0.7]]) if transformed else None
    p, expected, energy = linear_problem(S, V)
    for name in ("continuation", "direct", "one_shot"):
        row = result(p, name)
        np.testing.assert_allclose(row["U"], expected, atol=1e-10)
    geo = result(p, "geodesic", mesh_intervals=[3, 6])
    for mesh in geo["meshes"]:
        assert mesh["energy"] == pytest.approx(energy, abs=1e-10)
        np.testing.assert_allclose(mesh["nodes"][-1]["U"], expected, atol=1e-10)
        for node in mesh["nodes"]:
            s = node["s"]
            np.testing.assert_allclose(
                node["h"], p.he.numpy() * (1 - s) + p.hq.numpy() * s, atol=1e-10
            )
            np.testing.assert_allclose(node["U"], p.ue.numpy() * (1 - s) + expected * s, atol=1e-10)
        assert mesh["interpolation_defect"] < 1e-12
        assert mesh["terminal_fiber_stationarity_inf"] < 1e-10


def test_rank_deficiency_and_tall_incompatible_full_column_rank():
    # The second output is passive for the compatible case. For the other, an
    # earlier command's influence moves into a history slot outside the B=1 action range.
    compatible = Problem(
        lambda h, u: h + torch.stack((u.sum(), u.sum() * 0)), [0, 0], [[0, 0]], [[0.8, 0]], [[0, 0]]
    )
    row = result(compatible, "continuation")
    assert row["final_tangent"]["rank"] == 1
    np.testing.assert_allclose(row["U"], [[-0.4, -0.4]], atol=1e-10)
    incompatible = Problem(
        lambda h, u: torch.stack((h[1], h[1] + u[0])), [0, 0], [[0]], [[0.25]], [[0]]
    )
    row = solve(incompatible, "continuation")
    assert row["status"] == "incompatible_direction" and row["U"] is None
    assert row["rank"] == 1 and row["condition"] == pytest.approx(1.0)
    assert row["compatibility_residual"] == pytest.approx(0.25)
    assert row["last_valid"]["s"] == 0 and not row["trace"][0]["accepted"]


class Polynomial(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(d([[0.7, -0.1], [0.3, 0.8]]))

    def forward(self, h, u):
        return torch.tanh(self.weight @ h + torch.stack((u[0] + 0.3 * u[1], -0.2 * u[0] + u[1])))


def centered_jacobian(fn, x, eps=1e-5):
    cols = []
    for e in torch.eye(x.numel(), dtype=x.dtype):
        e = eps * e.reshape_as(x)
        cols.append((fn(x + e) - fn(x - e)) / (2 * eps))
    return torch.stack(cols, 1)


def test_model_replay_anchor_source_and_endpoint_derivatives_and_frozen_parameters():
    model = Polynomial()
    args = (
        [-0.1, 0.3],
        [[0.2, -0.4], [0.0, 0.2]],
        [[0.3, 0.2], [-0.1, -0.35]],
        [[0.0, 0.0], [0.2, 0.1]],
    )
    with pytest.raises(ValueError, match="frozen"):
        Problem(model, *args)
    model.eval().requires_grad_(False)
    before = model.weight.detach().clone()
    p = Problem(model, *args)
    s = d(0.37)
    h, dh = torch.func.jvp(p.source, (s,), (d(1.0),))
    np.testing.assert_allclose(dh, centered_jacobian(p.source, s)[:, 0], rtol=1e-8, atol=1e-9)
    assert torch.linalg.vector_norm(h - (p.he * (1 - s) + s * p.hq)) > 0.001
    r = Run(p, DEFAULTS)

    def du_fn(a):
        return p.roll(h, a)

    def dh_fn(z):
        return p.roll(z, p.ue)

    for fn, x in ((du_fn, p.ue), (dh_fn, h)):
        jac = r.jacobian(fn, x)
        np.testing.assert_allclose(jac, centered_jacobian(fn, x), rtol=1e-7, atol=1e-9)
        assert np.min(np.linalg.norm(jac.numpy(), axis=0)) > 0.01
    dh_v = centered_jacobian(dh_fn, h) @ dh
    _, du, diag = r.lift(float(s), p.ue)
    np.testing.assert_allclose(du_fn(p.ue), p.roll(h, p.ue))
    np.testing.assert_allclose(centered_jacobian(du_fn, p.ue) @ du.flatten() + dh_v, 0, atol=1e-9)
    assert diag["compatible"]
    row = result(p, "direct")
    recorded_endpoint = p.y + d([0.1, -0.15])
    np.testing.assert_array_equal(p.roll(p.he, p.ue), p.y)
    np.testing.assert_allclose(row["rollout"][-1], p.y, atol=row["endpoint_tolerance"])
    assert torch.linalg.vector_norm(d(row["rollout"][-1]) - recorded_endpoint) > 0.15
    assert torch.equal(before, model.weight) and model.weight.grad is None


def pendulum_native(B=4):
    # Generate independent expert data in (theta, omega) using the continuous
    # feedback law and the specified semi-implicit discrete plant.
    theta, omega = 0.4, 0.0
    obs, actions = [theta], []
    for i in range(24):
        torque = np.clip(-9.81 * np.sin(theta) + 0.15 * omega - 4 * theta - 4 * omega, -8, 8)
        omega += 0.1 * (9.81 * np.sin(theta) - 0.15 * omega + torque)
        theta += 0.1 * omega
        actions.append([torque])
        obs.append(theta)
    actions = np.array(actions)

    def step(h, u):
        theta = h[1] + 0.985 * (h[1] - h[0]) + 0.01 * (9.81 * h[1].sin() + u[0])
        return torch.stack([h[1], theta, u[0]])

    p = Problem(
        step,
        [obs[7], obs[8], actions[7, 0]],
        actions[8:12],
        actions[8:12] + 0.5,
        actions[12 : 12 + B],
        admissible=lambda h, u: {"torque_box": 8 - u.abs().max().item()},
    )
    return p


def test_double_precision_native_pendulum_oracle_versus_published_endpoint_and_torque():
    p = pendulum_native()
    expected = [-6.3687797796, -1.9233939473, 2.4621740549, -0.6166756634]
    loose = result(p, "continuation")
    tight = result(
        p,
        "continuation",
        endpoint_atol=1e-13,
        endpoint_rtol=1e-13,
        integration_atol=1e-9,
        integration_rtol=1e-7,
        max_steps=1024,
    )
    for row in (loose, tight):
        np.testing.assert_allclose(np.ravel(row["U"]), expected, rtol=0, atol=2e-6)
        np.testing.assert_allclose(
            row["rollout"][-1], [0.0748056232, 0.0653348668, -0.6166756634], atol=8e-8
        )
        assert (
            abs(np.diff(row["rollout"][-1][:2])[0] / 0.1 - (0.0653348668 - 0.0748056232) / 0.1)
            < 1e-6
        )
        assert all(np.abs(node["U"]).max() < 8 for node in row["trace"] if node["accepted"])
    assert tight["residual_inf"] < 1e-11
    assert np.linalg.norm(np.ravel(tight["U"]) - expected) < np.linalg.norm(
        np.ravel(loose["U"]) - expected
    )
    assert solve(p, "one_shot")["status"] == "endpoint_residual"
    for B in (3, 4, 6):
        pb = pendulum_native(B)
        D = centered_jacobian(lambda u: pb.roll(pb.hq, u), pb.ue)
        assert np.linalg.det(D[:, -3:].numpy()) == pytest.approx(0.1**4 * 0.985, rel=1e-7)
        assert torch.linalg.matrix_rank(D) == 3


def nonlinear():
    return Problem(
        lambda h, u: h + u[0] + 0.6 * h * u[1] + 0.15 * u[1] ** 2,
        [0.0],
        [[0.0, 0.0]],
        [[0.7, 0.3]],
        [[0.0, 0.0]],
    )


def independent_geodesic(N, hq):
    # Exact coordinate elimination of the scalar endpoint equation, then an
    # unconstrained optimization of N-1 independent histories and N free b_i.
    def path(v):
        h = np.r_[0.0, v[: N - 1], hq]
        b = np.r_[0.0, v[N - 1 :]]
        a = -h - 0.6 * h * b - 0.15 * b * b
        return np.stack((h, a, b), axis=-1)

    def energy(v):
        return N * 0.5 * np.square(np.diff(path(v), axis=0)).sum()

    seed = np.r_[np.linspace(0, hq, N + 1)[1:-1], np.zeros(N)]
    res = minimize(energy, seed, method="BFGS", options={"gtol": 1e-7})
    return energy(res.x), path(res.x)


def test_joint_geodesic_independently_eliminated_state_actions_and_refined_defect():
    p = nonlinear()
    cfg = dict(integration_rtol=1e-4, integration_atol=3e-6, mesh_intervals=[4, 8])
    cont = result(p, "continuation", **cfg)
    geo = solve(p, "geodesic", cfg, initial=cont)
    assert geo["success"] and geo["target_feasible"] and geo["path_status"] == "resolved"
    assert np.linalg.norm(np.array(geo["U"]) - cont["U"]) > 0.08
    assert geo["work"]["model_transitions"] > cont["work"]["model_transitions"]
    for mesh in geo["meshes"]:
        N = mesh["intervals"]
        energy, path = independent_geodesic(N, float(p.hq.item()))
        assert mesh["energy"] < mesh["initial_energy"] - 1e-3
        assert mesh["energy"] == pytest.approx(energy, abs=1e-9)
        truth = np.array([[n["h"][0], *n["U"][0]] for n in mesh["nodes"]])
        np.testing.assert_allclose(truth, path, atol=2e-6)
        tangent = np.diff(truth[-2:, 1:], axis=0)[0] * N
        null = np.array([-(0.6 * truth[-1, 0] + 0.3 * truth[-1, 2]), 1.0])
        assert abs(tangent @ null) < 2e-6
        assert len(mesh["dense_samples"]) == 3 * N
    coarse, fine = geo["meshes"]
    assert fine["interpolation_defect"] < coarse["interpolation_defect"] / 3
    assert fine["interpolation_defect"] < 1e-3
    unresolved = solve(p, "geodesic", {**cfg, "interpolation_tol": 1e-8}, initial=cont)
    assert unresolved["status"] == "geodesic_mesh_unresolved"
    assert unresolved["target_feasible"] and unresolved["U"] is None
    unfinished = solve(p, "geodesic", {**cfg, "geodesic_max_iter": 0}, initial=cont)
    assert unfinished["status"] == "geodesic_iteration_limit"
    assert unfinished["target_feasible"] and unfinished["U"] is None


def test_angular_path_crosses_chart_cut_and_ccil_holds_issued_controls():
    def rotate(h, u):
        s, c = h
        a = u[0]
        return torch.stack((s * a.cos() + c * a.sin(), c * a.cos() - s * a.sin()))

    chart = AngleChart([(0, 1)])
    p = Problem(rotate, [np.sin(3.05), np.cos(3.05)], [[0.0]], [[0.4]], [[0.0], [0.0]], chart=chart)
    geo = result(p, "geodesic", mesh_intervals=[4, 8])
    angles = []
    for node in geo["meshes"][-1]["nodes"]:
        s, c = node["h"]
        assert s * s + c * c == pytest.approx(1.0, abs=1e-12)
        angles.append(np.arctan2(s, c))
    np.testing.assert_allclose(np.unwrap(angles), np.linspace(3.05, 3.45, len(angles)), atol=1e-8)
    for noise in (0.0, 0.17):
        ug = [[noise], [0.0]]
        ccil = solve(p, "ccil_block_disturbed_action", disturbed=ug)
        assert ccil["success"] and ccil["U"] == ug
        np.testing.assert_allclose(
            ccil["h"], [np.sin(3.05 - noise), np.cos(3.05 - noise)], atol=2e-7
        )
        assert np.linalg.norm(ccil["h"]) == pytest.approx(1.0, abs=1e-12)
    bad = solve(p, "ccil_block_disturbed_action", disturbed=[[0.0], [0.1]])
    assert bad["status"] == "changed_terminal_command_slots" and bad["U"] is None
    limited = solve(
        p, "ccil_block_disturbed_action", {"ccil_radius": 0.0}, disturbed=[[0.2], [0.0]]
    )
    assert limited["status"] == "root_backtracking_failed" and limited["U"] is None
    assert all(t["status"] == "ccil_trust_radius" for t in limited["trace"][-1]["trials"])
    # The final command overwrites everything, so a disturbance in the preceding
    # slot cannot be cancelled by changing the history when it survives in h[0].
    q = Problem(lambda h, u: torch.stack((h[1], u[0])), [0.0, 0.0], [[0]], [[0]], [[0], [0]])
    bad = solve(q, "ccil_block_disturbed_action", disturbed=[[0.2], [0.0]])
    assert bad["status"] == "root_backtracking_failed" and bad["U"] is None


def test_budget_domain_singularities_nonfinite_and_geodesic_failure_provenance():
    p, _expected, _energy = linear_problem()
    cap = solve(p, "continuation", {"max_derivative_calls": 1})
    assert cap["status"] == "derivative_budget" and cap["U"] is None
    assert cap["work"]["source_jvps"] == 1 and cap["work"]["endpoint_jvps"] == 0
    limited = solve(p, "continuation", {"max_steps": 1})
    assert limited["status"] == "continuation_step_limit" and 0 < limited["last_valid"]["s"] < 1
    capped = solve(p, "direct", {"max_model_transitions": 4})
    assert capped["status"] == "model_work_budget" and capped["work"]["model_transitions"] == 4
    p.admissible = lambda h, u: {"box": 0.01 - float(u.abs().max())}
    unphysical = solve(p, "continuation")
    geo = solve(p, "geodesic", initial=unphysical)
    assert geo["status"] == "continuation_initialization_failed"
    assert geo["initialization_status"] == "inadmissible"
    assert geo["work"]["model_transitions"] >= unphysical["work"]["model_transitions"]
    # Self-consistent model has finite reference endpoints but infinite derivative at u=0.
    p = Problem(lambda h, u: h + u[0].sqrt(), [0.0], [[0.1]], [[0.3]], [[0.0]])
    nan = solve(p, "continuation")
    assert nan["status"] == "nonfinite" and nan["U"] is None
    json.dumps(nan, allow_nan=False)
    q = Problem(lambda h, u: h + u[0] * np.nan, [0.0], [[0.0]], [[0.0]], [[0.0]])
    nan = solve(q, "direct")
    assert nan["status"] == "nonfinite" and nan["U"] is None
    q = Problem(
        lambda h, u: h + torch.stack((u[0], 1e-5 * u[1])),
        [0.0, 0.0],
        [[0.0, 0.0]],
        [[0.3, 0.2]],
        [[0.0, 0.0]],
    )
    cond = solve(q, "continuation", {"condition_limit": 1e4})
    assert cond["status"] == "ill_conditioned" and cond["U"] is None
    q = Problem(
        lambda h, u: h + u,
        [0.0],
        [[0.0]],
        [[0.2]],
        [[0.0]],
        admissible=lambda h, u: {"box": 0.08 - float(u.abs().max())},
    )
    outside = solve(q, "continuation", {"max_rejected": 4})
    assert outside["status"] == "inadmissible" and outside["U"] is None
    assert outside["last_valid"]["margins"]["box"] >= 0
    assert any(
        not row["accepted"] and row["details"]["margins"]["box"] < 0 for row in outside["trace"]
    )
