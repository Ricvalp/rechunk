"""Evaluation-only bound and feasible witness for the exact inertial toy."""

import numpy as np
from scipy.optimize import minimize

from rechunk.data import history
from rechunk.environments.toy import DAMPING, DT, RADIUS, segment_clearance, GOAL


def min_rejoining_cost(ds, row, cfg):
    """Optimize G alone. Relax collision/workspace/early termination for a universal lower bound."""
    if ds.task == "pusht":
        raise ValueError("exact inertial dynamics diagnostic applies only to toy")
    K, B, L, F = [cfg[k] for k in ("K", "B", "L", "L_f")]
    ep = ds.episode(row["episode_id"])
    q = row["reference_time"] + K
    prefix = row["branches"]["unchanged"]["native"][:K]
    if len(prefix) < K:
        return {"status": "outside_domain", "reason": "physical prefix terminated before q"}
    if row["branches"]["unchanged"]["infos"][K - 1]["termination"] is not None:
        return {"status": "outside_domain", "reason": "physical prefix terminated at q"}
    ctx = np.concatenate((np.asarray(row["pre_observations"]), np.array(prefix)))[-L:]
    pre_actions = (
        np.concatenate(
            (
                np.asarray(row["pre_issued"]).reshape(-1, 2),
                np.asarray(row["candidate"]["modeled_prefix"]),
            )
        )[-(L - 1) :]
        if L > 1
        else np.empty((0, 2))
    )
    ref = ep.actions[q : q + B].astype(float)
    follow = ep.actions[q + B : q + B + F].astype(float)
    target_h = history(ep, q + B, L, ds.norm)[0].astype(np.float64)
    target_y = ds.norm.obs(ep.obs[q + B + 1 : q + B + F + 1])
    ru = cfg["edit_radius"]
    count = 2 * B

    def trajectory(z):
        u = np.concatenate((z.reshape(B, 2), follow))
        pos = [x.copy() for x in ctx]
        for a in u:
            v = (1 - DAMPING * DT) * pos[-1][2:] + DT * a
            pos.append(np.r_[pos[-1][:2] + DT * v, v])
        return np.array(pos), u

    def split_residuals(z):
        x, u = trajectory(z)
        o = ds.norm.obs(x[B : B + L]).reshape(-1)
        cmd = np.concatenate((pre_actions, u[:B]))[-(L - 1) :] if L > 1 else np.empty((0, 2))
        h = np.r_[o, ds.norm.action(cmd).reshape(-1)] - target_h
        f = (ds.norm.obs(x[L + B :]) - target_y).reshape(-1)
        return h, f

    def residual(z):
        h, f = split_residuals(z)
        return np.r_[h / np.sqrt(len(h)), f * np.sqrt(cfg["lambda_f"] / len(f)) if len(f) else []]

    # All histories, action slots and follow-through poses are affine in the
    # actions. The native rollout uses no oracle queries outside this diagnostic.
    c = residual(np.zeros(count))
    A = np.stack([residual(e) - c for e in np.eye(count)], axis=1)
    assert np.max(np.abs(A @ ref.ravel() + c - residual(ref.ravel()))) < 1e-10

    def fun(z):
        d = A @ z + c
        return d @ d, 2 * A.T @ d

    def margin(z):
        x = z.reshape(B, 2)
        return np.r_[2.5**2 - (x * x).sum(1), ru**2 - ((x - ref) ** 2).sum(1)]

    def jac(z):
        u = z.reshape(B, 2)
        J = np.zeros((2 * B, count))
        for i in range(B):
            J[i, 2 * i : 2 * i + 2] = -2 * u[i]
            J[B + i, 2 * i : 2 * i + 2] = -2 * (u[i] - ref[i])
        return J

    result = minimize(
        fun,
        ref.ravel(),
        jac=True,
        method="SLSQP",
        constraints=({"type": "ineq", "fun": margin, "jac": jac},),
        options={"maxiter": 200, "ftol": 1e-12},
    )
    z = result.x
    trial = z.reshape(B, 2)
    # For any y in a row's intersection of balls, g.y >= max(-2.5*|g|,
    # g.ref-r*|g|). The convex first-order supporting plane gives a valid
    # lower bound even if SLSQP did not find an optimum.
    cost, gradient = fun(z)
    g = gradient.reshape(B, 2)
    norm = np.linalg.norm(g, axis=1)
    plane = (
        cost + (np.maximum(-2.5 * norm, (g * ref).sum(1) - ru * norm) - (g * trial).sum(1)).sum()
    )
    relaxed = np.linalg.lstsq(A, -c, rcond=None)[0]
    least_squares = fun(relaxed)[0]
    # Numeric roundoff slack applies to the lower bound (conservative direction).
    lower = max(0.0, max(plane, least_squares) - 1e-10)
    # Return an exactly feasible cmd set by contracting tiny solver violations
    # toward the stationary feasible expert. Uses shared teacher feasibility path.
    import torch
    from rechunk.teachers.optimization import feasible_project

    z = (
        feasible_project(ds.task, torch.from_numpy(trial), torch.from_numpy(ref), ru)
        .numpy()
        .ravel()
    )
    x, actions = trajectory(z)
    h, f = split_residuals(z)
    term = float(np.mean(h * h))
    follow_cost = float(np.mean(f * f)) if len(f) else 0.0
    upper = term + cfg["lambda_f"] * follow_cost
    path = x[L - 1 :]
    clearance = min(segment_clearance(p[:2], n[:2]) for p, n in zip(path, path[1:]))
    workspace = float((np.array([1.5, 1.0]) - RADIUS - np.abs(path[:, :2])).min())
    # Determine the initial hold counter from the actual measured pre-prefix demo
    # history and the frozen physical prefix. No new demonstration is generated.
    if row["source"] == "A":
        previous = np.concatenate((ep.obs[: row["physical_time"] + 1], prefix))
    else:
        previous = ctx
    hold = 0

    def near(state):
        return np.linalg.norm(state[:2] - GOAL) <= 0.08 and np.linalg.norm(state[2:]) <= 0.10

    for state in previous[::-1]:
        if not near(state):
            break
        hold += 1
    early = False
    for i, state in enumerate(path[1:], 1):
        hold = hold + 1 if near(state) else 0
        if (hold >= 5 or row["physical_time"] + K + i >= 100) and i < len(path) - 1:
            early = True
    physically_valid = bool(
        min(margin(z)) >= -1e-10
        and clearance > 0
        and workspace >= 0
        and not early
        and row["source"] == "A"
    )
    threshold = cfg["terminal_rms_max"] ** 2 + (
        cfg["lambda_f"] * cfg["follow_rms_max"] ** 2 if F else 0.0
    )
    satisfies = (
        physically_valid
        and term <= cfg["terminal_rms_max"] ** 2
        and (not F or follow_cost <= cfg["follow_rms_max"] ** 2)
    )
    return {
        "status": "evaluated",
        "diagnostic_only": True,
        "objective": "minimum G without edit penalty",
        "physical_domain": "source A verified replay; native acceleration and edit balls; swept collision and workspace; early termination",
        "lower_bound_domain": "exact affine dynamics in free space, dropping obstacle, workspace, and termination constraints",
        "solver_success": bool(result.success),
        "solver_message": str(result.message),
        "iterations": int(result.nit),
        "unconstrained_least_squares_G": float(least_squares),
        "supporting_plane_G": float(plane),
        "lower_bound_G": float(lower),
        "upper_bound_G": float(upper) if physically_valid else None,
        "returned_commands": z.reshape(B, 2).tolist(),
        "trajectory": path.tolist(),
        "terminal_rms": float(np.sqrt(term)),
        "follow_rms": float(np.sqrt(follow_cost)),
        "max_G_for_both_residual_thresholds": float(threshold),
        "bounds_force_threshold_failure": bool(lower > threshold + 1e-9),
        "witness_both_residuals": bool(satisfies),
        "constraint_margin_squared": float(min(margin(z))),
        "clearance": float(clearance),
        "workspace_margin": workspace,
        "terminated_early": early,
        "physical_feasible_witness": physically_valid,
        "size": {"matrix_rank": int(np.linalg.matrix_rank(A)), "action_variables": count},
    }
