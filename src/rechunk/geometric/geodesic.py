"""Sparse equality-constrained SQP for the free-terminal-action discrete geodesic.

The local quadratic model pulls the exact normalized-feature energy Hessian
back through the history chart with its first derivative (Gauss–Newton).
Each node's full endpoint Jacobian supplies an SVD-reduced equality system.
All output coordinates remain in the merit function and feasibility checks.
The terminal node varies all actions. Its nullspace stationarity is reported
separately. Native and nearest-neighbor constraints act as hard trust-domain
checks in the line search. A boundary can prevent the numerical refinement.
Only a stationary, feasible path with resolved energy and dense interpolation
checks supplies a training target. No global minimality is asserted.
"""

import math
import warnings

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import MatrixRankWarning, spsolve
import torch

from .solvers import Failure, array, as64, solve, spectrum


class Mesh:
    """Only free variables are allocated. Fixed h_N and the complete fixed node 0 are exact."""

    def __init__(self, run, N):
        self.r, self.p, self.N = run, run.p, N
        self.d = len(self.p.he)
        self.m = self.p.ue.numel()
        self.nx = self.p.chart.encode(self.p.he).numel()
        self.block = self.nx + self.m
        self.G = torch.block_diag(self.p.Q, self.p.R)
        # The forward difference acts on (z_1,...,z_N), since z_0 is fixed.
        diff = sparse.diags([np.ones(N), -np.ones(N - 1)], [0, -1], shape=(N, N), format="csr")
        self.H = sparse.kron(N * (diff.T @ diff), array(self.G), format="csr")

    def decode(self, i, x):
        p = self.p
        if i == self.N:
            return p.hq, x.reshape_as(p.ue)
        return p.chart.decode(x[: self.nx]), x[self.nx :].reshape_as(p.ue)

    def init(self, continuation, record):
        p = self.p
        path = [a for a in continuation["trace"] if a.get("accepted")]
        times = np.asarray([a["s"] for a in path])
        blocks = np.asarray([a["U"] for a in path]).reshape(len(times), self.m)
        if len(times) < 2 or times[0] != 0.0 or times[-1] != 1.0 or (np.diff(times) <= 0).any():
            raise ValueError("Invalid continuation initializer path")
        xs = []
        prior = p.chart.encode(p.he)
        record["initial_nodes"] = [dict(s=0.0, h=array(p.he), U=array(p.ue))]
        for i in range(1, self.N + 1):
            s = i / self.N
            u = as64(
                np.array([np.interp(s, times, col) for col in blocks.T]), p.h0.device
            ).reshape_as(p.ue)
            h = self.r.source(s) if i < self.N else p.hq
            # Tight node equality before comparing energies on this mesh.
            # Interpolated points can meet the final tolerance while still gaining
            # noticeable energy from a small off-manifold bias in ill-conditioned problems.
            strict = min(self.r.endpoint_tol, 1e-12 * max(1.0, float(p.y.abs().max())))
            seed = u
            _, u, correction = self.r.root(
                h, u, limit=self.r.cfg["max_corrector"], tolerance=strict
            )
            record["initial_nodes"].append(
                dict(
                    s=s, h=array(h), U=array(u), interpolated_U=array(seed), corrections=correction
                )
            )
            x = p.chart.encode(h)
            if hasattr(p.chart, "unwrap"):
                x = p.chart.unwrap(x, prior)
            if float((p.chart.decode(x) - h).abs().max()) > 1e-10:
                raise Failure("invalid_history_chart")
            xs.append(u.flatten() if i == self.N else torch.cat((x, u.flatten())))
            prior = x
        return xs

    def evaluate(self, xs, derivatives=False):
        r, p = self.r, self.p
        r.work["energy_evaluations"] += 1
        z = [torch.cat((p.he, p.ue.flatten()))]
        residuals = []
        margins = []
        basis = []
        lifts = []
        rhs = []
        spectra = []
        for i, x in enumerate(xs, 1):
            h, u = self.decode(i, x)
            z.append(torch.cat((h, u.flatten())))
            margins.append(r.assess(h, u))
            e = r.endpoint(h, u) - p.y
            residuals.append(e)
            if derivatives:
                J = r.jacobian(lambda v: p.roll(*self.decode(i, v)), x)
                left, s, V, diag = spectrum(J, r.cfg)
                spectra.append(diag)
                # Row scaling gives independent, orthonormal linearized constraints.
                # All original residual coordinates remain in the merit and final tests.
                basis.append(array(V))
                rhs.append(array(-(left.T @ e) / s))
                T = x.new_zeros(self.d + self.m, len(x))
                T[-self.m :, -self.m :] = torch.eye(self.m, device=x.device, dtype=x.dtype)
                if i < self.N:
                    r.call("chart_jacobians", 0)
                    T[: self.d, : self.nx] = torch.func.jacrev(p.chart.decode)(x[: self.nx])
                lifts.append(array(T))
        z = torch.stack(z)
        delta = z.diff(dim=0)
        effort = self.N * (delta @ self.G)
        energy = float(0.5 * (delta * effort).sum())
        residual = torch.stack(residuals)
        info = dict(
            energy=energy,
            node_residual_inf=float(residual.abs().max()),
            terminal_residual_inf=float(residual[-1].abs().max()),
            residual_norm=float(residual.norm()),
            margins=margins,
        )
        if not derivatives:
            return info
        gz = effort.clone()
        gz[:-1] -= effort[1:]
        gradients = [T.T @ g for T, g in zip(lifts, array(gz), strict=True)]
        tangent = [g - V.T @ (V @ g) for g, V in zip(gradients, basis, strict=True)]
        info.update(
            stationarity_inf=float(np.max(np.abs(np.concatenate(tangent)))),
            terminal_fiber_stationarity_inf=float(np.max(np.abs(tangent[-1]))),
            spectra=spectra,
        )
        T = sparse.block_diag(lifts, format="csr")
        C = sparse.block_diag(basis, format="csr")
        H = (T.T @ self.H @ T).tocsc()
        KKT = sparse.bmat([[H, C.T], [C, None]], format="csc")
        g = np.concatenate(gradients)
        with warnings.catch_warnings():
            warnings.simplefilter("error", MatrixRankWarning)
            try:
                solution = spsolve(KKT, np.r_[-g, np.concatenate(rhs)])
            except MatrixRankWarning as exc:
                raise Failure("singular_geodesic_kkt") from exc
        if not np.isfinite(solution).all():
            raise Failure("nonfinite_geodesic_kkt")
        direction = solution[: len(g)]
        directions = [
            as64(v, z.device) for v in np.split(direction, np.cumsum([len(x) for x in xs])[:-1])
        ]
        return info, directions, float(g @ direction)

    def audit(self, xs):
        r, p = self.r, self.p
        nodes = [(p.he, p.ue)] + [self.decode(i, x) for i, x in enumerate(xs, 1)]
        record = [
            dict(s=i / self.N, h=array(h).tolist(), U=array(u).tolist())
            for i, (h, u) in enumerate(nodes)
        ]
        charts = [p.chart.encode(p.he)] + [x[: self.nx] for x in xs[:-1]]
        last = p.chart.encode(p.hq)
        charts.append(p.chart.unwrap(last, charts[-1]) if hasattr(p.chart, "unwrap") else last)
        dense = []
        peak = 0.0
        for i, ((_, u0), (_, u1)) in enumerate(zip(nodes[:-1], nodes[1:], strict=True)):
            for fraction in (0.25, 0.5, 0.75):
                h = p.chart.decode(torch.lerp(charts[i], charts[i + 1], fraction))
                u = torch.lerp(u0, u1, fraction)
                sample = dict(s=(i + fraction) / self.N)
                try:
                    residual = float((r.endpoint(h, u) - p.y).abs().max())
                    sample["residual_inf"] = residual
                    sample["margins"] = r.assess(h, u)
                except Failure as exc:
                    sample.update(
                        h=array(h), U=array(u), reason=exc.status, detail=exc.details.copy()
                    )
                    exc.details.update(nodes=record, dense_samples=[*dense, sample])
                    raise
                peak = max(peak, residual)
                dense.append(sample)
        return dict(nodes=record, dense_samples=dense, interpolation_defect=peak)

    def optimize(self, continuation, record):
        r = self.r
        xs = self.init(continuation, record)
        first = self.evaluate(xs)
        record["initial_energy"] = first["energy"]
        record["initial_residual_inf"] = first["node_residual_inf"]
        for it in range(r.cfg["geodesic_max_iter"] + 1):
            info, dx, slope = self.evaluate(xs, True)
            # Iterates need not be feasible. Keep the final candidate's numerical
            # status separately even if dense-path verification or stationarity fails.
            h, u = self.decode(self.N, xs[-1])
            target_feasible = info["terminal_residual_inf"] <= r.endpoint_tol
            r.final_info["target_feasible"] = target_feasible
            record.update(
                candidate_terminal_U=array(u),
                target_feasible=target_feasible,
                terminal_residual_inf=info["terminal_residual_inf"],
            )
            if target_feasible:
                r.last = dict(
                    s=1.0,
                    h=array(h),
                    U=array(u),
                    mesh=self.N,
                    residual_inf=info["terminal_residual_inf"],
                )
            residual = info["residual_norm"]
            threshold = r.cfg["stationarity_tol"] * max(1.0, math.sqrt(2 * max(info["energy"], 0)))
            entry = {k: v for k, v in info.items() if k not in ("spectra", "margins")}
            entry.update(iteration=it, stationarity_tolerance=threshold, backtracking=[])
            record["iterations"].append(entry)
            if (
                info["node_residual_inf"] <= r.endpoint_tol
                and info["stationarity_inf"] <= threshold
            ):
                record.update(info)
                record.update(self.audit(xs))
                if info["energy"] > first["energy"] + 1e-8 * max(1.0, first["energy"]):
                    raise Failure("geodesic_energy_above_feasible_initialization")
                return self.decode(self.N, xs[-1])
            if it == r.cfg["geodesic_max_iter"]:
                raise Failure("geodesic_iteration_limit")
            # Exact L2 penalty merit (never used as the feasibility criterion).
            # Use a penalty large enough for a linearized restoration to be descent.
            # At an already feasible point Armijo primarily tracks deformation energy.
            mu = max(1.0, 2.0 * max(slope, 0) / max(residual, 1e-15) + 1.0)
            merit = info["energy"] + mu * residual
            r.work["geodesic_iterations"] += 1
            for back in range(r.cfg["max_backtrack"]):
                a = 2.0 ** (-back)
                r.work["backtracks"] += int(back > 0)
                trial = [x + a * d for x, d in zip(xs, dx, strict=True)]
                try:
                    nxt = self.evaluate(trial)
                except Failure as exc:
                    if exc.status not in ("inadmissible", "nonfinite"):
                        raise
                    entry["backtracking"].append(dict(alpha=a, status=exc.status, **exc.details))
                    continue
                entry["backtracking"].append(
                    dict(alpha=a, energy=nxt["energy"], residual_inf=nxt["node_residual_inf"])
                )
                if (
                    nxt["energy"] + mu * nxt["residual_norm"]
                    <= merit + 1e-4 * a * min(slope - mu * residual, 0) + 1e-14
                ):
                    xs = trial
                    break
            else:
                raise Failure("geodesic_backtracking_failed")


def prepare_geodesic(r, initial):
    p, c = r.p, r.cfg
    internal = initial is None
    initial = solve(p, "continuation", c) if internal else initial
    if initial.get("method") != "continuation":
        raise ValueError("Geodesic refinement requires a continuation initialization")
    init_work = initial["work"]
    r.final_info.update(
        initialization_status=initial["status"],
        initialization_target_feasible=initial["success"],
        initialization_work=init_work,
        target_feasible=False,
        path_status="unresolved",
    )
    for k in r.work:
        r.work[k] += init_work[k]
    if internal:
        # Both solvers share the already constructed model reference.
        r.work["model_transitions"] -= 2 * len(p.pe) + len(p.ue)
    else:
        # An archived initialization counts toward total computational cost.
        r.start -= init_work["wall_seconds"]
    if initial.get("problem_hash") != p.problem_hash:
        raise ValueError("Continuation initializer used different problem data or metrics")
    if not initial["success"]:
        r.final_info["path_status"] = "continuation_initialization_failed"
        raise Failure("continuation_initialization_failed")
    reference = initial.get("reference", {})
    for k, expected in (("hE", p.he), ("hq", p.hq), ("U_E", p.ue), ("y", p.y)):
        if k not in reference or not torch.equal(as64(reference[k], p.h0.device), expected):
            raise ValueError("Continuation initializer used a different model reference")
    r.budget()
    return initial


def geodesic(r, initial):
    p, c = r.p, r.cfg
    meshes = c["mesh_intervals"]
    if (
        len(meshes) < 2
        or any(type(n) is not int or n < 2 for n in meshes)
        or any(a >= b for a, b in zip(meshes, meshes[1:]))
    ):
        raise ValueError("At least two increasing geodesic mesh interval counts are required")
    for n in meshes:
        record = dict(intervals=n, iterations=[], status="solving")
        r.meshes.append(record)
        try:
            h, u = Mesh(r, n).optimize(initial, record)
        except Failure as exc:
            record.update(status=exc.status, detail=exc.details)
            r.final_info["path_status"] = exc.status
            raise
        record["status"] = "stationary"
        r.final_info["target_feasible"] = (
            float((r.endpoint(h, u) - p.y).abs().max()) <= r.endpoint_tol
        )
        r.last = dict(s=1.0, h=array(h).tolist(), U=array(u).tolist(), mesh=n)
    a, b = r.meshes[-2:]
    energy_change = abs(b["energy"] - a["energy"]) / max(
        a["energy"], b["energy"], c["energy_floor"]
    )
    defect_ok = b["interpolation_defect"] <= c["interpolation_tol"] and (
        b["interpolation_defect"] < a["interpolation_defect"]
        or max(a["interpolation_defect"], b["interpolation_defect"]) <= r.endpoint_tol
    )
    r.final_info.update(
        energy_relative_change=energy_change,
        path_status="resolved" if energy_change <= c["energy_rtol"] and defect_ok else "unresolved",
    )
    if r.final_info["path_status"] != "resolved":
        raise Failure("geodesic_mesh_unresolved")
    return h, u
