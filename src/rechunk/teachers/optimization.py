"""Correction objective and solvers share native-unit feasibility and frozen dynamics."""

import time
import math
import resource

import torch
from rechunk.data import project
from rechunk.models.dynamics import rollout


def feasible_project(task, commands, reference, radius):
    # Both native action sets are convex. Moving from the native projection towards
    # a legal expert command remains legal, including at a box or ball corner.
    legal = project(task, commands)
    delta = legal - reference
    length = delta.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    return reference + delta * torch.clamp(radius / length, max=1.0)


def feasibility(task, u, ref, radius):
    legal = torch.minimum(u, 512.0 - u).amin() if task == "pusht" else (2.5 - u.norm(dim=-1)).amin()
    edit = (radius - (u - ref).norm(dim=-1)).amin()
    return legal, edit


class Objective:
    def __init__(self, ds, model, ctx, expert, follow, reference_h, reference_y, cfg):
        self.ds, self.model, self.ctx = ds, model, ctx
        self.expert, self.follow = expert, follow
        self.reference_h, self.reference_y = reference_h, reference_y
        self.cfg = cfg
        self.transitions = 0

    def __call__(self, u, return_traj=False):
        n = len(u)
        actions = torch.cat((u, self.follow.expand(n, -1, -1)), 1)
        traj = rollout(self.model, self.ctx.expand(n), self.ds.norm.action(actions))
        self.transitions += n * actions.shape[1]
        B = u.shape[1]
        err = (traj[B - 1].h - self.reference_h).square()
        terminal = err.mean(-1)
        if self.follow.shape[1]:
            state = torch.stack([self.model.current(c.h) for c in traj[B:]], 1)
            follow_errors = (state - self.reference_y).square()
            follow = follow_errors.mean((-1, -2))
        else:
            follow = terminal * 0
        edit_sq = (self.ds.norm.action(u) - self.ds.norm.action(self.expert)).square().sum(-1)
        edit = edit_sq.mean(-1)
        G = terminal + self.cfg["lambda_f"] * follow
        J = G + self.cfg["lambda_u"] * edit
        fixed_o = max(self.model.L - B, 0) * self.model.d
        fixed_a = max(self.model.L - 1 - B, 0) * 2
        offset = self.model.L * self.model.d
        fixed = (err[:, :fixed_o].sum(-1) + err[:, offset : offset + fixed_a].sum(-1)) / err.shape[
            -1
        ]
        costs = {
            "terminal": terminal,
            "follow": follow,
            "edit": edit,
            "G": G,
            "J": J,
            "terminal_sum": err.sum(-1),
            "follow_sum": follow * self.follow.shape[1] * self.model.d,
            "edit_sum": edit_sq.sum(-1),
            "fixed_terminal_contribution": fixed,
        }
        return (costs, traj) if return_traj else costs


def optimize(obj, seed, *, legacy_cem=False):
    cfg = obj.cfg
    expert = obj.expert
    task = obj.ds.task
    model = obj.model
    if model.training or any(p.requires_grad for p in model.parameters()):
        raise ValueError("corrections require frozen, evaluation-mode predictor")
    radius = cfg["edit_radius"]
    # Original commands can carry floating-point rounding at the legal boundary.
    tol = 3e-5 if task == "pusht" else 2e-6
    if feasibility(task, expert, expert, radius)[0] < -tol:
        raise ValueError("expert initialization outside native action set")
    gen = torch.Generator(device=expert.device).manual_seed(seed)

    def noise(shape):
        return torch.randn(shape, device=expert.device, dtype=expert.dtype, generator=gen)

    best = expert.detach().clone()
    with torch.no_grad():
        best_cost = float(obj(best)["J"][0])
    if not math.isfinite(best_cost):
        raise FloatingPointError("unchanged continuation has non-finite objective")
    trace = []
    intermediate = []
    projected = 0
    proposals = 0
    backward = 0
    numerical_stop = None
    before = obj.transitions
    start = time.perf_counter()

    def consider(u, cost):
        nonlocal best, best_cost
        with torch.no_grad():
            finite = torch.isfinite(cost) & torch.isfinite(u).all((-1, -2))
            masked = cost.masked_fill(~finite, float("inf"))
            i = masked.argmin()
            if finite.any() and float(masked[i]) < best_cost:
                best, best_cost = u[i : i + 1].detach().clone(), float(masked[i])

    def projection(v):
        nonlocal projected, proposals
        p = feasible_project(task, v, expert, radius)
        projected += int(((p - v).norm(dim=-1) > tol).sum())
        proposals += v.numel() // 2
        return p

    if cfg["optimizer"] == "adam":
        n = cfg["restarts"]
        raw = expert.expand(n, -1, -1).clone()
        if n > 1:
            raw[1:] = projection(raw[1:] + radius * 0.5 * noise(raw[1:].shape))
        u = raw.requires_grad_(True)
        adam = torch.optim.Adam([u], lr=cfg["step_size"])
        for step in range(cfg["iterations"]):
            adam.zero_grad()
            try:
                values = obj(u)["J"]
            except (FloatingPointError, torch.linalg.LinAlgError) as exc:
                if torch.equal(best, expert):
                    raise
                numerical_stop = str(exc)
                break
            consider(u, values)
            finite = torch.isfinite(values)
            if not finite.any():
                if torch.equal(best, expert):
                    raise FloatingPointError("all optimizer restart objectives are non-finite")
                numerical_stop = (
                    "all restart costs non-finite, retained previous feasible incumbent"
                )
                break
            # Keep the normal reduction exactly the same for a finite batch.
            (values.sum() if finite.all() else values[finite].sum()).backward()
            finite_grad = torch.isfinite(u.grad).all(dim=(-2, -1)) & finite
            if not finite_grad.any():
                if torch.equal(best, expert):
                    raise FloatingPointError("no restart has a finite action gradient")
                numerical_stop = (
                    "all action gradients non-finite, retained previous feasible incumbent"
                )
                break
            if not finite_grad.all():
                u.grad[~finite_grad] = 0
                with torch.no_grad():
                    u[~finite_grad] = best
            backward += n * (cfg["B"] + cfg["L_f"])
            gn = float(u.grad.norm(dim=(-2, -1)).mean())
            adam.step()
            with torch.no_grad():
                u.copy_(projection(u))
            trace.append({"iteration": step, "best_J": best_cost, "gradient_norm": gn})
            if step in {0, cfg["iterations"] // 2, cfg["iterations"] - 1}:
                intermediate.append(
                    {
                        "iteration": step,
                        "actions": best[0].cpu().tolist(),
                        "trial_actions": u[0].detach().cpu().tolist(),
                    }
                )
        if numerical_stop is None:
            with torch.no_grad():
                consider(u, obj(u)["J"])
    else:
        n = cfg["population"]
        elites = max(2, int(cfg["elite_fraction"] * n))
        if elites > n or n < 3:
            raise ValueError(
                "CEM needs at least three samples and no more elites than its population"
            )
        mean = expert.clone()
        initial_std = torch.full_like(mean, radius * cfg["initial_std_fraction"])
        std = initial_std.clone()
        with torch.no_grad():
            for step in range(cfg["iterations"]):
                u = projection(mean + std * noise((n, *mean.shape[1:])))
                u[0] = expert[0]
                # The expert and running best initially coincide. Two copies can
                # occupy the entire elite set in a small-compute comparison.
                seed_count = 1
                if legacy_cem or not torch.equal(best, expert):
                    u[1] = best[0]
                    seed_count = 2
                values = obj(u)["J"]
                consider(u, values)
                finite = values.nan_to_num(
                    nan=float("inf"), posinf=float("inf"), neginf=float("inf")
                )
                indices = finite.argsort()[:elites]
                elite = u[indices]
                mean = elite.mean(0, keepdim=True)
                elite_std = elite.std(0, unbiased=False, keepdim=True)
                tied = bool(
                    torch.isclose(finite[indices[0]], finite[indices[-1]], rtol=1e-7, atol=1e-12)
                )
                if legacy_cem:
                    std = elite_std.clamp_min(1e-5)
                    recovery = 0
                else:
                    # A tied elite objective does not support variance contraction.
                    # Recover collapsed coordinates from the specified start scale.
                    flat = elite_std <= initial_std * 1e-6
                    recover = torch.ones_like(flat) if tied else flat
                    std = torch.where(recover, initial_std, elite_std).clamp_min(1e-5)
                    recovery = int(recover.sum())
                trace.append(
                    {
                        "iteration": step,
                        "best_J": best_cost,
                        "mean_std": float(std.mean()),
                        "seeded_candidates": seed_count,
                        "elite_cost_tie": tied,
                        "variance_recovery_coordinates": recovery,
                    }
                )
                if step in {0, cfg["iterations"] // 2, cfg["iterations"] - 1}:
                    intermediate.append(
                        {
                            "iteration": step,
                            "actions": best[0].cpu().tolist(),
                            "trial_actions": u[-1].cpu().tolist(),
                        }
                    )
    with torch.no_grad():
        returned = float(obj(best)["J"][0])
    stats = {
        "trace": trace,
        "intermediate": intermediate,
        "projection_fraction": projected / max(proposals, 1),
        "projected_commands": projected,
        "proposed_commands": proposals,
        "forward_transitions": obj.transitions - before + 1 * (cfg["B"] + cfg["L_f"]),
        "backward_transitions": backward,
        "solver_wall_seconds": time.perf_counter() - start,
        "process_peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "return_J": returned,
        "rng_seed": seed,
        "rng_device": str(expert.device),
        "rng_state_final": gen.get_state().tolist(),
    }
    if numerical_stop is not None:
        stats["numerical_stop"] = numerical_stop
    if expert.is_cuda:
        stats["process_peak_gpu_bytes"] = torch.cuda.max_memory_allocated(expert.device)
    return best, stats
