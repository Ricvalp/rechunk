"""Validation illustrations of constrained corrective optimization on a frozen predictor."""

import numpy as np
import torch

from rechunk.artifacts import serial
from rechunk.data import history, project
from rechunk.evaluation.common import physical_errors
from rechunk.models.dynamics import rollout, tensor
from rechunk.models.training import check_original, lineage
from .calibration import teacher_config
from .candidates import _native
from .optimization import Objective, feasibility, optimize


def _artificial_chunk(ds, expert, K, seed, amplitude):
    """A horizon-independent smooth perturbation in native command coordinates."""
    rng = np.random.default_rng(seed)
    heading, phase = rng.uniform(-np.pi, np.pi, size=2)
    j = np.arange(len(expert), dtype=np.float64)
    # Ramp to full amplitude during the shared prefix. A gentle change in heading
    # keeps the unused part of the artificial plan smooth across the decision time.
    ramp = np.sin(0.5 * np.pi * np.minimum((j + 1) / K, 1)) ** 2
    angle = heading + 0.35 * np.sin(2 * np.pi * j / 32 + phase)
    offset = amplitude * ramp[:, None] * np.column_stack((np.cos(angle), np.sin(angle)))
    chunk = project(ds.task, expert.astype(np.float64) + offset)
    return chunk, {
        "method": "recorded expert commands plus a smooth seeded offset, then native projection",
        "heading_radians": heading,
        "phase_radians": phase,
        "rotation_amplitude_radians": 0.35,
        "rotation_period_commands": 32,
        "requested_offset": offset,
        "applied_offset": chunk - expert,
    }


def _configuration(ds, predictor, H, K, B, L_f, overrides):
    # Production labels require B<=K. This diagnostic also illustrates longer
    # correction windows by invoking the same objective and optimizer directly.
    for name, v in {"H": H, "K": K, "B": B, "L_f": L_f}.items():
        if isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer)):
            raise ValueError(f"{name} must be an integer")
    if not (0 < K < H and 0 < B <= H and 0 <= L_f <= H - B):
        raise ValueError("Require 0<K<H, 0<B<=H and 0<=L_f<=H-B")
    defaults = teacher_config(ds, {})
    settings = {
        k: defaults[k]
        for k in (
            "optimizer",
            "iterations",
            "restarts",
            "step_size",
            "population",
            "elite_fraction",
            "initial_std_fraction",
            "lambda_f",
            "lambda_u",
            "edit_radius",
        )
    }
    if overrides:
        unknown = set(overrides) - settings.keys()
        if unknown:
            raise ValueError(f"Unknown visualization optimizer settings: {sorted(unknown)}")
        settings.update(overrides)
    if settings["optimizer"] not in ("adam", "cem"):
        raise ValueError("optimizer must be adam or cem")
    for name in ("iterations", "restarts", "population"):
        v = settings[name]
        if isinstance(v, bool) or not isinstance(v, (int, np.integer)) or v < 1:
            raise ValueError(f"{name} must be a positive integer")
    for name in ("step_size", "initial_std_fraction", "lambda_f", "lambda_u", "edit_radius"):
        if not np.isfinite(settings[name]) or settings[name] < 0:
            raise ValueError(f"{name} must be finite and nonnegative")
    if not 0 < settings["elite_fraction"] <= 1:
        raise ValueError("elite_fraction must be in (0, 1]")
    return dict(L=predictor.L, H=H, K=K, B=B, L_f=L_f, **settings)


def build_visual_example(
    ds,
    predictor,
    episode_id,
    t,
    *,
    H,
    B,
    K=8,
    L_f=2,
    seed=31,
    amplitude=30.0,
    proposal=None,
    proposal_source=None,
    optimizer_config=None,
):
    """Optimize B commands starting at q=t+K. Return JSON-ready native timelines.

    Real poses and both corrected/unchanged modeled paths cover [t, q+H].
    A policy proposal keeps its native length independently of target H. Command s produces
    pose s+1. The production terminal-history objective is evaluated at q+B,
    and its fixed follow-through ends at q+B+L_f. Later poses are forecasts.
    """
    check_original(ds)
    for name, value in (("episode_id", episode_id), ("t", t), ("seed", seed)):
        if (
            isinstance(value, (bool, np.bool_))
            or not isinstance(value, (int, np.integer))
            or value < 0
        ):
            raise ValueError(f"{name} must be a nonnegative integer")
    if episode_id not in ds.split["validation"]:
        raise ValueError("A corrective visualization requires an original validation episode")
    if predictor.task != ds.task or predictor.lineage != lineage(ds):
        raise ValueError("Predictor and validation dataset lineage differ")
    if predictor.training or any(p.requires_grad for p in predictor.parameters()):
        raise ValueError("Select a frozen evaluation-mode predictor")
    cfg = _configuration(ds, predictor, H, K, B, L_f, optimizer_config)
    ep = ds.episode(int(episode_id))
    L, q = predictor.L, t + K
    rejoin, end = q + B, q + H
    follow_end = rejoin + L_f
    if t < L - 1 or end >= len(ep.obs) or end > len(ep.actions):
        raise ValueError("Validation anchor lacks complete observed history or measured successors")
    expert = np.asarray(ep.actions[t:end])
    truth = np.asarray(ep.obs[t : end + 1])
    if not np.isfinite(truth).all() or not np.isfinite(expert).all():
        raise ValueError("Recorded poses and issued commands must be finite")
    if (proposal is None) != (proposal_source is None):
        raise ValueError("Supply a policy proposal and its source together")
    if proposal is None:
        if not np.isfinite(amplitude) or amplitude < 0:
            raise ValueError("Artificial offset amplitude must be finite and nonnegative")
        plan, construction = _artificial_chunk(ds, expert[:H], K, seed, amplitude)
        plan_key = "artificial_chunk"
        source_fields = {"artificial_construction": construction, "amplitude": amplitude}
        step_key = "artificial"
    else:
        plan = np.asarray(proposal)
        if plan.ndim != 2 or plan.shape != (proposal_source["H"], 2) or len(plan) < K:
            raise ValueError(
                "Policy proposal must contain its full native horizon and at least K actions"
            )
        if not np.isfinite(plan).all() or not np.allclose(
            plan, project(ds.task, plan), rtol=0, atol=1e-6
        ):
            raise ValueError("Policy proposal must contain finite projected native commands")
        plan_key = "proposal_chunk"
        source_fields = {"proposal_source": proposal_source}
        step_key = "proposal"
    h = tensor(history(ep, t, L, ds.norm)[0], predictor.origin)[None]
    images = None
    if getattr(predictor, "visual", False):
        if ep.images is None:
            raise ValueError("Visual predictor requires original RGB at the anchor")
        images = ep.images[t - L + 1 : t + 1][None]

    with torch.no_grad():
        start = predictor.start(h, images)
        old_plan = rollout(predictor, start, ds.norm.action(tensor(plan, h)[None]))
        post_prefix = old_plan[K - 1]
        expert_B = tensor(ep.actions[q:rejoin], h)[None]
        follow = tensor(ep.actions[rejoin:follow_end], h)[None]
        reference_h = tensor(history(ep, rejoin, L, ds.norm)[0], h)[None]
        reference_y = tensor(ds.norm.obs(ep.obs[rejoin + 1 : follow_end + 1]), h)[None]
    objective = Objective(
        ds, predictor, post_prefix, expert_B, follow, reference_h, reference_y, cfg
    )
    with torch.enable_grad():
        best, work = optimize(objective, int(seed))

    poses = {"expert": truth}
    costs, histories = {}, {}
    with torch.no_grad():
        prefix = _native(ds, predictor, old_plan[:K])
        poses[plan_key] = np.concatenate((truth[:1], _native(ds, predictor, old_plan)))
        after_follow = ds.norm.action(tensor(ep.actions[follow_end:end], h)[None])
        for name, setting, u in (
            ("uncorrected", "initial", expert_B),
            ("optimized", "final", best),
        ):
            cost, scored = objective(u, return_traj=True)
            remainder = rollout(predictor, scored[-1], after_follow)
            poses[name] = np.concatenate(
                (truth[:1], prefix, _native(ds, predictor, scored + remainder))
            )
            costs[setting] = {k: float(v.item()) for k, v in cost.items()}
            histories[name] = scored[B - 1].h[0].cpu().numpy()
        snapshots = []
        for item in work["intermediate"]:
            cost, path = objective(tensor(item["actions"], h)[None], return_traj=True)
            snapshots.append(
                {
                    "iteration": item["iteration"],
                    "actions": item["actions"],
                    "observation_steps": np.arange(q, follow_end + 1),
                    "poses": np.concatenate((prefix[-1:], _native(ds, predictor, path))),
                    "objective": {k: float(v.item()) for k, v in cost.items()},
                }
            )
        legal, edit = feasibility(ds.task, best, expert_B, cfg["edit_radius"])
    if any(not np.isfinite(p).all() for p in poses.values()) or any(
        not np.isfinite(list(c.values())).all() for c in costs.values()
    ):
        raise FloatingPointError(
            "Nonfinite model prediction or corrective objective in visualization"
        )
    target = np.concatenate((best[0].detach().cpu().numpy(), ep.actions[rejoin:end]))
    prefix_commands = plan[:K]
    commands = {
        "expert": expert,
        plan_key: plan,
        "prefix": prefix_commands,
        "uncorrected": np.concatenate((prefix_commands, ep.actions[q:end])),
        "optimized": np.concatenate((prefix_commands, target)),
        "target": target,
    }
    steps = np.arange(t, end + 1)
    physical = {
        name: physical_errors(
            ds.task,
            truth[rejoin - t : follow_end - t + 1],
            poses[name][rejoin - t : follow_end - t + 1],
        )
        for name in ("uncorrected", "optimized")
    }
    solver = {
        k: work[k]
        for k in (
            "trace",
            "forward_transitions",
            "backward_transitions",
            "projected_commands",
            "proposed_commands",
            "projection_fraction",
            "return_J",
            "rng_seed",
            "rng_device",
            "numerical_stop",
        )
        if k in work
    }
    return serial(
        {
            **lineage(ds),
            "task": ds.task,
            "source_split": "validation",
            "purpose": "optimization_visualization",
            "accepted": None,
            "episode_id": episode_id,
            "t": t,
            "q": q,
            "rejoin_step": rejoin,
            "follow_end_step": follow_end,
            "command_dt": ds.meta["command_dt"],
            "seed": seed,
            "checkpoint_hash": predictor.checkpoint_hash,
            "config": cfg,
            **source_fields,
            "observation_steps": steps,
            "command_steps": steps[:-1],
            f"{step_key}_observation_steps": np.arange(t, t + len(plan) + 1),
            f"{step_key}_command_steps": np.arange(t, t + len(plan)),
            "prefix_command_steps": np.arange(t, q),
            "correction_command_steps": np.arange(q, rejoin),
            "follow_command_steps": np.arange(rejoin, follow_end),
            "target_command_steps": np.arange(q, end),
            "copied_expert_suffix_steps": np.arange(rejoin, end),
            "poses": poses,
            "commands": commands,
            "objective_error_steps": np.arange(rejoin, follow_end + 1),
            "native_pose_errors": physical,
            "objectives": costs,
            "predicted_gain": costs["initial"]["G"] - costs["final"]["G"],
            "prefix_history_encoded": post_prefix.h[0].cpu().numpy(),
            "expert_rejoin_history_encoded": reference_h[0].cpu().numpy(),
            "predicted_rejoin_histories_encoded": histories,
            "feasibility": {"native_legal_margin": float(legal), "native_edit_margin": float(edit)},
            "solver": {**solver, "intermediate": snapshots},
        }
    )
