"""Matched, native-clock policy rollouts. No world model is loaded here."""

import time

import numpy as np
import torch

from rechunk.environments import make_env
from .common import policy_features


def synchronize(device):
    if str(device).startswith("cuda"):
        torch.cuda.synchronize(device)


def rollout(ds, policy, cfg, seed, magnitude, M, *, cache_mode="native"):
    env = make_env(ds.task, int(seed))
    try:
        return _run(ds, env, policy, cfg, seed, magnitude, M, cache_mode)
    finally:
        env.close()


def _run(ds, env, policy, cfg, seed, magnitude, M, cache_mode):
    L, H, K = [cfg[k] for k in ("L", "H", "K")]
    observations = [np.asarray(env.reset(int(seed))).copy()]
    actions, intended, calls, infos, contacts = [], [], [], [], []
    cache = stale = None
    # Independent noise and direction streams, paired across methods and conditions.
    rng = np.random.default_rng([int(seed), cfg["seed"], 872])
    angle = np.random.default_rng([int(seed), 974]).uniform(0, 2 * np.pi)
    direction = np.array([np.cos(angle), np.sin(angle)])
    pulse_start = None
    scores, clearances, plan_edits = [], [], []
    limit = min(cfg.get("episode_steps", env.max_steps), env.max_steps)
    device = cfg.get("evaluation_device", "cpu")
    # Warm the kernel using a separate noise array. Sampling always accepts explicit noise.
    context = policy_features(ds, observations, actions, L)
    stop = "timeout"
    try:
        warm = policy.sample(context, None, np.zeros((H, 2), dtype="float32"), M)
        if not np.isfinite(warm).all():
            stop = "invalid_action"
    except FloatingPointError:
        stop = "invalid_action"
    synchronize(device)
    while len(actions) < limit and stop != "invalid_action":
        context = policy_features(ds, observations, actions, L)
        noise = rng.normal(size=(H, 2)).astype("float32")
        input_cache = (
            {"native": cache, "absent": None, "stale": stale}[cache_mode]
            if policy.cfg["method"] in ("R", "R+C", "R+E")
            else None
        )
        synchronize(device)
        start = time.perf_counter_ns()
        try:
            chunk = np.asarray(policy.sample(context, input_cache, noise, M))
        except FloatingPointError:
            stop = "invalid_action"
            break
        synchronize(device)
        ms = (time.perf_counter_ns() - start) * 1e-6
        if not np.isfinite(chunk).all():
            stop = "invalid_action"
            break
        if cache is not None:
            plan_edits.append(float(np.linalg.norm(chunk[: H - K] - cache, axis=-1).mean()))
        calls.append(
            dict(
                t=len(actions),
                chunk=chunk,
                cache=input_cache,
                latency_ms=ms,
                generation_evaluations=M,
            )
        )
        stale, cache = cache, chunk[K:].copy()
        for command in chunk[:K]:
            t = len(actions)
            pulse = pulse_start is not None and pulse_start <= t < pulse_start + 4
            u = env.project(command + (magnitude * direction if pulse else 0))
            x, _, done, info = env.step(u)
            observations.append(np.asarray(x).copy())
            actions.append(np.asarray(info["issued_action"]).copy())
            intended.append(command.copy())
            infos.append(
                {
                    k: info.get(k)
                    for k in ("termination", "success", "n_contacts", "coverage", "clearance")
                }
            )
            contact = bool(np.asarray(info.get("n_contacts", 0)).item())
            onset = contact and (not contacts or not contacts[-1])
            contacts.append(contact)
            if ds.task == "pusht":
                scores.append(float(info["coverage"]))
                trigger = onset
            else:
                clearances.append(float(info["clearance"]))
                trigger = x[0] >= -0.55
            if magnitude and pulse_start is None and t + 1 >= 4 and trigger and not done:
                pulse_start = t + 1
            if done:
                stop = "success" if info["success"] else str(info["termination"])
                break
            if len(actions) >= limit:
                break
        if done or len(actions) >= limit:
            break
    n = len(actions)
    delta = np.asarray(actions).reshape(-1, 2) - np.asarray(intended).reshape(-1, 2)
    side = [int(np.sign(x[1])) for x in observations if -0.35 < x[0] < 0.35 and abs(x[1]) >= 0.15]
    exposed = min(4, n - pulse_start) if pulse_start is not None else 0
    pulse_end = pulse_start + 4 if exposed == 4 else None
    progress = (
        scores
        if ds.task == "pusht"
        else [-float(np.linalg.norm(x[:2] - [1.1, 0])) for x in observations[1:]]
    )
    return dict(
        seed=seed,
        M=M,
        H=H,
        K=K,
        disturbance=magnitude,
        cache_mode=cache_mode,
        success=stop == "success",
        termination=stop,
        native_steps=n,
        commands_to_success=n if stop == "success" else None,
        pulse_start=pulse_start,
        pulse_end=pulse_end,
        exposed_commands=exposed,
        direction=direction,
        actual_perturbations=delta,
        exposure_status=(
            "nominal"
            if not magnitude
            else "exposed"
            if exposed
            else "success_before_trigger"
            if stop == "success"
            else "trigger_not_reached"
        ),
        recovery_steps=n - pulse_end if pulse_end is not None and stop == "success" else None,
        post_pulse_observed_steps=n - pulse_end if pulse_end is not None else None,
        remaining_budget_at_pulse_end=limit - pulse_end if pulse_end is not None else None,
        post_pulse_progress=progress[-1] - progress[pulse_end - 1]
        if pulse_end is not None
        else None,
        peak_overlap=max(scores, default=None),
        terminal_overlap=scores[-1] if scores else None,
        min_clearance=min(clearances, default=None),
        final_position_error=np.linalg.norm(observations[-1][:2] - [1.1, 0])
        if clearances
        else None,
        final_speed=np.linalg.norm(observations[-1][2:4]) if clearances else None,
        route_switches=sum(a != b for a, b in zip(side[1:], side)) if ds.task != "pusht" else None,
        mean_plan_change=np.mean(plan_edits) if plan_edits else None,
        mean_command_jump=np.linalg.norm(np.diff(actions, axis=0), axis=-1).mean()
        if n > 1
        else None,
        observations=observations,
        issued=actions,
        infos=infos,
        calls=calls,
    )
