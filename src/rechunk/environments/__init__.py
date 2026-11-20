"""Simulation is confined to initial toy collection and explicit evaluation callers."""

import copy
import numpy as np
from rechunk.data.core import TASKS


def make_env(task, seed=0):
    if task not in TASKS:
        raise ValueError(f"unknown task {task}")
    if task == "pusht":
        from .pusht import PushT

        return PushT(seed)
    from .toy import Toy

    return Toy(task, seed)


def replay(task, reset_obs, actions, seed, *, render=False):
    """Reconstruct from reset, execute *issued* actions. Output includes observation zero."""
    env = make_env(task, seed)
    if reset_obs is not None:
        env.reset_to(reset_obs)
    obs = [env.state.copy()]
    infos = []
    if render:
        env.render()
    for a in actions:
        state, reward, done, info = env.step(a)
        if not np.allclose(info["issued_action"], a, rtol=0, atol=1e-12):
            raise ValueError("replay inputs must be previously recorded issued commands")
        obs.append(state)
        infos.append({**info, "reward": reward, "diagnostic_velocity": env.diagnostic_velocity()})
        if render:
            env.render()
        if done:
            break
    return env, np.stack(obs), infos


def _error(task, first, second):
    delta = np.asarray(first, dtype=np.float64) - np.asarray(second, dtype=np.float64)
    if task == "pusht":
        angle = (delta[..., 4] + np.pi) % (2 * np.pi) - np.pi
        return float(np.abs(delta[..., :4]).max()), float(np.abs(angle).max())
    return float(np.abs(delta).max()), 0.0


def _seed_candidate(ds, i):
    # The collector tried seed == number of saved episodes. The equality between
    # recorded observations and these seeded rollouts MUST still be measured.
    return i if ds.task == "pusht" else ds.meta["generation"][i]["seed"]


def verify_branch(ds, episode_id, anchor, probe_steps=4):
    """Use two disposable replays, one rendered. Return a gate for this exact clock."""
    i, t = int(episode_id), int(anchor)
    episode = ds.episode(i)
    if not 0 <= t < len(episode.obs) - 1 or probe_steps < 1:
        raise ValueError("verification needs an anchor with a measured continuation")
    probe = min(int(probe_steps), len(episode.obs) - 1 - t)
    seed = _seed_candidate(ds, i)
    # 0.0001 coordinate units is <4 single-precision ulps near 512; 2e-6
    # radians permits float32 angle rounding. Independent doubles must match
    # much more tightly. Toy trajectories are stored in float64.
    obs_tol, angle_tol = (1e-4, 2e-6) if ds.task == "pusht" else (1e-12, 0.0)
    branch_tol = 1e-9 if ds.task == "pusht" else 1e-12
    actions = episode.actions[: t + probe]
    a, obs_a, infos_a = replay(ds.task, None, actions, seed)
    b, obs_b, infos_b = replay(ds.task, None, actions, seed, render=True)
    try:
        n = min(len(obs_a), len(obs_b))
        pose, angle = _error(ds.task, obs_a[:n], episode.obs[:n])
        repro, r_angle = _error(ds.task, obs_a[:n], obs_b[:n])
        k = n - 1
        velocity = max(
            (
                float(np.max(np.abs(x["diagnostic_velocity"] - y["diagnostic_velocity"])))
                for x, y in zip(infos_a[:k], infos_b[:k])
            ),
            default=0.0,
        )
        scores = max(
            (abs(x["reward"] - y["reward"]) for x, y in zip(infos_a[:k], infos_b[:k])), default=0.0
        )
        rng = (a.sim.np_random, b.sim.np_random) if ds.task == "pusht" else (a.rng, b.rng)
        equal_rng = copy.deepcopy(rng[0].bit_generator.state) == rng[1].bit_generator.state
        full = len(obs_a) == len(obs_b) == 1 + t + probe
        ok = bool(
            full
            and pose <= obs_tol
            and angle <= angle_tol
            and equal_rng
            and max(repro, r_angle, velocity, scores) <= branch_tol
        )
        return {
            "source_kind": "simulator_evaluation",
            "source": "A",
            "task": ds.task,
            "dataset_hash": ds.dataset_hash,
            "episode_id": i,
            "anchor": t,
            "seed": seed,
            "reset": "legacy_seed" if ds.task == "pusht" else "collection_seed",
            "source_a_verified": ok,
            "reason": None
            if ok
            else "recorded history, deterministic continuation, or rendering check failed",
            "native_steps": len(infos_a) + len(infos_b),
            "probe_steps": probe,
            "recorded_rows_compared": n,
            "full_prefix_and_probe": full,
            "max_recorded_abs_coord_error": pose,
            "max_recorded_wrapped_angle_rad": angle,
            "max_branch_coord_error": repro,
            "max_branch_wrapped_angle_rad": r_angle,
            "max_branch_velocity_error": velocity,
            "max_reward_delta": float(scores),
            "render_rng_equal": equal_rng,
            "tolerances": {"coord": obs_tol, "angle_rad": angle_tol, "branch": branch_tol},
        }
    finally:
        a.close()
        b.close()


def verified_demo_env(ds, episode_id, anchor, record=None):
    """Discard probe instances and replay to the branch point in a fresh engine."""
    if record is None:
        record = verify_branch(ds, episode_id, anchor)
    if (
        not record["source_a_verified"]
        or record["dataset_hash"] != ds.dataset_hash
        or record["episode_id"] != episode_id
        or record["anchor"] != anchor
    ):
        raise ValueError("source A is unavailable for this episode/anchor")
    episode = ds.episode(episode_id)
    env, obs, _ = replay(ds.task, None, episode.actions[:anchor], record["seed"])
    delta, angle = _error(ds.task, obs, episode.obs[: len(obs)])
    tol = record["tolerances"]
    if env.done or len(obs) != anchor + 1 or delta > tol["coord"] or angle > tol["angle_rad"]:
        env.close()
        raise ValueError("failed to restore verified branch")
    return env


def development_reference(ds, observed_flat, *, L=2, H=16, K=4, B=4, L_f=2, max_distance):
    """Source B pre-prefix alignment, with separate physical and reference clocks supplied by caller."""
    from rechunk.histories import history, valid_anchors

    best = None
    for i in ds.split["validation"]:
        e = ds.episode(i)
        for r in valid_anchors(len(e.obs), "teacher", L=L, H=H, K=K, B=B, L_f=L_f):
            hist, _ = history(e, r, L, ds.norm)
            distance = float(np.sqrt(np.mean((observed_flat - hist) ** 2)))
            candidate = (distance, i, r)
            if best is None or candidate < best:
                best = candidate
    if best is None or best[0] > max_distance:
        return None
    return {
        "source": "B",
        "pre_prefix_rms": best[0],
        "episode_id": best[1],
        "reference_anchor": best[2],
    }
