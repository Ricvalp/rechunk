"""Paired physical Push-T continuations for an illustrative validation example."""

import numpy as np

from rechunk.artifacts import digest, read
from rechunk.environments import verified_demo_env, verify_branch

from .common import execute, physical_errors, wrapped


def select_validation_contact_anchor(ds, *, K=8, H=64):
    """Use the original trajectories and the independent validation contact replay only."""
    if ds.task != "pusht" or min(K, H) < 1:
        raise ValueError(
            "The recorded contact rule requires Push-T and positive horizons"
        )
    directory = ds.root / "development_diagnostics" / "contact_timing"
    plan, traces = read(directory / "plan.json"), read(directory / "traces.json")
    if (
        plan["split"] != "validation"
        or plan["dataset_hash"] != ds.dataset_hash
        or plan["split_hash"] != ds.split_hash
        or traces["plan_hash"] != digest(plan)
    ):
        raise ValueError("Validation contact traces do not match this original split")
    contact = {
        r["episode_id"]: r["simulated_under_command"] for r in traces["episodes"]
    }
    for eid in ds.split["validation"]:
        ep = ds.episode(eid)
        # Leave four later observations after the longest plotted target. The
        # demonstration-only motion check uses a fixed 16-tick interval from q.
        for t in range(K, len(ep.obs) - K - max(H + 4, 16), K):
            q = t + K
            motion = float(np.linalg.norm(ep.obs[q + 16, 2:4] - ep.obs[q, 2:4]))
            if contact[eid][t] > 0 and motion >= 5.0:
                return {
                    "episode_id": eid,
                    "t": t,
                    "q": q,
                    "max_H": H,
                    "K": K,
                    "split": "validation",
                    "selection_uses_model_outcomes": False,
                    "recorded_rows": len(ep.obs),
                    "recorded_command_contact": contact[eid][t],
                    "recorded_block_displacement_q_to_q_plus_16_px": motion,
                    "selection_rule": "First validation ID, then earliest positive K-spaced t with measured contact under recorded a[t], at least four spare rows after q+H and at least 5 px net recorded block displacement q..q+16.",
                    "contact_replay_plan_hash": traces["plan_hash"],
                }
    raise ValueError(
        "No validation anchor satisfies the declared recorded contact/motion rule"
    )


def _native_commands(x, name):
    arr = np.asarray(x, dtype=np.float64)
    if (
        arr.ndim != 2
        or arr.shape[1] != 2
        or len(arr) == 0
        or not np.isfinite(arr).all()
        or np.any((arr < 0) | (arr > 512))
    ):
        raise ValueError(
            f"{name} must contain finite projected native Push-T targets [time,2]"
        )
    return arr


def replay_corrective_example(
    ds, episode_id, t, artificial_prefix, optimized_commands, *, follow_steps=0
):
    """Execute the expert, unchanged and corrected schedules from one verified anchor.

    Physical states include the initial o[t]. Issued commands and infos start
    with a[t]. A terminated schedule has its measured length and no padded poses.
    """
    if ds.task != "pusht" or episode_id not in ds.split["validation"]:
        raise ValueError(
            "Corrective example replay requires an original Push-T validation episode"
        )
    if any(
        isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer))
        for v in (episode_id, t, follow_steps)
    ):
        raise ValueError("Episode ID, anchor and follow_steps must be integer clocks")
    prefix = _native_commands(artificial_prefix, "artificial_prefix")
    optimized = _native_commands(optimized_commands, "optimized_commands")
    ep = ds.episode(episode_id)
    K, B = len(prefix), len(optimized)
    q, end = t + K, t + K + B + follow_steps
    if t < 0 or follow_steps < 0 or end >= len(ep.obs):
        raise ValueError("An expert successor is required for every compared command")
    reference = ep.obs[t : end + 1]
    expert = ep.actions[t:end]
    follow = ep.actions[q + B : end]
    commands = {
        "expert": expert,
        "unchanged": np.concatenate((prefix, expert[K:])),
        "optimized": np.concatenate((prefix, optimized, follow)),
    }
    evidence = verify_branch(ds, episode_id, t)
    if not evidence["source_a_verified"]:
        raise ValueError(f"Source-A anchor verification failed: {evidence['reason']}")
    branches = {}
    native_steps = evidence["native_steps"]
    for label, schedule in commands.items():
        env = verified_demo_env(ds, episode_id, t, evidence)
        try:
            at_t = env.state.copy()
            initial_velocity = env.diagnostic_velocity()
            pre, pre_u, pre_infos = execute(env, schedule[:K])
            at_q = env.diagnostic_velocity() if len(pre) == K else None
            states = [at_t[None], pre]
            issued = [pre_u]
            infos = list(pre_infos)
            if not env.done:
                post, post_u, post_infos = execute(env, schedule[K:])
                states.append(post)
                issued.append(post_u)
                infos.extend(post_infos)
            native, actions = np.concatenate(states), np.concatenate(issued)
        finally:
            env.close()
        if not np.array_equal(actions, schedule[: len(actions)]):
            raise ValueError(
                "Simulator command projection changed the compared schedule"
            )
        native_steps += t + len(actions)
        branches[label] = {
            "native": native,
            "issued": actions,
            "infos": infos,
            "steps": np.arange(t, t + len(native)),
            "requested_steps": len(schedule),
            "executed_steps": len(actions),
            "completed": len(actions) == len(schedule),
            "termination": infos[-1]["termination"],
            "initial_velocity": initial_velocity,
            "velocity_at_q": at_q,
            "reference_errors": physical_errors(
                ds.task, reference[: len(native)], native
            ),
        }
    ref_branch = branches["expert"]
    tol = evidence["tolerances"]
    actual = ref_branch["native"]
    coord = float(np.abs(actual[:, :4] - reference[: len(actual), :4]).max())
    angle = float(np.abs(wrapped(actual[:, 4] - reference[: len(actual), 4])).max())
    if not ref_branch["completed"] or coord > tol["coord"] or angle > tol["angle_rad"]:
        raise ValueError("Full expert replay does not reproduce the recorded reference")
    left, right = branches["unchanged"], branches["optimized"]
    for key, a, b in (
        ("shared prefix states", left["native"][: K + 1], right["native"][: K + 1]),
        (
            "initial hidden velocities",
            left["initial_velocity"],
            right["initial_velocity"],
        ),
        ("shared prefix end velocities", left["velocity_at_q"], right["velocity_at_q"]),
    ):
        if a is None and b is None:
            continue
        if (
            a is None
            or b is None
            or a.shape != b.shape
            or not np.allclose(a, b, rtol=0, atol=tol["branch"])
        ):
            raise ValueError(f"Physical branches disagree in {key}")
    return {
        "source_kind": "simulator_evaluation",
        "source": "A",
        "split": "validation",
        "task": ds.task,
        "dataset_hash": ds.dataset_hash,
        "split_hash": ds.split_hash,
        "episode_id": episode_id,
        "t": t,
        "q": q,
        "K": K,
        "B": B,
        "follow_steps": follow_steps,
        "command_dt": ds.meta["command_dt"],
        "reference": reference,
        "verification": evidence,
        "branches": branches,
        "physical_native_steps": native_steps,
        "expert_max_coordinate_error_px": coord,
        "expert_max_wrapped_angle_error_rad": angle,
        "shared_prefix_reached_q": left["velocity_at_q"] is not None,
    }
