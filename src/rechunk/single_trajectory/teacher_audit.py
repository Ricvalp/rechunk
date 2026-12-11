"""Audit-only simulator reconstruction for single-demo geometric supervision."""

import numpy as np

from rechunk.artifacts import digest
from rechunk.geometric.banks import native_errors


def _branch(pool, row, prefix, tail, *, object_contacts=False):
    e, t = row["episode_id"], row["t"]
    # Rebuild contact caches, velocities, and the 300-command native clock
    # independently for each branch. Never restore an arbitrary mid-episode pose.
    env = pool.restore(e, t - 1 if object_contacts else t)
    observer = None
    try:
        if object_contacts:
            from .collision_audit import ObjectContacts
            from .data import ANGLE_TOL, POSE_TOL, pose_error

            # Contact aligned to obs[t] happened during command t-1. Attach
            # the sensor before that command, with the original contact cache.
            if t < 1 or env.steps != t - 1 or env.done:
                raise ValueError("unavailable_predecessor")
            observer = ObjectContacts(env)
            ep = pool.episode(e)
            _, _, _, info = observer.step(ep.actions[t - 1])
            xy, angle = pose_error(env.state, ep.obs[t])
            if (
                not np.array_equal(info["issued_action"], ep.actions[t - 1])
                or xy > POSE_TOL
                or angle > ANGLE_TOL
            ):
                raise ValueError("mismatched_pre_prefix_replay")
        if env.done or env.steps != t:
            raise ValueError("unavailable_pre_prefix")
        start = digest([env.state, env.diagnostic_velocity(), env.steps])
        native_step = observer.step if observer is not None else env.step
        obs, actions = [env.state.copy()], []
        contact = [observer.touch if observer is not None else bool(env.sim.n_contact_points)]
        wall = [observer.wall] if observer is not None else None
        query = None
        cover = []
        for i, u in enumerate(np.concatenate([prefix, tail])):
            o, _, done, info = native_step(u)
            issued = np.asarray(info["issued_action"]).copy()
            if not np.array_equal(issued, u):
                raise ValueError("saved commands were not the actually executed commands")
            obs.append(o.copy())
            actions.append(issued)
            contact.append(
                observer.touch if observer is not None else bool(env.sim.n_contact_points)
            )
            if observer is not None:
                wall.append(observer.wall)
            cover.append(float(info["coverage"]))
            if i + 1 == len(prefix):
                branch_evidence = [obs, actions, contact, env.diagnostic_velocity(), env.steps]
                if observer is not None:
                    branch_evidence.append(wall)
                query = digest(branch_evidence)
            if done:
                break
        hs = [pool.history_from(obs[i - 1 : i + 1], actions[i - 1 : i]) for i in range(1, len(obs))]
        return dict(
            start_hash=start,
            query_branch_hash=query,
            history=hs,
            obs=obs,
            issued=actions,
            contact=contact,
            contact_sensor="pusher_T" if observer is not None else "aggregate_callback",
            wall_contact=wall,
            coverage=cover,
            native_steps=env.steps,
            terminal=bool(env.done),
        )
    finally:
        if observer is not None:
            observer.close()
        env.close()


def _error(pool, h, reference):
    return {
        **native_errors(pool, np.asarray(h), np.asarray(reference)),
        "full_normalized_l2": float(np.linalg.norm(np.asarray(h) - reference)),
    }


def within(errors, caps):
    return all(np.isfinite(errors[k]) and errors[k] <= v for k, v in caps.items())


def caps(c, follow=False):
    key = "follow_caps" if follow else "endpoint_caps"
    default = [3, 5, 3] if follow else [2, 3, 2]
    v = c.get("gate", {}).get(key, default)
    if isinstance(v, dict):
        return {k: v[k] for k in ("pusher_px", "block_px", "angle_deg")}
    return dict(zip(("pusher_px", "block_px", "angle_deg"), v, strict=True))


def audit_case(pool, row, result, c):
    B, K, H, Lf = result["B"], c["K"], c["H"], c["L_f"]
    ep = pool.episode(row["episode_id"])
    q = row["q"]
    count = max(H, B + Lf)
    tail = ep.actions[q : q + count]
    out = dict(
        id=row["id"],
        B=B,
        accepted=result["accepted"],
        reasons=result["reasons"],
        audit_only=True,
        physical_useful=False,
        deployment_relevant=False,
        capped_checkpoints=None,
        branches={},
        native_steps=0,
    )
    if row["applied_prefix"] is None:
        return {**out, "status": "invalid_proposal"}
    arms = [("expert", row["expert_prefix"], tail), ("unchanged", row["applied_prefix"], tail)]
    if result.get("candidate_actions") is not None:
        arms.append(
            (
                "corrected",
                row["applied_prefix"],
                np.concatenate([result["candidate_actions"], tail[B:]]),
            )
        )
    for name, prefix, commands in arms:
        try:
            br = _branch(
                pool, row, prefix, commands, object_contacts=c.get("contact_sensor") == "pusher_T"
            )
        except (ValueError, RuntimeError) as exc:
            return {**out, "status": "unavailable_branch", "detail": str(exc)}
        out["native_steps"] += br["native_steps"]
        out["branches"][name] = br
    branches = out["branches"]
    if len({br["start_hash"] for br in branches.values()}) != 1:
        raise RuntimeError("Physical pre-prefix branches disagree")
    if (
        "corrected" in branches
        and branches["corrected"]["query_branch_hash"] != branches["unchanged"]["query_branch_hash"]
    ):
        raise RuntimeError("Physical learner branches disagree at the query")
    exp, unch = branches["expert"]["history"], branches["unchanged"]["history"]
    if len(unch) < K or len(exp) < K or "predicted_query" not in result:
        return {**out, "status": "incomplete_query_or_prediction"}
    out["query_error"] = _error(pool, unch[K - 1], result["predicted_query"])
    out["physical_query_displacement"] = _error(pool, unch[K - 1], exp[K - 1])
    out["expert_recorded_query_error"] = _error(
        pool, exp[K - 1], pool.history(row["episode_id"], q)
    )
    deadlines = sorted({0, B, H, B + Lf})
    model = [result["predicted_query"], *result["unchanged_path"][1:]]
    checks = {}
    for j in deadlines:
        if len(unch) < K + j or len(model) <= j:
            continue
        err = _error(pool, unch[K + j - 1], model[j])
        checks[str(j)] = dict(error=err, pass_caps=within(err, caps(c, j > H)))
    out["capped_checkpoints"] = checks
    out["deployment_relevant"] = bool(
        not result["outside_prefix_domain"]
        and len(checks) == len(deadlines)
        and all(v["pass_caps"] for v in checks.values())
    )
    for name, br in branches.items():
        hs = br["history"]
        br["physical_errors"] = {
            str(j): _error(pool, hs[K + j - 1], exp[K + j - 1])
            for j in deadlines
            if K + j <= min(len(exp), len(hs))
        }
    if len(exp) < K + B or len(unch) < K + B:
        return {**out, "status": "terminated_before_endpoint"}
    out["expert_recorded_endpoint_error"] = _error(
        pool, exp[K + B - 1], pool.history(row["episode_id"], q + B)
    )
    if "corrected" not in branches:
        return {**out, "status": "no_bounded_solver_candidate"}
    a = branches["corrected"]["physical_errors"]
    b = branches["unchanged"]["physical_errors"]
    if str(B) not in a:
        return {**out, "status": "corrected_terminated_before_endpoint"}
    x, y = a[str(B)], b[str(B)]
    # Require observable physical benefit and check that block pose does not get worse.
    sufficient = (
        y["full_normalized_l2"] > 1e-8
        and x["full_normalized_l2"] <= (1 - c["min_improvement"]) * y["full_normalized_l2"]
    )
    block_gain = x["block_px"] <= y["block_px"] - 1 or x["angle_deg"] <= y["angle_deg"] - 0.5
    block_safe = x["block_px"] <= y["block_px"] + 1 and x["angle_deg"] <= y["angle_deg"] + 0.5
    out["physical_useful"] = bool(result["accepted"] and sufficient and block_gain and block_safe)
    return {**out, "status": "compared"}
