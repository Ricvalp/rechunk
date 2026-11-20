"""Verified, evaluation-only physical branches. The reference clock may differ from simulation."""

from __future__ import annotations

from dataclasses import dataclass
from collections import deque
import numpy as np

from rechunk.data import history
from rechunk.environments import make_env, replay, verify_branch, verified_demo_env
from rechunk.models import diagnostic_model, forecast
from rechunk.teachers import build_candidate
from .common import execute, measured_history, phase, physical_errors, policy_features


@dataclass
class Branch:
    open_env: object
    observations: np.ndarray
    issued: np.ndarray
    history: np.ndarray
    chunk: np.ndarray
    cache: object
    eid: int
    t: int
    clock: int
    source: str
    evidence: dict
    initial_rgb: object = None


def starting_point(ds, proposal, sampler, cfg, case_seed, references):
    eid, t = int(proposal["episode_id"]), int(proposal["t"])
    L, H, K = [cfg[k] for k in ("L", "H", "K")]
    result = verify_branch(ds, eid, t)
    ep = ds.episode(eid)
    if result["source_a_verified"]:

        def reopen():
            return verified_demo_env(ds, eid, t, result)

        return Branch(
            reopen,
            ep.obs[: t + 1],
            ep.actions[:t],
            history(ep, t, L, ds.norm)[0],
            np.asarray(proposal["chunk"], dtype=float),
            proposal["source_cache"],
            eid,
            t,
            t,
            "A",
            result,
            None if ep.images is None else ep.images[t - L + 1 : t + 1],
        ), None
    # Source B. Select the demonstration clock using measured pre-prefix history only.
    rng = np.random.default_rng(case_seed)
    s = K * (1 + case_seed % 6)
    env = make_env(ds.task, case_seed)
    obs = [env.reset(case_seed)]
    act = []
    frames = deque(maxlen=L) if ds.task == "pusht" else None
    if frames is not None:
        frames.append(env.render().copy())
    cache = None
    try:
        for _ in range(s // K):
            chunk = sampler.sample(
                policy_features(ds, obs, act, L),
                cache,
                rng.normal(size=(H, 2)).astype("f"),
                cfg["M"],
            )
            if frames is None:
                x, u, infos = execute(env, chunk[:K])
            else:
                # Retain the actual marker-free development camera context. This
                # consumes the same K commands as the state-only starting rollout.
                x, u, infos = [], [], []
                for command in chunk[:K]:
                    ob, issued, info = execute(env, [command])
                    x.extend(ob)
                    u.extend(issued)
                    infos.extend(info)
                    frames.append(env.render().copy())
                    if env.done:
                        break
            obs.extend(x)
            act.extend(u)
            if len(x) < K or env.done:
                return None, dict(
                    status="not-run",
                    reason="development rollout terminated before branch",
                    verification=result,
                )
            cache = chunk[K:].copy()
        h, mask = measured_history(ds, obs, act, L)
        distance = np.mean((references["histories"] - h) ** 2, axis=1) ** 0.5
        i = int(distance.argmin())
        eid, t = references["ids"][i]
        evidence = dict(
            demonstration_attempt=result,
            pre_prefix_reference_rms=float(distance[i]),
            domain_limit=cfg.get("reference_rms", 0.55),
        )
        if distance[i] > evidence["domain_limit"]:
            return None, dict(
                status="not-run", reason="outside local reference domain", verification=evidence
            )
        chunk = sampler.sample(
            np.concatenate((h, mask)), cache, rng.normal(size=(H, 2)).astype("f"), cfg["M"]
        )
    finally:
        env.close()

    def reopen():
        return replay(ds.task, None, act, case_seed)[0]

    # Two independently replayed starts, a disposable rendering-on/off probe, incl. hidden diagnostics.
    probes = []
    for render in (False, True):
        p, trace, _ = replay(ds.task, None, act, case_seed, render=render)
        try:
            diagnostics = p.diagnostics() if hasattr(p, "diagnostics") else {}
            if render:
                p.render()
            end, u, _ = execute(p, chunk[: min(4, K)])
            probes.append((np.asarray(trace), end, u, diagnostics))
        finally:
            p.close()
    exact = all(
        np.allclose(a, b, rtol=0, atol=1e-7) for a, b in zip(probes[0][:3], probes[1][:3])
    ) and np.allclose(probes[0][0], obs, rtol=0, atol=1e-7)
    for key in probes[0][3]:
        exact = exact and np.allclose(probes[0][3][key], probes[1][3][key], rtol=0, atol=1e-7)
    evidence.update(
        probe_verified=bool(exact),
        probe_tolerance=1e-7,
        reset_seed=case_seed,
        pre_prefix_commands=act,
        probe=probes[0][1],
        hidden=probes[0][3],
    )
    if not exact:
        return None, dict(
            status="invalid", reason="development branch verification failed", verification=evidence
        )
    return Branch(
        reopen,
        np.array(obs),
        np.array(act),
        h,
        chunk,
        cache,
        eid,
        t,
        s,
        "B",
        evidence,
        np.stack(frames) if frames is not None else None,
    ), None


def reference_bank(ds, cfg, split):
    ids, histories = [], []
    for eid in ds.split[split]:
        ep = ds.episode(int(eid))
        end = min(
            len(ep.obs) - cfg["K"] - cfg["H"], len(ep.obs) - 1 - cfg["K"] - cfg["B"] - cfg["L_f"]
        )
        for t in range(cfg["L"] - 1, end + 1):
            ids.append((int(eid), t))
            histories.append(history(ep, t, cfg["L"], ds.norm)[0])
    return dict(ids=ids, histories=np.asarray(histories))


def metric(ds, b, cfg, ep, x, u):
    K, B, L, Lf = [cfg[k] for k in ("K", "B", "L", "L_f")]
    if len(x) < K + B + Lf:
        return None
    q = b.t + K
    h, _ = measured_history(
        ds, np.concatenate((b.observations, x[: K + B])), np.concatenate((b.issued, u[: K + B])), L
    )
    target = history(ep, q + B, L, ds.norm)[0]
    end = float(np.mean((h - target) ** 2))
    follow = (
        float(
            np.mean(
                (ds.norm.obs(x[K + B :]) - ds.norm.obs(ep.obs[q + B + 1 : q + B + 1 + Lf])) ** 2
            )
        )
        if Lf
        else 0.0
    )
    return dict(
        terminal=end,
        follow=follow,
        G=end + cfg.get("lambda_f", 1.0) * follow,
        physical=physical_errors(ds.task, x[K + B - 1], ep.obs[q + B]),
    )


def model_forecast(ds, predictor, b, actions, ep, L):
    images = None
    if getattr(predictor, "visual", False):
        images = b.initial_rgb
        if images is None:
            raise ValueError("missing actual RGB context at the verified physical anchor")
    return forecast(ds, predictor, b.history, np.asarray(actions), images=images)


def checked_forecast(ds, predictor, b, actions, ep, L):
    import torch

    try:
        path = model_forecast(ds, predictor, b, actions, ep, L)
    except (FloatingPointError, np.linalg.LinAlgError, torch.linalg.LinAlgError) as exc:
        return None, str(exc)
    invalid = next((key for key, x in path.items() if not np.isfinite(x).all()), None)
    if invalid is not None:
        return None, f"non-finite {invalid} in recursive forecast"
    return path, None


def preserved_camera_context(branch):
    if branch.source != "B" or branch.initial_rgb is None:
        return None
    import base64
    import io
    from PIL import Image

    frames = []
    for rgb in branch.initial_rgb:
        buffer = io.BytesIO()
        Image.fromarray(rgb).save(buffer, format="PNG")
        frames.append(base64.b64encode(buffer.getvalue()).decode("ascii"))
    return frames


def run_branch(ds, b, cfg, ep, commands):
    env = b.open_env()
    try:
        x, u, infos = execute(env, commands)
    finally:
        env.close()
    return dict(
        native=x,
        issued=u,
        infos=infos,
        planned_steps=len(commands),
        executed_steps=len(u),
        termination=infos[-1]["termination"] if infos else None,
        metrics=metric(ds, b, cfg, ep, x, u),
    )


def audit_case(ds, b, predictor, calibration, cfg, seed, ensemble, *, legacy_cem=False):
    ep = ds.episode(b.eid)
    K, B, L, Lf = [cfg[k] for k in ("K", "B", "L", "L_f")]
    q = b.t + K
    follow = ep.actions[q + B : q + B + Lf]

    def solve(model, members):
        return build_candidate(
            ds,
            b.eid,
            b.t,
            b.chunk,
            model,
            calibration,
            cfg,
            seed,
            initial_history=b.history,
            images=b.initial_rgb,
            ensemble=members,
            legacy_cem=legacy_cem,
        )

    candidate = solve(predictor, ensemble)
    # The model-based decision is fixed before any paired outcome is read.
    solutions = {"unchanged": np.array(candidate["initial_commands"])}
    missing = {}
    if candidate["final_commands"] is None:
        missing["corrected"] = candidate.get("failure_detail", "correction unavailable")
    else:
        solutions["corrected"] = np.array(candidate["final_commands"])
    exact = None
    if ds.task != "pusht":
        exact = solve(diagnostic_model(ds, "exact", L=L), ())
        if exact["final_commands"] is None:
            missing["exact"] = exact.get("failure_detail", "exact optimizer unavailable")
        else:
            solutions["exact"] = np.array(exact["final_commands"])
    branches = {}
    for name, correction in solutions.items():
        if not np.isfinite(b.chunk[:K]).all() or not np.isfinite(correction).all():
            missing[name] = "branch requires non-finite issued commands"
            continue
        commands = np.concatenate((b.chunk[:K], correction, follow))
        result = run_branch(ds, b, cfg, ep, commands)
        central, failure = checked_forecast(ds, predictor, b, commands, ep, L)
        result["predicted"] = None if central is None else central["native"]
        if central is None:
            result.update(forecast_status="unavailable", forecast_failure=failure, errors=None)
        elif len(result["native"]):
            result["errors"] = physical_errors(
                ds.task, result["native"], central["native"][: len(result["native"])]
            )
        branches[name] = result
    base = branches.get("unchanged", {})
    corrected = branches.get("corrected", {})
    actual = (
        base["metrics"]["G"] - corrected["metrics"]["G"]
        if base.get("metrics") and corrected.get("metrics")
        else None
    )
    predicted = candidate["predicted_gain"]
    status = "completed"
    details = {}
    if "corrected" in missing or "unchanged" in missing:
        status = "partial"
        details = {"reason": "correction_unavailable", "missing_branches": missing}
    elif missing:
        details = {"missing_branches": missing}
    return dict(
        episode_id=b.eid,
        reference_time=b.t,
        physical_time=b.clock,
        source=b.source,
        verification=b.evidence,
        phase=phase(ds.task, ep, b.t),
        initial=b.observations[-1],
        reference=ep.obs[b.t : b.t + K + B + Lf + 1],
        pre_observations=b.observations[-L:],
        pre_issued=b.issued[-(L - 1) :] if L > 1 else [],
        source_cache=b.cache,
        initial_rgb_png=preserved_camera_context(b),
        candidate=candidate,
        exact_diagnostic=exact,
        branches=branches,
        prefix_errors=physical_errors(ds.task, base["native"][K - 1], base["predicted"][K - 1])
        if len(base.get("native", [])) >= K and base.get("predicted") is not None
        else None,
        delta_pred=predicted,
        delta_actual=actual,
        status=status,
        **details,
    )
