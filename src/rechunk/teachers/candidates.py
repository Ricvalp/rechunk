"""Synthetic input comes exclusively from a frozen proposal and causal predictor."""

import collections
import json
import os
import tempfile
from pathlib import Path

import numpy as np
import torch

from rechunk.artifacts import digest, file_hash, read, serial, write_json
from rechunk.data import history, valid_anchors
from rechunk.models.dynamics import rollout, tensor
from rechunk.models.training import check_original, lineage
from .calibration import teacher_config
from .optimization import Objective, feasibility, optimize


def _native(ds, model, traj):
    hs = torch.cat([ctx.h for ctx in traj], 0)
    return ds.norm.decode_obs(model.current(hs)).detach().cpu().numpy()


def _clearance(points):
    p = points[:, :2]
    v = np.diff(p, axis=0)
    t = np.clip(-(p[:-1] * v).sum(1) / np.maximum((v * v).sum(1), 1e-20), 0, 1)
    obstacle = np.linalg.norm(p[:-1] + v * t[:, None], axis=1).min() - 0.285
    wall = np.min(np.array([1.5, 1.0]) - 0.035 - np.abs(p))
    return float(min(obstacle, wall))


def build_candidate(
    ds,
    episode_id,
    t,
    chunk_native,
    predictor,
    calibration,
    cfg,
    seed,
    *,
    initial_history=None,
    images=None,
    ensemble=(),
    legacy_cem=False,
):
    from rechunk.evaluation.common import phase, physical_errors

    check_original(ds)
    cfg = teacher_config(ds, cfg)
    L, H, K, B, F = (cfg[k] for k in ("L", "H", "K", "B", "L_f"))
    if predictor.L != L or predictor.task != ds.task:
        raise ValueError("predictor/task/history mismatch")
    if predictor.lineage is not None and predictor.lineage != lineage(ds):
        raise ValueError("wrong model training parents")
    if calibration.record["config"] != cfg or any(
        calibration.record[k] != v for k, v in lineage(ds).items()
    ):
        raise ValueError("calibration does not match teacher/dataset")
    # The analytic toy reference deliberately reuses the frozen learned-teacher
    # thresholds only for a paired diagnostic. Ordinary candidates must preserve
    # the calibrated central/member identities.
    if not predictor.evaluation_only:
        central = calibration.record["central_hash"]
        if central is not None and central != predictor.checkpoint_hash:
            raise ValueError("central predictor differs from the calibrated checkpoint")
        if calibration.record["members"] != [m.checkpoint_hash for m in ensemble]:
            raise ValueError("ensemble members differ from calibration")
    ep = ds.episode(episode_id)
    if t not in valid_anchors(len(ep.obs), "teacher", L=L, H=H, K=K, B=B, L_f=F):
        raise ValueError("incomplete teacher history, target or follow-through")
    q = t + K
    reference_start = history(ep, t, L, ds.norm)[0]
    if initial_history is None:
        h = reference_start
        if images is None and ep.images is not None and hasattr(predictor, "encoder"):
            images = ep.images[t - L + 1 : t + 1]
    else:
        h = initial_history
    h = tensor(h, predictor.origin).reshape(1, -1)
    if h.shape[-1] != predictor.flat:
        raise ValueError("teacher expects only the measured history vector, no padding-mask suffix")
    chunk = np.asarray(chunk_native, dtype=float)
    if chunk.shape != (H, 2):
        raise ValueError("one projected H-command chunk is required")
    chunk = tensor(chunk, predictor.origin)[None]
    if float(feasibility(ds.task, chunk, chunk, cfg["edit_radius"])[0]) < -3e-5:
        raise ValueError("proposal was not legally projected at emission")
    ref = tensor(ep.actions[q : q + B].copy(), h)[None]
    follow = tensor(ep.actions[q + B : q + B + F].copy(), h)[None]
    ref_h = tensor(history(ep, q + B, L, ds.norm)[0], h)[None]
    ref_y = tensor(ds.norm.obs(ep.obs[q + B + 1 : q + B + F + 1]), h)[None]
    images_b = None if images is None else np.asarray(images)[None]
    split = next(n for n, ids in ds.split.items() if episode_id in ids)

    def unavailable(reason, stage, *, pre=(), init_cost=None, old_native=None, work=None):
        prefix = _native(ds, predictor, pre) if pre else None
        prefix_good = (
            len(pre) == K
            and np.isfinite(prefix).all()
            and all(
                torch.isfinite(c.h).all() and (c.z is None or torch.isfinite(c.z).all())
                for c in pre
            )
        )
        return serial(
            {
                **lineage(ds),
                "episode_id": int(episode_id),
                "t": int(t),
                "q": int(q),
                "source_split": split,
                "source_kind": "diagnostic_candidate",
                "evaluation_only": bool(
                    predictor.evaluation_only or initial_history is not None or split != "train"
                ),
                **{k: cfg[k] for k in ("L", "H", "K", "B", "L_f")},
                "seed": int(seed),
                "anchor_history": h[0].cpu().numpy(),
                "reference_anchor_history": reference_start,
                "history": pre[-1].h[0].cpu().numpy() if prefix_good else None,
                "history_mask": [True] * (2 * L - 1) if prefix_good else None,
                "reference_history": ref_h[0].cpu().numpy(),
                "reference_query_history": history(ep, q, L, ds.norm)[0],
                "chunk": chunk[0].cpu().numpy(),
                "modeled_prefix": chunk[0, :K].cpu().numpy(),
                "cache": chunk[0, K:].cpu().numpy(),
                "reference_target": ep.actions[q : q + H],
                "reference_follow_observations": ep.obs[q + B + 1 : q + B + F + 1],
                "reference_follow_commands": ep.actions[q + B : q + B + F],
                "initial_commands": ref[0].cpu().numpy(),
                "target": None,
                "final_commands": None,
                "prefix_native": prefix,
                "unchanged_native": old_native,
                "corrected_native": None,
                "predicted_gain": None,
                "relative_gain": None,
                "phase": phase(ds.task, ep, t),
                "solver": work or {"trace": [], "intermediate": []},
                "objectives": {"initial": init_cost, "final": None},
                "support": None,
                "uncertainty": None,
                "margins": {"finite": -1.0},
                "candidate_status": "unavailable",
                "failure_stage": stage,
                "failure_detail": str(reason),
                "accepted": False,
                "rejection_reasons": ["finite", stage],
                "calibration_hash": calibration.record["signature"],
                "teacher_config_hash": digest(cfg),
                "world_model_checkpoint_hash": predictor.checkpoint_hash,
            }
        )

    if not torch.isfinite(chunk).all():
        return unavailable("frozen R generated non-finite command components", "nonfinite_proposal")
    try:
        with torch.no_grad():
            ctx = predictor.start(h, images_b)
            pre = rollout(predictor, ctx, ds.norm.action(chunk[:, :K]))
    except (FloatingPointError, torch.linalg.LinAlgError) as exc:
        return unavailable(exc, "numerical_prefix_failure")
    if any(
        not torch.isfinite(c.h).all() or (c.z is not None and not torch.isfinite(c.z).all())
        for c in pre
    ):
        return unavailable(
            "non-finite observable or latent during generated prefix", "nonfinite_prefix", pre=pre
        )
    obj = Objective(ds, predictor, pre[-1], ref, follow, ref_h, ref_y, cfg)
    try:
        best, work = optimize(obj, seed, legacy_cem=legacy_cem)
        with torch.no_grad():
            init, u_traj = obj(ref, True)
            end, c_traj = obj(best, True)
    except (FloatingPointError, torch.linalg.LinAlgError) as exc:
        base = old = None
        try:
            with torch.no_grad():
                original_cost, original_traj = obj(ref, True)
            if all(torch.isfinite(v).all() for v in original_cost.values()):
                base = {k: float(v[0]) for k, v in original_cost.items()}
                old = _native(ds, predictor, original_traj)
        except (FloatingPointError, torch.linalg.LinAlgError):
            pass
        return unavailable(
            exc,
            "numerical_optimization_failure",
            pre=pre,
            init_cost=base,
            old_native=old,
            work={
                "trace": [],
                "intermediate": [],
                "forward_transitions_completed": obj.transitions,
            },
        )
    if not torch.isfinite(best).all() or any(
        not torch.isfinite(v).all() for v in (*init.values(), *end.values())
    ):
        base = (
            {k: float(v[0]) for k, v in init.items()}
            if all(torch.isfinite(v).all() for v in init.values())
            else None
        )
        return unavailable(
            "unchanged or returned objective was non-finite",
            "nonfinite_return",
            pre=pre,
            init_cost=base,
            old_native=_native(ds, predictor, u_traj),
            work=work,
        )
    with torch.no_grad():
        init = {k: float(v[0]) for k, v in init.items()}
        end = {k: float(v[0]) for k, v in end.items()}
        legal, edit = feasibility(ds.task, best, ref, cfg["edit_radius"])
        pre_native = _native(ds, predictor, pre)
        old_native = _native(ds, predictor, u_traj)
        new_native = _native(ds, predictor, c_traj)
        all_h = torch.cat([c.h for c in [ctx] + pre + c_traj[:-1]]).cpu().numpy()
        all_a = torch.cat((chunk[0, :K], best[0], follow[0])).cpu().numpy()
        nearest, kth = calibration.support.query(all_h, all_a)
        trial_support = []
        for snap in work["intermediate"]:
            snapshot_cost, snapshot_traj = obj(tensor(snap["actions"], h)[None], True)
            snap["objectives"] = {k: float(v[0]) for k, v in snapshot_cost.items()}
            snap["predicted_native"] = _native(ds, predictor, snapshot_traj).tolist()
            trial = tensor(snap["trial_actions"], h)[None]
            tt = rollout(predictor, pre[-1], ds.norm.action(torch.cat((trial, follow), 1)))
            th = torch.cat([c.h for c in [pre[-1]] + tt[:-1]]).cpu().numpy()
            ta = torch.cat((trial, follow), 1)[0].cpu().numpy()
            distances = calibration.support.query(th, ta)[1]
            trial_support.append(
                {
                    "iteration": snap["iteration"],
                    "max_kth": float(distances.max()),
                    "supported": bool((distances <= calibration.record["support_max"]).all()),
                }
            )
        uncertainty = {}
        if ensemble:
            series = []
            gains = []
            for m in ensemble:
                try:
                    mi = m.start(h.to(m.origin), images_b)
                    mp = rollout(m, mi, ds.norm.action(chunk[:, :K].to(m.origin)))
                    mo = Objective(
                        ds,
                        m,
                        mp[-1],
                        ref.to(m.origin),
                        follow.to(m.origin),
                        ref_h.to(m.origin),
                        ref_y.to(m.origin),
                        cfg,
                    )
                    mc, mt = mo(best.to(m.origin), True)
                    base = mo(ref.to(m.origin))
                    gains.append(float((base["G"] - mc["G"])[0]))
                    series.append(torch.cat([m.current(c.h) for c in mp + mt]).cpu().numpy())
                except (FloatingPointError, torch.linalg.LinAlgError):
                    # The central candidate is still executable. Failure of a
                    # member removes empirical disagreement evidence.
                    gains.append(float("nan"))
                    series.append(np.full((K + B + F, predictor.d), np.nan))
            spread = np.sqrt(np.var(series, axis=0).mean(-1))
            uncertainty = {
                "spread": spread,
                "member_gains": gains,
                "member_trajectories_encoded": series,
            }
        physical = {}
        ref_native = ep.obs[q + B : q + B + F + 1]
        for key, forecast_native in (("initial", old_native), ("final", new_native)):
            physical[key] = {
                k: v.tolist()
                for k, v in physical_errors(ds.task, ref_native, forecast_native[B - 1 :]).items()
            }
        pre_actual = ds.norm.decode_obs(predictor.current(h))[0].cpu().numpy()
        geometry = (
            _clearance(np.vstack((pre_actual, pre_native, new_native)))
            if ds.task != "pusht"
            else None
        )
    gain = init["G"] - end["G"]
    relative = gain / max(init["G"], 1e-12)
    finite = all(
        np.isfinite(x).all()
        for x in (pre_native, new_native, old_native, kth, list(end.values()), list(init.values()))
    )
    tol = 3e-5 if ds.task == "pusht" else 2e-6
    margins = {
        "finite": 1.0 if finite else -1.0,
        "legal_actions": float(legal) + tol,
        "edit_ball": float(edit) + tol,
        "joint_support": calibration.record["support_max"] - float(np.max(kth)),
        "terminal": cfg["terminal_rms_max"] - np.sqrt(end["terminal"]),
        "follow": cfg["follow_rms_max"] - np.sqrt(end["follow"]),
        "already_adequate": init["G"] - cfg["negligible_cost"],
        "absolute_improvement": gain - cfg["absolute_floor"],
        "relative_improvement": relative - cfg["relative_floor"],
    }
    if ensemble:
        limits = calibration.record["spread_max_by_step"]
        if limits is None and "spread_calibration_failure" not in calibration.record:
            raise ValueError("disagreement rule requires independent validation calibration")
        margins.update(
            member_agreement=float(np.mean(np.asarray(gains) > 0)) - cfg["quorum"],
            ensemble_spread=(
                float(np.min(np.asarray(limits, dtype=float) - spread))
                if limits is not None
                else float("nan")
            ),
        )
        if limits is None:
            uncertainty["calibration_failure"] = calibration.record["spread_calibration_failure"]
    if cfg["geometry"] and geometry is not None:
        margins["geometry"] = geometry
    rejected = [key for key, margin in margins.items() if not np.isfinite(margin) or margin < 0]
    exact = predictor.evaluation_only
    if ep.images is not None and hasattr(predictor, "encoder"):
        latent = {
            "prefix": torch.cat([c.z[:, -1] for c in pre]).detach().cpu().numpy(),
            "corrected": torch.cat([c.z[:, -1] for c in c_traj]).detach().cpu().numpy(),
        }
    else:
        latent = None
    split = next(n for n, ids in ds.split.items() if episode_id in ids)
    return serial(
        {
            **lineage(ds),
            "episode_id": int(episode_id),
            "t": int(t),
            "q": int(q),
            "source_split": split,
            "source_kind": "diagnostic_candidate",
            "evaluation_only": bool(exact or initial_history is not None or split != "train"),
            **{k: cfg[k] for k in ("L", "H", "K", "B", "L_f")},
            "seed": int(seed),
            "reference_history": ref_h[0].cpu().numpy(),
            "anchor_history": h[0].cpu().numpy(),
            "reference_anchor_history": reference_start,
            "history": pre[-1].h[0].cpu().numpy(),
            "history_mask": [True] * (2 * L - 1),
            "reference_query_history": history(ep, q, L, ds.norm)[0],
            "history_at_q_distance": float(
                np.sqrt(np.mean((pre[-1].h[0].cpu().numpy() - history(ep, q, L, ds.norm)[0]) ** 2))
            ),
            "chunk": chunk[0].cpu().numpy(),
            "modeled_prefix": chunk[0, :K].cpu().numpy(),
            "cache": chunk[0, K:].cpu().numpy(),
            "target": np.concatenate((best[0].cpu().numpy(), ep.actions[q + B : q + H])),
            "reference_target": ep.actions[q : q + H],
            "reference_follow_observations": ep.obs[q + B + 1 : q + B + F + 1],
            "reference_follow_commands": ep.actions[q + B : q + B + F],
            "initial_commands": ref[0].cpu().numpy(),
            "final_commands": best[0].cpu().numpy(),
            "prefix_native": pre_native,
            "unchanged_native": old_native,
            "corrected_native": new_native,
            "latent": latent,
            "phase": phase(ds.task, ep, t),
            "support": {
                "nearest": nearest,
                "kth": kth,
                "threshold": calibration.record["support_max"],
                "trial_subset": trial_support,
                "command_deviation": np.linalg.norm(all_a - ep.actions[t : t + len(all_a)], axis=1),
            },
            "uncertainty": uncertainty,
            "predicted_min_clearance": geometry,
            "objectives": {"initial": init, "final": end},
            "predicted_native_errors": physical,
            "predicted_gain": gain,
            "relative_gain": relative,
            "margins": margins,
            "accepted": len(rejected) == 0,
            "rejection_reasons": rejected,
            "solver": work,
            "calibration_hash": calibration.record["signature"],
            "teacher_config_hash": digest(cfg),
            "world_model_checkpoint_hash": predictor.checkpoint_hash,
        }
    )


def _jsonlines(path, rows):
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as f:
        for row in rows:
            f.write(json.dumps(serial(row), separators=(",", ":"), allow_nan=False) + "\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(f.name, path)


def build_labels(ds, proposals, predictor, calibration, cfg, out_dir, *, ensemble=()):
    check_original(ds)
    cfg = teacher_config(ds, cfg)
    out = Path(out_dir)
    if {"development_diagnostics", "final_prediction_tests", "final_policy_tests"}.intersection(
        out.resolve().parts
    ):
        raise ValueError("training labels cannot be written to an evaluation namespace")
    if (
        not predictor.checkpoint_hash
        or predictor.lineage != lineage(ds)
        or predictor.evaluation_only
    ):
        raise ValueError(
            "production labels require a fitted frozen predictor with identical training parents"
        )
    proposal_ids = set()
    producer = None
    for p in proposals:
        if (
            p.get("source_kind") != "frozen_policy_proposal"
            or p.get("source_split") != "train"
            or p.get("method") not in ("W0", "F", "R", "DP")
            or any(p.get(k) != v for k, v in lineage(ds).items())
            or any(p.get(k) != cfg[k] for k in ("L", "H", "K"))
        ):
            raise ValueError(
                "synthetic fitting requires compatible, original-train, demonstration-only policy proposals"
            )
        ds.require_train(p["episode_id"])
        if p["t"] % cfg["K"]:
            raise ValueError("teacher proposal is not a recorded decision boundary")
        parent = p["proposal_checkpoint_hash"]
        if not parent or (producer and producer != parent):
            raise ValueError("mixed or missing frozen proposer checkpoint")
        producer = parent
        key = (p["episode_id"], p["t"], p["proposal_seed"])
        if key in proposal_ids:
            raise ValueError("duplicate proposal ID")
        proposal_ids.add(key)
    if not proposals:
        raise ValueError("no production proposals were supplied")
    out.mkdir(exist_ok=True, parents=True)
    signature = digest(
        [digest(proposals), calibration.record["signature"], predictor.checkpoint_hash, cfg]
    )
    if (out / "manifest.json").exists():
        old = read(out / "manifest.json")
        if (
            old["signature"] != signature
            or file_hash(out / old["examples"]) != old["sha256"]
            or file_hash(out / "attempts.jsonl") != old["attempts_hash"]
        ):
            raise ValueError("label destination contains different or damaged records")
        return out / "manifest.json"
    attempts = []
    counts = collections.Counter()
    funnel = collections.Counter()
    for idx, p in enumerate(proposals):
        row = build_candidate(
            ds,
            p["episode_id"],
            p["t"],
            p["chunk"],
            predictor,
            calibration,
            cfg,
            cfg["seed"] + idx,
            ensemble=ensemble,
        )
        row.update(
            {
                k: p[k]
                for k in ("proposal_seed", "source_cache", "proposal_checkpoint_hash", "chain_seed")
            }
        )
        row["source_kind"] = "model_generated_training_target"
        row["example_id"] = digest([signature, p["episode_id"], p["t"], p["proposal_seed"]])
        attempts.append(row)
        counts.update(row["rejection_reasons"])
        passed = True
        for name in row["margins"]:
            passed = passed and name not in row["rejection_reasons"]
            funnel[name] += int(passed)
    if any(r.get("candidate_status") == "unavailable" for r in attempts):
        criteria = [
            "finite",
            "legal_actions",
            "edit_ball",
            "joint_support",
            "terminal",
            "follow",
            "already_adequate",
            "absolute_improvement",
            "relative_improvement",
        ]
        if ensemble:
            criteria.extend(("member_agreement", "ensemble_spread"))
        if cfg["geometry"] and ds.task != "pusht":
            criteria.append("geometry")
        funnel = collections.Counter({name: funnel[name] for name in criteria})
    accepted = [r for r in attempts if r["accepted"]]
    _jsonlines(out / "accepted.jsonl", accepted)
    _jsonlines(out / "attempts.jsonl", attempts)
    path = out / "manifest.json"
    write_json(
        path,
        {
            **lineage(ds),
            "source_kind": "model_generated_training_target",
            "source_split": "train",
            "world_model_checkpoint_hash": predictor.checkpoint_hash,
            "proposal_checkpoint_hash": producer,
            "teacher_config_hash": digest(cfg),
            "calibration_hash": calibration.record["signature"],
            "signature": signature,
            "config": cfg,
            **{k: cfg[k] for k in ("L", "H", "K", "B", "L_f")},
            "status": "completed",
            "examples": "accepted.jsonl",
            "sha256": file_hash(out / "accepted.jsonl"),
            "attempts_hash": file_hash(out / "attempts.jsonl"),
            "count": len(accepted),
            "attempts": len(attempts),
            "attempt_episodes": len({r["episode_id"] for r in attempts}),
            "accepted_episodes": len({r["episode_id"] for r in accepted}),
            "unique_accepted_anchors": len({(r["episode_id"], r["t"]) for r in accepted}),
            "accepted_phases": dict(collections.Counter(r["phase"] for r in accepted)),
            "overlapping_rejections": dict(counts),
            "sequential_survivors": dict(funnel),
        },
    )
    return path
