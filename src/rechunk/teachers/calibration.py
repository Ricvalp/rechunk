"""Calibration uses only original training and validation pairs; no simulator dependency."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from rechunk.artifacts import digest, read, write_json
from rechunk.histories import history
from rechunk.models.training import Windows, check_original, lineage


def teacher_config(ds, cfg):
    toy = ds.task != "pusht"
    defaults = dict(
        L=2,
        H=16,
        K=4,
        B=4,
        L_f=2,
        lambda_f=1.0,
        lambda_u=0.025,
        edit_radius=0.625 if toy else 10.0,
        optimizer="adam",
        iterations=80,
        restarts=3,
        step_size=0.04 if toy else 1.0,
        population=128,
        elite_fraction=0.125,
        initial_std_fraction=0.5,
        seed=31,
        k_neighbors=5,
        support_quantile=0.99,
        terminal_rms_max=0.25 if toy else 0.16,
        follow_rms_max=0.25 if toy else 0.16,
        absolute_floor=1e-5,
        relative_floor=0.05,
        negligible_cost=1e-5,
        geometry=toy,
        quorum=0.6,
        spread_quantile=0.99,
        calibration_cases=128,
    )
    result = {**defaults, **cfg}
    if not (0 < result["B"] <= result["H"] and 0 < result["K"] < result["H"]) or result["L_f"] < 0:
        raise ValueError("teacher requires 1 <= B <= H and 1 <= K < H and L_f >= 0")
    if result["optimizer"] not in ("cem", "adam") or result["edit_radius"] < 0:
        raise ValueError("invalid teacher optimizer or radius")
    return result


def native_residual_limits(ds, L, terminal, follow):
    """Single-feature upper budgets with all other error coordinates zero."""
    dim = ds.norm.d
    hist_dim = L * dim + 2 * (L - 1)
    scales = np.asarray(ds.norm.record["obs_std"])

    def one(r, n):
        allowance = r * np.sqrt(n)
        result = {"per_linear_coordinate": (scales * allowance).tolist()}
        if ds.task == "pusht":
            result["angle_degrees"] = float(np.rad2deg(2 * np.arcsin(min(1.0, allowance / 2))))
        return result

    return {
        "terminal_if_only_one_pose_coordinate_differs": one(terminal, hist_dim),
        "follow_if_one_coordinate_has_constant_error_across_follow_steps": one(follow, dim),
        "units": "native xy coordinates and wrapped degrees for Push-T; native position and velocity for toy",
    }


class JointSupport:
    def __init__(self, ds, L, k):
        self.norm = ds.norm
        self.k = k
        self.L = L
        self.lineage = lineage(ds)
        pairs = self.pairs(ds, ds.split["train"], fitting=True)
        if len(pairs) < k:
            raise ValueError("too few training history-command pairs for k")
        self.tree = cKDTree(pairs)
        self.scale = np.sqrt(pairs.shape[-1])

    def pairs(self, ds, ids, fitting=False):
        chunks = []
        for eid in ids:
            if fitting:
                ds.require_train(eid)
            ep = ds.episode(eid)
            obs = self.norm.obs(ep.obs)
            actions = self.norm.action(ep.actions)
            # Complete history and measured next observation only. The final
            # unpaired command and all artificial initial history slots are omitted.
            ts = np.arange(self.L - 1, len(obs) - 1)
            if len(ts):
                h = obs[ts[:, None] + np.arange(1 - self.L, 1)].reshape(len(ts), -1)
                a = actions[ts[:, None] + np.arange(1 - self.L, 1)].reshape(len(ts), -1)
                chunks.append(np.concatenate((h, a), axis=-1))
        return np.concatenate(chunks)

    def query(self, h, native_action):
        features = np.concatenate(
            (np.asarray(h), self.norm.action(np.asarray(native_action))), axis=-1
        )
        flat = features.reshape(-1, features.shape[-1])
        good = np.isfinite(flat).all(1)
        d = np.full((len(flat), 2), np.inf)
        d[good] = self.tree.query(flat[good], k=[1, self.k])[0] / self.scale
        shape = features.shape[:-1]
        return d[:, 0].reshape(shape), d[:, 1].reshape(shape)


@dataclass
class Calibration:
    support: JointSupport
    record: dict


def calibrate(ds, cfg, out_dir, predictor=None, ensemble=()):
    from rechunk.models.dynamics import forecast
    from rechunk.evaluation.common import phase

    check_original(ds)
    cfg = teacher_config(ds, cfg)
    support = JointSupport(ds, cfg["L"], cfg["k_neighbors"])
    args = {
        **lineage(ds),
        "config": cfg,
        "central_hash": getattr(predictor, "checkpoint_hash", None),
        "members": [m.checkpoint_hash for m in ensemble],
        "task": ds.task,
    }
    sig = digest(args)
    path = Path(out_dir) / "teacher_calibration.json"
    if path.exists():
        record = read(path)
        if record["signature"] != sig:
            raise ValueError("calibration parent or parameters changed; use a new destination")
        return Calibration(support, record)
    val = support.pairs(ds, ds.split["validation"])
    distances = support.tree.query(val, k=[1, cfg["k_neighbors"]])[0] / support.scale
    record = {
        **args,
        "signature": sig,
        "training_pairs": support.tree.n,
        "validation_pairs": len(val),
        "support_max": float(np.quantile(distances[:, 1], cfg["support_quantile"])),
        "support_quantiles": {
            str(q): np.quantile(distances, q, axis=0).tolist() for q in (0.5, 0.9, 0.95, 0.99)
        },
        "normalized_terminal_max": cfg["terminal_rms_max"],
        "normalized_follow_max": cfg["follow_rms_max"],
        "native_scales": ds.norm.record,
        "spread_max_by_step": None,
        "native_residual_limits": native_residual_limits(
            ds, cfg["L"], cfg["terminal_rms_max"], cfg["follow_rms_max"]
        ),
        "native_endpoint_interpretation": "At normalized RMS r, a single standardized coordinate can have error up to r*sqrt(number of coordinates); multiply by its recorded scale. Angle chord length equals 2*sin(abs(wrapped angle)/2). These are aggregate residual limits.",
    }
    if ensemble:
        if predictor is None:
            raise ValueError("ensemble calibration must measure the actual central predictor")
        length = cfg["K"] + cfg["B"] + cfg["L_f"]
        pool = Windows(ds, ds.split["validation"], cfg["L"], length, fitting=False)
        rng = np.random.default_rng(78291)
        ids = rng.choice(
            len(pool.table), min(cfg["calibration_cases"], len(pool.table)), replace=False
        )
        rows = []
        for i, t in pool.table[ids]:
            ep = pool.episodes[i]
            h = history(ep, t, cfg["L"], ds.norm)[0]
            a = ep.actions[t : t + length]
            img = (
                None
                if ep.images is None
                else ep.images[np.maximum(0, np.arange(t - cfg["L"] + 1, t + 1))]
            )

            def safe_prediction(model):
                try:
                    return forecast(ds, model, h, a, img)["obs"]
                except (FloatingPointError, np.linalg.LinAlgError):
                    return np.full((length, ds.norm.d), np.nan)

            central = safe_prediction(predictor)
            pred = np.stack([safe_prediction(m) for m in ensemble])
            disagreement = np.sqrt(pred.var(axis=0).mean(-1))
            truth = ds.norm.obs(ep.obs[t + 1 : t + 1 + length])
            rows.append(
                {
                    "episode_id": int(ep.id),
                    "t": int(t),
                    "phase": phase(ds.task, ep, t),
                    "spread": disagreement.tolist(),
                    "central_error": np.sqrt(((central - truth) ** 2).mean(-1)).tolist(),
                    "member_errors": np.sqrt(((pred - truth) ** 2).mean(-1)).tolist(),
                }
            )
        invalid = sum(not np.isfinite(r["spread"] + r["central_error"]).all() for r in rows)
        if invalid:
            record["spread_calibration_failure"] = {
                "nonfinite_cases": int(invalid),
                "attempted_cases": len(rows),
            }
        else:
            record["spread_max_by_step"] = np.quantile(
                [r["spread"] for r in rows], cfg["spread_quantile"], axis=0
            ).tolist()
        record["disagreement_validation"] = rows
    write_json(path, record)
    return Calibration(support, record)
