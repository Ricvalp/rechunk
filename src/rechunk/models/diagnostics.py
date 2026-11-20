"""Episode-clustered forecast evaluation on immutable held-out case lists."""

from pathlib import Path

import numpy as np
import torch
from rechunk.artifacts import write_json
from rechunk.data import history
from rechunk.evaluation.common import phase, physical_errors
from .dynamics import forecast
from .training import diagnostic_model, lineage
from .visual import VisualPredictor


def _aggregates(rows):
    if not rows:
        return {}
    metrics = sorted(set(k for r in rows for k in r["metrics"]))
    result = {}
    for m in metrics:
        by_ep = {}
        for r in rows:
            if m in r["metrics"]:
                by_ep.setdefault(r["episode_id"], []).append(r["metrics"][m])
        ep_means = np.array([np.mean(v) for v in by_ep.values()])
        values = np.array([r["metrics"][m] for r in rows if m in r["metrics"]])
        worst = max((r for r in rows if m in r["metrics"]), key=lambda r: r["metrics"][m])
        result[m] = {
            "episode_mean": float(ep_means.mean()),
            "episodes": len(ep_means),
            "case_median": float(np.median(values)),
            "case_p90": float(np.quantile(values, 0.9)),
            "case_p95": float(np.quantile(values, 0.95)),
            "case_max": float(values.max()),
            "cases": len(values),
            "worst_case": worst["case_id"],
        }
    return result


def _cases(ds, split, count, seed):
    # Round-robin over shuffled episode IDs. Sample timestamps without replacement
    # and permit shortened tail forecasts; each horizon has its own denominator.
    rng = np.random.default_rng(seed)
    times = {i: rng.permutation(len(ds.episode(i).obs) - 1).tolist() for i in ds.split[split]}
    ids = []
    while len(ids) < count and any(times.values()):
        for i in rng.permutation(list(times)):
            if times[i]:
                ids.append((int(i), int(times[i].pop())))
                if len(ids) >= count:
                    break
    return ids


def evaluate_recorded(ds, model, cfg, out_dir):
    split = cfg.get("split", "validation")
    if split != "validation" and not (split == "test" and cfg.get("final_frozen")):
        raise ValueError("forecast evaluation uses validation or a frozen final test")
    if model.lineage is not None and model.lineage != lineage(ds):
        raise ValueError("checkpoint evaluation parents differ from dataset")
    horizon = sorted(
        set((1, 2, 4, 8, 10, 16, 32, cfg.get("K", 4) + cfg.get("B", 4) + cfg.get("L_f", 2)))
    )
    cases = cfg.get("cases") or _cases(
        ds, split, cfg.get("val_cases", 64), cfg.get("case_seed", 9382)
    )
    if isinstance(cases, int):
        cases = _cases(ds, split, cases, cfg.get("case_seed", 9382))
    name = cfg.get("model_name", "central")
    models = {name: model}
    if cfg.get("references", True):
        for key in ("persistence", "velocity") + (("linear",) if ds.task != "pusht" else ()):
            if key not in models:
                models[key] = diagnostic_model(ds, key, model.L)
    samples = []
    curves = []
    for case in cases:
        eid, t = (case["episode_id"], case["t"]) if isinstance(case, dict) else case
        if eid not in ds.split[split]:
            raise ValueError("case list contains an episode from a different split")
        ep = ds.episode(eid)
        n = min(max(horizon), len(ep.obs) - 1 - t)
        if n < 1:
            raise ValueError("forecast lacks measured successors")
        h = history(ep, t, model.L, ds.norm)[0]
        a = ep.actions[t : t + n]
        images = (
            None
            if ep.images is None
            else ep.images[np.maximum(0, np.arange(t - model.L + 1, t + 1))]
        )
        case_id = f"{ds.task}-e{eid}-t{t}"
        truth = ep.obs[t + 1 : t + n + 1]
        actual_history = np.stack(
            [history(ep, t + j, model.L, ds.norm)[0] for j in range(1, n + 1)]
        )
        case_meta = {
            "case_id": case_id,
            "episode_id": int(eid),
            "t": int(t),
            "phase": phase(ds.task, ep, t),
        }
        per_case = {
            **case_meta,
            "truth": truth.tolist(),
            "native_commands": a.tolist(),
            "predictions": {},
        }
        for key, p in models.items():
            path = forecast(ds, p, h, a, images)
            native = path["native"]
            errors = physical_errors(ds.task, truth, native)
            errors["history_rms"] = np.sqrt(
                np.mean((path["history"] - actual_history) ** 2, axis=1)
            )
            if isinstance(p, VisualPredictor):
                with torch.no_grad():
                    frame_poses = (
                        ds.norm.decode_obs(p.decode(p.encode(ep.images[t + 1 : t + n + 1][None])))[
                            0
                        ]
                        .cpu()
                        .numpy()
                    )
                for metric, v in physical_errors(ds.task, truth, frame_poses).items():
                    errors["real_frame_readout_" + metric] = v
                altered = forecast(ds, p, h, np.repeat(a[:1], len(a), axis=0), images)["obs"]
                errors["action_sensitivity_vs_held_first_command"] = np.sqrt(
                    np.mean((path["obs"] - altered) ** 2, axis=-1)
                )
                per_case["predicted_latents"] = path["latent"].tolist()
            if hasattr(p, "ensemble_members"):
                member_pred = np.stack(
                    [forecast(ds, m, h, a, images)["obs"] for m in p.ensemble_members]
                )
                central_error = np.sqrt(np.mean((path["obs"] - ds.norm.obs(truth)) ** 2, axis=1))
                errors["central_obs_rms"] = central_error
                errors["disagreement_rms"] = np.sqrt(member_pred.var(0).mean(-1))
                errors["ensemble_mean_obs_rms"] = np.sqrt(
                    ((member_pred.mean(0) - ds.norm.obs(truth)) ** 2).mean(-1)
                )
            per_case["predictions"][key] = native.tolist()
            for j in horizon:
                if j <= n:
                    samples.append(
                        {
                            **case_meta,
                            "model": key,
                            "horizon": j,
                            "metrics": {k: float(v[j - 1]) for k, v in errors.items()},
                        }
                    )
        curves.append(per_case)
    summary = {
        key: {
            str(j): _aggregates([r for r in samples if r["model"] == key and r["horizon"] == j])
            for j in horizon
        }
        for key in models
    }
    by_phase = {
        key: {
            p: {
                str(j): _aggregates(
                    [
                        r
                        for r in samples
                        if r["model"] == key and r["horizon"] == j and r["phase"] == p
                    ]
                )
                for j in horizon
            }
            for p in sorted({r["phase"] for r in samples})
        }
        for key in models
    }
    out = Path(out_dir)
    write_json(out / "forecast_cases.json", curves)
    write_json(out / "forecast_metrics.json", samples)
    result = {
        **lineage(ds),
        "central": name,
        "central_hash": model.checkpoint_hash,
        "split": split,
        "cases": len(cases),
        "episode_count": len({r["episode_id"] for r in curves}),
        "horizons": horizon,
        "summary": summary,
        "by_phase": by_phase,
        "metrics_file": "forecast_metrics.json",
        "cases_file": "forecast_cases.json",
        "linear_fit": getattr(models.get("linear"), "fit_report", None),
    }
    write_json(out / "forecasts.json", result)
    return result
