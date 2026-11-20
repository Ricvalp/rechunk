"""Re-score immutable verified physical audit branches with additional frozen models."""

import argparse
import base64
from collections import defaultdict
from io import BytesIO
import os
from pathlib import Path
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch

from rechunk.artifacts import file_hash, read, write_json
from rechunk.data import Dataset, history
from rechunk.evaluation.common import physical_errors
from rechunk.runner import Run
from rechunk.teachers import JointSupport
from rechunk.visualization.media import panel, frame, movie
from .dynamics import rollout, tensor
from .training import load_predictor, lineage


def direction(diff):
    v = diff.mean(axis=0)
    if np.linalg.norm(v) < 1e-6:
        return "none"
    sector = int(np.floor((np.arctan2(v[1], v[0]) + np.pi / 4) / (np.pi / 2))) % 4
    return ("+x", "+y", "−x", "−y")[sector]


def grouped_metrics(rows, keys):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in keys)].append(row)
    result = []
    for group, items in groups.items():
        by_ep = defaultdict(list)
        for r in items:
            by_ep[r["episode"]].append(r)
        means = {
            m: float(np.mean([np.mean([r[m] for r in local]) for local in by_ep.values()]))
            for m in (
                "position",
                "block_position",
                "angle_degrees",
                "pred_support",
                "actual_support",
            )
        }
        result.append(
            {
                **dict(zip(keys, group)),
                **means,
                "source_episodes": len(by_ep),
                "physical_cases": len({r["case"] for r in items}),
                "endpoints": len(items),
                "block_p95_pooled": float(np.quantile([r["block_position"] for r in items], 0.95)),
            }
        )
    return result


def records(ds, source, models, support, out):
    names = list(source["local"])
    L = 2
    ep = ds.episode(source["episode_id"])
    t = source["reference_time"]
    K = source["candidate"]["K"]
    h = np.asarray(source["candidate"]["anchor_history"], dtype=np.float32)
    if source["source"] == "A":
        images = ep.images[t - L + 1 : t + 1]
        expected = history(ep, t, L, ds.norm)[0]
        if not np.allclose(h, expected, atol=2e-5, rtol=0):
            raise ValueError("archived A physical start disagrees with original anchor")
    elif source.get("initial_rgb_png"):
        images = np.stack(
            [
                np.asarray(Image.open(BytesIO(base64.b64decode(x))).convert("RGB"))
                for x in source["initial_rgb_png"]
            ]
        )
    else:
        images = None
    local = source["local"]
    commands = np.stack([local[name]["commands"] for name in names])
    measured = np.asarray(source["initial"])
    case_rows = []
    output = {
        **lineage(ds),
        "case_id": source["id"],
        "source": source["source"],
        "reference_episode": ep.id,
        "reference_time": t,
        "physical_time": source["physical_time"],
        "motion_phase": source["phase"],
        "initial": measured,
        "distribution": {},
        "unavailable": {},
    }
    for name, model in models.items():
        if model.L != L or model.lineage != lineage(ds):
            raise ValueError("archive/model context or fitted split differs")
        if getattr(model, "visual", False) and images is None:
            output["unavailable"][name] = (
                "archive lacks real development RGB context at source B anchor"
            )
            continue
        with torch.no_grad():
            ctx = model.start(
                tensor(h[None], model.origin), None if images is None else images[None]
            )
            traj = rollout(
                model, ctx.expand(len(names)), ds.norm.action(tensor(commands, model.origin))
            )
            hs = torch.stack([c.h for c in traj], 1).cpu().numpy()
            native = ds.norm.decode_obs(model.current(hs))
        for i, dist in enumerate(names):
            audit = local[dist]
            nc = len(audit["actual"])
            if not nc:
                continue
            real = np.asarray(audit["actual"])
            m = physical_errors(ds.task, real, native[i, :nc])
            pre = np.vstack((h, hs[i, :-1]))[:nc]
            knn = support.query(pre, commands[i, :nc])[1]
            a_knn = np.array(audit["support_actual"]["kth"])
            native_diff = commands[i, :K] - ep.actions[t : t + K]
            mag = float(np.linalg.norm(native_diff, axis=1).mean())
            dr = direction(native_diff) if dist.startswith("perturb") else "policy"
            regime = (
                "perturb"
                if dist.startswith("perturb") and audit["magnitude"]
                else ("expert" if dist.startswith("perturb") else dist)
            )
            mode = dist.rsplit("-", 1)[-1] if dist.startswith("perturb") else None
            moving = np.linalg.norm(real[:, 2:4] - measured[2:4], axis=1) >= 1.0
            turn = real[:, 4] - measured[4]
            rotating = np.abs(np.rad2deg(np.arctan2(np.sin(turn), np.cos(turn)))) >= 3.0
            if dist not in output["distribution"]:
                output["distribution"][dist] = {
                    "actual": real,
                    "commands": commands[i],
                    "support_actual": a_knn,
                    "scope": "executed_native_steps_only",
                    "native_steps": nc,
                    "applied_mean_prefix_edit": mag,
                    "direction": dr,
                    "mode": mode,
                    "moving": moving,
                    "rotating": rotating,
                    "forecasts": {},
                }
            output["distribution"][dist]["forecasts"][name] = {
                "native": native[i, :nc],
                "support_predicted": knn,
                "errors": m,
                "checkpoint_hash": model.checkpoint_hash,
            }
            for j in range(nc):
                case_rows.append(
                    {
                        "case": source["id"],
                        "source": source["source"],
                        "episode": source["episode_id"],
                        "model": name,
                        "phase": source["phase"],
                        "regime": regime,
                        "distribution": dist,
                        "horizon": j + 1,
                        "magnitude": audit["magnitude"],
                        "mode": mode,
                        "direction": dr,
                        "moving": bool(moving[j]),
                        "rotating": bool(rotating[j]),
                        "actual_support": float(a_knn[j]),
                        "pred_support": float(knn[j]),
                        **{k: float(v[j]) for k, v in m.items()},
                    }
                )
    case_path = write_json(out / (source["id"] + ".json"), output)
    return case_rows, case_path


def media(cases, path):
    clips = []
    for src in cases:
        r = read(src)
        for dist in ("perturb-10-fixed", "F", "optimizer"):
            if dist not in r["distribution"]:
                continue
            d = r["distribution"][dist]
            obs = [r["initial"], *d["actual"]]

            def frames():
                for i in range(len(obs)):
                    a = None if i == 0 else d["commands"][i - 1]
                    panels = [
                        panel(
                            "pusht",
                            "Verified physical execution",
                            obs,
                            i,
                            command=a,
                            subtitle=r["motion_phase"],
                        )
                    ]
                    for name, f in d["forecasts"].items():
                        pred = [r["initial"], *f["native"]]
                        subtitle = (
                            f"block {f['errors']['block_position'][i - 1]:.1f} | kNN {f['support_predicted'][i - 1]:.2f}"
                            if i
                            else "same observed start"
                        )
                        panels.append(
                            panel("pusht", name, obs, i, pred=pred, command=a, subtitle=subtitle)
                        )
                    yield frame(
                        panels,
                        f"Push-T   {r['case_id']}   {dist}   seed 17   t={r['physical_time'] + i}",
                        "Blue execution   Orange forecast   •   DINOv2 uses generic external image pretraining",
                    )

            video = movie(path / f"{r['case_id']}-{dist}.mp4", frames())
            clips.append(
                {
                    "name": video.stem,
                    "mp4": video.name,
                    "gif": video.with_suffix(".gif").name,
                    "case_record": os.path.relpath(src, path),
                }
            )
    return clips


def summarize(points, out, plan, cases):
    end = max(r["horizon"] for r in points)
    final = [r for r in points if r["horizon"] == end]
    common = grouped_metrics(final, ["source", "model", "regime"])
    by_motion = grouped_metrics(final, ["source", "model", "regime", "moving"])
    by_phase = grouped_metrics(final, ["source", "model", "regime", "phase"])
    perturb = [r for r in final if r["regime"] in ("expert", "perturb")]
    by_mag = grouped_metrics(perturb, ["source", "model", "magnitude", "mode"])
    by_direction = grouped_metrics(
        [r for r in perturb if r["magnitude"]], ["source", "model", "direction", "mode"]
    )
    by_distance = []
    # Fixed bin boundaries from the archived independently calibrated support distribution.
    edges = np.asarray(plan["support_bin_edges"])
    for coordinate in ("pred_support", "actual_support"):
        for x in final:
            x["support_bin"] = int(np.searchsorted(edges, x[coordinate], side="right"))
        by_distance.extend(
            [
                {**r, "support_coordinate": coordinate}
                for r in grouped_metrics(final, ["source", "model", "support_bin"])
            ]
        )
    write_json(
        out / "metrics.json",
        {
            "reached_lead": end,
            "by_command": common,
            "by_motion": by_motion,
            "by_reference_phase": by_phase,
            "by_perturbation": by_mag,
            "by_direction": by_direction,
            "by_support": by_distance,
            "by_horizon": grouped_metrics(points, ["source", "model", "regime", "horizon"]),
        },
    )
    models = list(plan["checkpoints"])
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.5), layout="constrained")
    for model in models:
        xs = [r for r in by_mag if r["model"] == model and r["mode"] == "fixed"]
        xs.sort(key=lambda r: r["magnitude"])
        axes[0, 0].plot(
            [r["magnitude"] for r in xs], [r["block_position"] for r in xs], label=model, marker="o"
        )
        labelorder = ["+x", "+y", "−x", "−y"]
        ys = [
            next(
                (
                    r["block_position"]
                    for r in by_direction
                    if r["model"] == model and r["direction"] == d and r["mode"] == "fixed"
                ),
                np.nan,
            )
            for d in labelorder
        ]
        axes[0, 1].plot(labelorder, ys, label=model, marker="o")
        for index, key in enumerate(("pred_support", "actual_support")):
            bins = sorted(
                (r for r in by_distance if r["model"] == model and r["support_coordinate"] == key),
                key=lambda r: r["support_bin"],
            )
            axes[1, index].plot(
                [r["support_bin"] for r in bins],
                [r["block_position"] for r in bins],
                marker="o",
                label=model,
            )
    for ax, title, xlabel in zip(
        axes.flat,
        (
            "Fixed direction, perturbation magnitude",
            "Direction of actually applied fixed perturbation",
            "Model-predicted support distance",
            "Physically reached support distance",
        ),
        (
            "Requested native edit magnitude",
            "Signed dominant native axis",
            "Validation-based distance bin",
            "Validation-based distance bin",
        ),
    ):
        ax.set(title=title, xlabel=xlabel, ylabel=f"Block position error at lead {end}")
        ax.grid(alpha=0.22)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("Same verified physical branches, episode-weighted errors")
    for ext in ("png", "pdf"):
        fig.savefig(out / ("local." + ext), dpi=150)
    plt.close(fig)
    # First cases in distinct reference phases, independent of model errors.
    chosen = []
    seen = set()
    for f in cases:
        phase = read(f)["motion_phase"]
        if phase not in seen:
            chosen.append(f)
            seen.add(phase)
        if len(chosen) >= 2:
            break
    clips = media(chosen, out)
    table = ""
    for r in common:
        if r["regime"] not in ("expert", "F", "R", "optimizer"):
            continue
        table += f"<tr><td>{r['source']}</td><td>{r['model']}</td><td>{r['regime']}</td><td>{r['source_episodes']}</td><td>{r['physical_cases']}</td><td>{r['position']:.2f}</td><td>{r['block_position']:.2f}</td><td>{r['angle_degrees']:.2f}</td></tr>"
    videos = "".join(
        f"<h3>{c['name']}</h3><video controls preload='none' poster='{c['gif']}' src='{c['mp4']}'></video>"
        f"<p><a href='{c['case_record']}'>Native commands, executed poses, predictions and support</a></p>"
        for c in clips
    )
    (out / "index.html").write_text(
        "<!doctype html><html lang='en'><meta charset='utf-8'><title>Push-T local forecasts by model</title>"
        "<style>body{font:16px system-ui;color:#173143;max-width:1060px;margin:2rem auto}td,th{padding:.3em;border-bottom:1px solid #ccd}"
        "img,video{width:100%;height:auto}</style><h1>Push-T local forecasts by model</h1>"
        "<p>Every model reuses the same archived, verified physical branches from the main teacher audit. Predictors receive only the observed "
        "initial context and issued commands. DINOv2 carries generic external image pretraining and used a separate shorter fit. "
        "Ensemble denotes the validation-selected single bootstrap member. Each episode contributes equally to each reported cell.</p>"
        f"<h2>Forecast errors after {end} native commands</h2><table><tr><th>Source</th><th>Model</th><th>Commands</th><th>Episodes</th><th>Cases</th>"
        f"<th>Pusher units</th><th>Block units</th><th>Angle °</th></tr>{table}</table>"
        "<img src='local.png' alt='Perturbation magnitude, direction and support comparisons'><p><a href='local.pdf'>Export figure</a> · "
        "<a href='metrics.json'>All native errors, moving/stationary groups, strata and support curves</a> · <a href='cohort.json'>Complete numerical case index</a></p>"
        "<p>Direction uses the signed dominant axis of the mean applied change after native projection. Each case has a prespecified direction; "
        "direction comparisons therefore mix differences in starting cases with directional response. Motion means at least one native unit of actual "
        "block displacement since the anchor. The same validation-based kNN cutoffs apply to model-predicted and actually reached histories. "
        "The plots bin the support of the history and command queried immediately before the reported horizon. Early termination remains in the case index.</p>"
        "<h2>Prespecified phase examples</h2>" + videos + "</html>"
    )
    write_json(out / "clips.json", clips)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--generic-plan", required=True, type=Path)
    opts = parser.parse_args()
    torch.set_num_threads(1)
    exp = Run(opts.plan)
    if exp.final:
        raise ValueError("counterfactual model development report cannot open final data")
    ds = Dataset.open(exp.root, "pusht")
    j = next(j for j in exp.jobs.values() if j["kind"] == "audit" and j["task"] == "pusht")
    prefix = j["id"].rsplit("/", 1)[0]
    case_index = exp.output(j["id"], "cases")
    check = {f: exp.output(prefix + "/wm-" + f, "model") for f in ("state", "ensemble", "lewm")}
    gplan = read(opts.generic_plan)
    gfit = read(opts.generic_plan.parent / "fit.json")
    if gplan["config"]["group"] != "generic-image-pretraining" or gfit["status"] != "completed":
        raise ValueError("generic fit unavailable")
    check["DINOv2 (external)"] = exp.root / gfit["checkpoint"]
    if file_hash(check["DINOv2 (external)"]) != gfit["sha256"]:
        raise ValueError("generic checkpoint checksum mismatch")
    cal_path = exp.root / "calibration" / exp.run_id / prefix / "teacher_calibration.json"
    cal = read(cal_path)
    inputs = read(case_index)
    plan = {
        **lineage(ds),
        "case_index_sha256": file_hash(case_index),
        "primary_plan_hash": file_hash(opts.plan),
        "generic_plan_hash": file_hash(opts.generic_plan),
        "calibration_hash": file_hash(cal_path),
        "checkpoints": {
            k: {"path": str(v.relative_to(exp.root)), "sha256": file_hash(v)}
            for k, v in check.items()
        },
        "support_bin_edges": [cal["support_quantiles"][str(v)][1] for v in (0.5, 0.9, 0.95, 0.99)],
        "limits": {
            "teacher_configs": 0,
            "train_runs": 0,
            "new_simulator_steps": 0,
            "concurrency": 1,
            "gpu_hours": 0,
        },
        "splits": ["validation"],
        "audit_rows": len(inputs),
    }
    directory = opts.plan.parent / "physical_model_comparison"
    manifest = directory / "plan.json"
    if manifest.exists() and read(manifest) != plan:
        raise ValueError("comparison parents changed")
    write_json(manifest, plan)
    start = time.perf_counter()
    models = {name: load_predictor(p) for name, p in check.items()}
    support = JointSupport(ds, 2, 5)
    out = exp.root / "development_diagnostics" / exp.run_id / prefix / "physical_model_comparison"
    report = exp.root / "reports" / exp.run_id / prefix / "physical_model_comparison"
    report.mkdir(exist_ok=True, parents=True)
    all_rows = []
    cases = []
    cohort = []
    for src in inputs:
        p = case_index.parent / src["file"]
        if file_hash(p) != src["sha256"]:
            raise ValueError("physical case content hash changed")
        item = read(p)
        if item["status"] != "completed":
            cohort.append(
                {
                    "status": item["status"],
                    "reason": item["reason"],
                    "source_record": os.path.relpath(p, report),
                }
            )
            continue
        rows, cp = records(ds, item, models, support, out)
        all_rows.extend(rows)
        cases.append(cp)
        cohort.append(
            {
                "status": "completed",
                "file": os.path.relpath(cp, report),
                "sha256": file_hash(cp),
                "source_record": os.path.relpath(p, report),
                "case_id": item["id"],
            }
        )
    write_json(report / "cohort.json", cohort)
    summarize(all_rows, report, plan, cases)
    write_json(
        directory / "status.json",
        {
            "status": "completed",
            "elapsed_seconds": time.perf_counter() - start,
            "case_count": len(cases),
            "report": str((report / "index.html").relative_to(exp.root)),
            "cohort_hash": file_hash(report / "cohort.json"),
        },
    )
    print(report / "index.html", flush=True)


if __name__ == "__main__":
    main()
