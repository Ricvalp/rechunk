"""Publish measured curves for the bounded state-model screen and a fixed gallery."""

import html
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image, ImageDraw

from rechunk.artifacts import file_hash, read, write_json
from rechunk.data import Dataset, history
from rechunk.evaluation.common import physical_errors
from rechunk.teachers import JointSupport
from rechunk.visualization.media import HEIGHT, WIDTH, PAPER, PRED, REAL, frame, label, movie, panel
from .diagnostics import evaluate_recorded
from .dynamics import forecast
from .training import load_predictor, lineage


def _error_panel(err, k, n):
    im = Image.new("RGB", (WIDTH, HEIGHT), PAPER)
    d = ImageDraw.Draw(im)
    label(d, (6, 4), "Forecast error so far", 16)
    for row, (metric, unit, color) in enumerate(
        (("block_position", "block units", REAL), ("angle_degrees", "angle °", PRED))
    ):
        vals = err[metric]
        height = 72
        left, top = 40, 45 + 102 * row
        maxval = max(float(max(vals)), 1e-5)
        d.line((left, top, left, top + height, WIDTH - 12, top + height), fill="#91a8ae")
        points = [
            (left + (WIDTH - 55) * i / (n - 1), top + height * (1 - v / maxval))
            for i, v in enumerate(vals[: k + 1])
        ]
        if len(points) >= 2:
            d.line(points, fill=color, width=2)
        label(d, (4, top - 17), f"{unit}, max {maxval:.1f}", 12, color)
    return im


def _gallery(ds, ckpts, cases, directory, seed):
    support = JointSupport(ds, 2, 5)
    clips = []
    chosen = []
    for case in cases:
        if case["phase"] not in {r["phase"] for r in chosen}:
            chosen.append(case)
        if len(chosen) == 3:
            break
    for stage, ckpt in ckpts.items():
        model = load_predictor(ckpt)
        for case in chosen:
            eid, t = case["episode_id"], case["t"]
            e = ds.episode(eid)
            n = 16
            a = e.actions[t : t + n]
            h = history(e, t, model.L, ds.norm)[0]
            pred = forecast(ds, model, h, a)
            obs = e.obs[t : t + n + 1]
            future = np.concatenate(([obs[0]], pred["native"]))
            err = physical_errors(ds.task, obs[1:], future[1:])
            nearest, kth = support.query(np.vstack((h, pred["history"][:-1])), a)
            cid = f"pusht-e{eid}-t{t}-{stage}"

            def frames():
                for j in range(model.L):
                    at = t - model.L + 1 + j
                    for _ in range(3):
                        yield frame(
                            [
                                panel(
                                    "pusht",
                                    "Measured initialization",
                                    e.obs[at : at + 1],
                                    0,
                                    subtitle=f"observed history slot {j + 1} of {model.L}",
                                )
                            ],
                            f"Push-T   state MLP   train seed {seed}   {cid}   t={at}",
                            "Original recorded observation   •   Native command rate 10 Hz",
                        )
                for j in range(1, n + 1):
                    subtitle = (
                        f"kNN {kth[j - 1]:.3g}   block error {err['block_position'][j - 1]:.2f}"
                    )
                    yield frame(
                        [
                            panel("pusht", "Recorded execution", obs, j, command=a[j - 1]),
                            panel("pusht", "Recursive forecast", future, j, command=a[j - 1]),
                            panel("pusht", "Pose overlay", obs, j, pred=future, subtitle=subtitle),
                            _error_panel(err, j - 1, n),
                        ],
                        f"Push-T   state MLP   train seed {seed}   {cid}   time {t + j}",
                        "Blue recorded pose   Orange forecast overlay   Crimson issued command   •   Origin, command and clock shared",
                    )

            # Hold all frames on one canvas size for video encoders.
            def canvases():
                for img in frames():
                    if img.width < 4 * WIDTH:
                        pad = Image.new("RGB", (WIDTH * 4, img.height), PAPER)
                        pad.paste(img, (0, 0))
                        img = pad
                    yield img

            mp4 = movie(directory / (cid + ".mp4"), canvases())
            rec = write_json(
                mp4.with_suffix(".json"),
                {
                    **lineage(ds),
                    **case,
                    "id": cid,
                    "seed": seed,
                    "checkpoint": file_hash(ckpt),
                    "checkpoint_stage": stage,
                    "source_split": "validation",
                    "context": e.obs[t - model.L + 1 : t + 1],
                    "commands": a,
                    "reference": obs,
                    "recursive": pred["native"],
                    "physical_errors": err,
                    "joint_support": {"nearest": nearest, "kth": kth},
                },
            )
            clips.append(
                {
                    "id": cid,
                    "video": mp4.name,
                    "gif": mp4.with_suffix(".gif").name,
                    "record": rec.name,
                }
            )
    write_json(directory / "index.json", clips)
    return clips


def screen_report(root, plan_path):
    p = read(plan_path)
    cfg = p["config"]
    run_id = plan_path.parent.name
    torch.set_num_threads(cfg["cpu_threads"])
    out = root / "reports" / run_id
    out.mkdir(parents=True, exist_ok=True)
    cases = p["cases"]
    headers = (
        "Setting",
        "L",
        "Rollout loss steps",
        "Training episodes",
        "Chosen update",
        "Pusher",
        "Block",
        "Angle (deg)",
        "Seconds",
    )
    table = []
    aggregate = {}
    histories = {}
    for row in p["jobs"]:
        name = row["name"]
        meta = read(plan_path.parent / name / "fit.json")
        ckpt = root / meta["checkpoint"]
        if meta["status"] != "completed" or file_hash(ckpt) != meta["checkpoint_hash"]:
            raise ValueError(f"incomplete screen fit: {name}")
        model = load_predictor(ckpt)
        ds = Dataset.open(root, cfg["task"], row["train_limit"])
        result = evaluate_recorded(
            ds,
            model,
            {"model_name": name, "references": False, "split": "validation", "cases": cases},
            root / "development_diagnostics" / run_id / name,
        )
        aggregate[name] = result
        record = read(ckpt.parent / "training.json")
        histories[name] = read(ckpt.parent / "curve.json")
        physical = result["summary"][name]["10"]
        table.append(
            [
                name,
                row["L"],
                row["rollout"],
                meta["original_train_episodes"],
                record["selected_step"],
                *[
                    physical[m]["episode_mean"]
                    for m in ("position", "block_position", "angle_degrees")
                ],
                meta["seconds"],
            ]
        )
    write_json(
        out / "results.json",
        {
            "headings": headers,
            "horizon10_table": table,
            "config": cfg,
            "case_ids": cases,
            "results": aggregate,
            "data_split": "validation",
        },
    )
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), layout="constrained")
    for ax, metric, title, unit in zip(
        axes,
        ("position", "block_position", "angle_degrees"),
        ("Pusher position", "Block position", "Block angle"),
        ("native units", "native units", "degrees"),
    ):
        for name, res in aggregate.items():
            points = res["summary"][name]
            x = sorted(map(int, points))
            ax.plot(x, [points[str(i)][metric]["episode_mean"] for i in x], marker=".", label=name)
        ax.set(title=title, xlabel="Native forecast horizon", ylabel=unit)
        ax.grid(alpha=0.2)
    axes[-1].legend(fontsize=8, ncols=2)
    fig.suptitle("Validation forecasts from identical held-out anchors • equal episode weight")
    for ext in ("png", "pdf"):
        fig.savefig(out / f"horizons.{ext}", dpi=160)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    for name, curve in histories.items():
        ax.plot([o["step"] for o in curve], [o["score"] for o in curve], label=name)
        best = min(curve, key=lambda r: r["score"])
        ax.scatter(best["step"], best["score"], s=25, marker="x")
    ax.set(
        xlabel="Optimizer updates",
        ylabel="Validation pose RMS, mean over horizons 1–10",
        title="Checkpoint selection uses the minimum held-out multistep score",
    )
    ax.legend(ncols=3, fontsize=8)
    ax.grid(alpha=0.2)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"learning.{ext}", dpi=160)
    plt.close(fig)
    ckpt = root / read(plan_path.parent / "shared" / "fit.json")["checkpoint"]
    ds = Dataset.open(root, cfg["task"])
    clips = _gallery(
        ds,
        {
            "early": ckpt.parent / "step_1.pt",
            "mid": ckpt.parent / f"step_{cfg['steps'] // 2}.pt",
            "selected": ckpt,
        },
        cases,
        out / "cases",
        cfg["seed"],
    )
    head = "".join(f"<th>{html.escape(h)}</th>" for h in headers)
    rows = "".join(
        "<tr>"
        + "".join(
            f"<td>{v:.3f}</td>" if isinstance(v, float) else f"<td>{html.escape(str(v))}</td>"
            for v in row
        )
        + "</tr>"
        for row in table
    )
    videos = "".join(
        f"<article><h3>{c['id']}</h3><video controls preload='none' src='cases/{c['video']}' poster='cases/{c['gif']}'></video>"
        f"<p><a href='cases/{c['record']}'>Numerical record</a> · <a href='cases/{c['gif']}'>GIF</a></p></article>"
        for c in clips
    )
    items = []
    for name in aggregate:
        rel = os.path.relpath(
            root / "development_diagnostics" / run_id / name / "forecast_metrics.json", out
        )
        items.append(f"<a href='{rel}'>{name}</a>")
    (out / "index.html").write_text(
        "<!doctype html><html lang='en'><meta charset='utf-8'><meta name='viewport' content='width=device-width'>"
        "<title>Push-T state-model screen</title><style>body{font:16px system-ui;color:#172d3a;max-width:1050px;margin:2rem auto;padding:0 1rem}"
        "td,th{padding:.5em;text-align:left;border-bottom:1px solid #cad3d5}table{border-collapse:collapse}img,video{width:100%;height:auto}</style>"
        "<h1>Push-T state-model screen</h1><p>Seven one-factor comparisons, one training seed. Every setting uses the same 72 validation anchors across ten held-out episodes. "
        "Each subset refits the task normalizer and model. Native metrics at ten commands are means over episodes. Each experiment selects its own validation checkpoint.</p>"
        f"<table><tr>{head}</tr>{rows}</table><p><a href='results.json'>Machine-readable results</a> · "
        f"<a href='{os.path.relpath(plan_path, out)}'>Prespecified run manifest</a></p><p>All per-horizon records: {', '.join(items)}.</p>"
        "<img src='horizons.png' alt='Forecast error by horizon and setting'><a href='horizons.pdf'>Export forecast figure</a>"
        "<img src='learning.png' alt='Validation learning curves'><a href='learning.pdf'>Export learning curves</a>"
        "<p>The validation objective uses the normalization of each fitted subset. Compare native-unit forecasts across subsets. "
        "This screen estimates model sensitivity at a fixed update budget and one pipeline seed.</p>"
        "<h2>Fixed state-model cases</h2><p>The first cases in three distinct phases were selected in prespecified cohort order. "
        "Blue shows recorded execution and orange shows the recursive forecast under identical issued commands.</p>"
        + videos
        + "</html>"
    )
    print(out / "index.html", flush=True)
