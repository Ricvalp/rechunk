"""Export quantitative figures and their plot-level records from explicit completed stages."""

from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from rechunk.artifacts import file_hash, read, write_json
from rechunk.policies.diagnostics import paired_contrasts


COLORS = {
    "F": "#3569a5",
    "R": "#d18012",
    "F+C": "#508544",
    "R+C": "#975ca4",
    "DP": "#676c78",
    "optimizer": "#9356a3",
    "recorded": "#42774e",
    "state": "#3569a5",
    "ensemble": "#9958a3",
    "lewm": "#bc7413",
    "dino": "#008b8c",
    "persistence": "#76787a",
    "velocity": "#aa6d82",
    "linear": "#377c58",
}
COLORS.update(
    {
        "W0": "#6b7687",
        "R+E": "#8d5f3b",
        "F+C-p10": "#6c986c",
        "R+C-p10": "#aa78b0",
        "F+C-p50": "#305a3d",
        "R+C-p50": "#642c77",
    }
)
METHODS = ("F", "R", "F+C", "R+C", "DP")


def _empty(ax, text):
    ax.text(
        0.5,
        0.5,
        text,
        ha="center",
        va="center",
        transform=ax.transAxes,
        fontsize=10,
        color="#474f55",
        wrap=True,
    )
    ax.set_xticks([])
    ax.set_yticks([])


def _legend(ax):
    if ax.has_data():
        ax.legend(frameon=False, fontsize=8)


def _collect(run, job, ds):
    prefix = job["id"].rsplit("/", 1)[0] + "/"
    steps, wm_learning, policy_learning, forecast = [], [], [], []
    case_rows, local, support, gains, spread = [], [], [], [], []
    labels, attempts, rollouts, imitation = {}, [], [], []
    for jid in run.jobs:
        if not jid.startswith(prefix):
            continue
        rec = run.record(jid)
        name = jid[len(prefix) :]
        kind = rec["kind"]
        if "wall_seconds" in rec:
            steps.append(
                dict(stage=name, kind=kind, seconds=rec["wall_seconds"], status=rec["status"])
            )
        if rec["status"] != "completed":
            continue
        if kind == "wm":
            ckpt = run.output(jid, "model")
            train = read(ckpt.parent / "training.json")
            family = rec["settings"]["family"]
            directory = ckpt.parent
            if "selected_member" in train:
                directory = directory / f"member_{train['selected_member']}"
                train = read(directory / "training.json")
            if (directory / "curve.json").exists():
                for x in read(directory / "curve.json"):
                    wm_learning.append(
                        dict(
                            model=family,
                            step=x["step"],
                            loss=x["loss"],
                            score=x["score"],
                            selected=x["step"] == train["selected_step"],
                        )
                    )
        if kind == "recorded":
            for family, scores in read(run.output(jid, "scores")).items():
                for h, d in scores["summary"][scores["central"]].items():
                    for metric in (
                        "position",
                        "block_position",
                        "angle_degrees",
                        "velocity",
                        "history_rms",
                    ):
                        if metric in d:
                            forecast.append(
                                dict(model=family, h=int(h), metric=metric, **d[metric])
                            )
        if kind == "policy":
            d = read(run.output(jid, "training"))
            for x in d["loss_curve"]:
                policy_learning.append(
                    dict(
                        method=name if name != "warm" else "W0",
                        step=x["step"],
                        loss=x["loss"],
                        targets=x["targets"],
                        selected=x["step"] == d["completed_updates"],
                    )
                )
        if kind == "labels":
            import json

            manifest = run.output(jid, "labels")
            labels = read(manifest)
            attempt_path = manifest.parent / "attempts.jsonl"
            if file_hash(attempt_path) != labels["attempts_hash"]:
                raise ValueError("teacher plot input hash mismatch")
            with attempt_path.open() as f:
                for line in f:
                    row = json.loads(line)
                    attempts.append(
                        {
                            k: row[k]
                            for k in (
                                "example_id",
                                "episode_id",
                                "phase",
                                "accepted",
                                "rejection_reasons",
                            )
                        }
                    )
        if kind == "audit":
            index = run.output(jid, "cases")
            for item in read(index):
                path = index.parent / item["file"]
                if file_hash(path) != item["sha256"]:
                    raise ValueError("audit plot input hash mismatch")
                c = read(path)
                case_rows.append(
                    {
                        k: c.get(k)
                        for k in ("id", "status", "source", "episode_id", "phase", "reason")
                    }
                )
                if c["status"] != "completed":
                    continue
                gains.append(
                    dict(
                        id=c["id"],
                        delta_pred=c["delta_pred"],
                        delta_actual=c["delta_actual"],
                        accepted=c["candidate"]["accepted"],
                        episode_id=c["episode_id"],
                        phase=c["phase"],
                        source=c["source"],
                        exact_delta=(
                            c["branches"]["unchanged"]["metrics"]["G"]
                            - c["branches"]["exact"]["metrics"]["G"]
                            if c["branches"].get("exact", {}).get("metrics")
                            and c["branches"]["unchanged"]["metrics"]
                            else None
                        ),
                    )
                )
                for name, variant in c["local"].items():
                    if not variant.get("physical_errors") or not variant.get("support_predicted"):
                        continue
                    e = variant["physical_errors"][
                        "block_position" if ds.task == "pusht" else "position"
                    ]
                    sa = variant["support_actual"]["kth"]
                    sp = variant["support_predicted"]["kth"]
                    dist = "recorded" if name == "perturb-0-fixed" else name
                    if dist in ("R", "F", "optimizer", "recorded"):
                        support.extend(
                            dict(
                                id=c["id"],
                                distribution=dist,
                                lead=k + 1,
                                actual=sa[k],
                                predicted=sp[k],
                            )
                            for k in range(len(e))
                        )
                    for h in sorted(
                        set(
                            [
                                1,
                                c["candidate"]["K"],
                                c["candidate"]["K"] + c["candidate"]["B"],
                                len(e),
                            ]
                        )
                    ):
                        if not 1 <= h <= len(e):
                            continue
                        local.append(
                            dict(
                                id=c["id"],
                                episode_id=c["episode_id"],
                                phase=c["phase"],
                                distribution=dist,
                                lead=h,
                                position_error=e[h - 1],
                                kth_actual=sa[h - 1],
                                kth_predicted=sp[h - 1],
                                magnitude=variant["magnitude"],
                                realized_edit=variant["actual_edit"][h - 1],
                            )
                        )
                        if variant["ensemble_rms"] is not None:
                            a = ds.norm.obs(np.array(variant["actual"][h - 1], dtype=float))
                            p = ds.norm.obs(np.array(variant["predicted"][h - 1], dtype=float))
                            spread.append(
                                dict(
                                    id=c["id"],
                                    distribution=dist,
                                    phase=c["phase"],
                                    lead=h,
                                    spread=variant["ensemble_rms"][h - 1],
                                    normalized_error=float(np.mean((a - p) ** 2) ** 0.5),
                                )
                            )
        if kind == "evaluate":
            rollouts = read(run.output(jid, "rollouts"))
            from rechunk.evaluation.student import _rejoin_summary

            for key in rec.get("outputs", {}):
                if key.startswith("student-") and key != "student-imitation":
                    student = read(run.output(jid, key))
                    summary = student.get("rejoin_by_stratum") or _rejoin_summary(student["rows"])
                    imitation.extend(
                        dict(method=key.removeprefix("student-"), **r) for r in summary
                    )
    completed = [
        {**r, "task": ds.task, "pipeline_seed": job["seed"]}
        for r in rollouts
        if r["status"] == "completed"
    ]
    paired = paired_contrasts(completed)
    return dict(
        task=ds.task,
        profile=run.c["profile"],
        pipeline_seed=job["seed"],
        condition=run.c["condition"],
        case_index=case_rows,
        steps=steps,
        wm_learning=wm_learning,
        policy_learning=policy_learning,
        forecast=forecast,
        support=support,
        local=local,
        spread=spread,
        gains=gains,
        attempts=attempts,
        labels={
            k: labels.get(k)
            for k in (
                "count",
                "attempts",
                "accepted_episodes",
                "attempt_episodes",
                "accepted_phases",
                "overlapping_rejections",
                "sequential_survivors",
            )
        },
        rollouts=rollouts,
        paired=paired,
        student_imitation=imitation,
    )


def _line(ax, records, group, x, y):
    for key in dict.fromkeys(r[group] for r in records):
        series = sorted((r for r in records if r[group] == key), key=lambda r: r[x])
        xx = np.array([r[x] for r in series])
        yy = np.array([r[y] for r in series])
        ax.plot(
            xx,
            yy,
            label=key,
            color=COLORS.get(key),
            marker="o" if len(series) <= 12 else None,
            ms=3,
            linewidth=1.5,
        )
        sel = [r for r in series if r.get("selected")]
        if sel:
            ax.scatter(
                [r[x] for r in sel],
                [r[y] for r in sel],
                s=45,
                marker="D",
                facecolors="none",
                edgecolors="#161d25",
                zorder=4,
            )
    _legend(ax)


def _forecast_plot(ax, metrics, task):
    for a, (metric, unit) in zip(
        ax,
        (
            ("block_position", "Block position error (pixels)"),
            ("angle_degrees", "Wrapped angle error (degrees)"),
        )
        if task == "pusht"
        else (
            ("position", "Position error (workspace units)"),
            ("velocity", "Velocity error (units/s)"),
        ),
    ):
        _line(a, [r for r in metrics if r["metric"] == metric], "model", "h", "episode_mean")
        a.set(
            xlabel="Forecast lead (native commands)",
            ylabel=unit,
            title="Recorded commands · episode means",
        )
        a.set_xscale("log", base=2)
        a.set_xticks([1, 2, 4, 8, 16, 32], labels=["1", "2", "4", "8", "16", "32"])


def _local_plot(fig, d):
    ax = fig.subplots(1, 3)
    h = d["condition"]["K"]
    metric = (
        "Block position error (pixels)"
        if d["task"] == "pusht"
        else "Position error (workspace units)"
    )
    records = [r for r in d["local"] if r["lead"] == h]
    for mode, marker in [("fixed", "o"), ("smooth", "^")]:
        magnitudes = sorted(set(r["magnitude"] for r in records if r["magnitude"] is not None))
        for i, mag in enumerate(magnitudes):
            cells = [
                r
                for r in records
                if r["magnitude"] == mag
                and (r["distribution"] == "recorded" or r["distribution"].endswith(mode))
            ]
            if not cells:
                continue
            errors = [r["position_error"] for r in cells]
            ax[0].scatter(
                [mag] * len(errors),
                errors,
                s=13,
                alpha=0.35,
                marker=marker,
                color=["#436f92", "#c07835"][mode == "smooth"],
            )
            ax[0].scatter(
                mag,
                np.median(errors),
                s=40,
                marker=marker,
                color=["#436f92", "#c07835"][mode == "smooth"],
                label=mode + " median" if i == 0 else None,
            )
    ax[0].set(
        xlabel="Requested native perturbation",
        ylabel=metric,
        title=f"Local perturbations · lead {h}",
    )
    _legend(ax[0])
    for dist in ("recorded", "F", "R", "optimizer"):
        cells = [r for r in records if r["distribution"] == dist]
        ax[1].scatter(
            [r["kth_actual"] for r in cells],
            [r["position_error"] for r in cells],
            s=25,
            alpha=0.72,
            label=dist,
            color=COLORS[dist],
        )
    ax[1].set(
        xlabel="Joint kNN distance at actual history",
        ylabel=metric,
        title=f"Physical prediction error · lead {h}",
    )
    _legend(ax[1])
    all_vals = [r["actual"] for r in d["support"]]
    if all_vals:
        bins = np.histogram_bin_edges(all_vals, bins=12)
        for dist in ("recorded", "F", "R", "optimizer"):
            vals = [r["actual"] for r in d["support"] if r["distribution"] == dist]
            if vals:
                ax[2].hist(
                    vals,
                    bins=bins,
                    weights=np.full(len(vals), 1 / len(vals)),
                    histtype="step",
                    linewidth=1.8,
                    label=dist,
                    color=COLORS[dist],
                )
        _legend(ax[2])
    else:
        _empty(ax[2], "No physically verified support observations")
    ax[2].set(
        xlabel="Joint kNN distance at actual history",
        ylabel="Fraction of native steps",
        title="Support of executed distributions",
    )


def _teacher_plot(fig, d):
    axes = fig.subplots(2, 2)
    ax = axes.ravel()
    gains = [r for r in d["gains"] if r["delta_actual"] is not None and r["delta_pred"] is not None]
    if gains:
        low = min(0, min(min(r["delta_actual"], r["delta_pred"]) for r in gains))
        high = max(1e-8, max(max(r["delta_actual"], r["delta_pred"]) for r in gains))
        ax[0].plot([low, high], [low, high], "--", linewidth=1, color="#969ca2")
        ax[0].axhline(0, lw=0.7, color="#858585")
        for accepted, mark, col in [(True, "o", "#417f69"), (False, "x", "#b35635")]:
            rs = [r for r in gains if r["accepted"] == accepted]
            if rs:
                ax[0].scatter(
                    [r["delta_pred"] for r in rs],
                    [r["delta_actual"] for r in rs],
                    color=col,
                    marker=mark,
                    label="Accepted" if accepted else "Rejected",
                )
        _legend(ax[0])
    else:
        _empty(ax[0], "No complete verified paired endpoints")
    ax[0].set(
        xlabel="Predicted reduction in endpoint + follow-through cost",
        ylabel="Actual reduction",
        title="Paired physical interventions",
    )
    lab = d["labels"]
    stages = (
        {"attempted": lab["attempts"], **(lab["sequential_survivors"] or {})}
        if lab["attempts"] is not None
        else {}
    )
    if stages:
        ax[1].barh(list(stages), list(stages.values()), color="#507597")
        ax[1].invert_yaxis()
    else:
        _empty(ax[1], "No attempted training labels")
    ax[1].set(title="Sequential acceptance funnel", xlabel="Remaining candidate count")
    reasons = lab["overlapping_rejections"] or {}
    if reasons:
        items = sorted(reasons.items(), key=lambda x: x[1])
        ax[2].barh([r for r, n in items], [n for r, n in items], color="#b57456")
    else:
        _empty(ax[2], "No rejection reasons recorded")
    ax[2].set(title="Overlapping rejection criteria", xlabel="Candidates failing criterion")
    phases = sorted(set(r["phase"] for r in d["attempts"]))
    if phases:
        y = np.arange(len(phases))
        for j, flag in enumerate((False, True)):
            ns = [
                len(
                    set(
                        r["episode_id"]
                        for r in d["attempts"]
                        if r["phase"] == p and (r["accepted"] or not flag)
                    )
                )
                for p in phases
            ]
            ax[3].barh(
                y + (j - 0.5) * 0.34,
                ns,
                height=0.32,
                color=["#a2b1ba", "#53816c"][j],
                label=["Attempted", "Accepted"][j],
            )
        ax[3].set_yticks(y, labels=phases)
        _legend(ax[3])
    ax[3].set(title="Source-episode coverage by phase", xlabel="Distinct original episodes")


def _policy_plot(fig, d):
    axes = fig.subplots(1, 3)
    rows = [
        r
        for r in d["rollouts"]
        if r["status"] == "completed" and r.get("cache_mode", "native") == "native"
    ]
    names = list(METHODS) + sorted({r["method"] for r in rows} - set(METHODS))
    ticks = sorted(set(r["M"] for r in rows))
    gap = min(np.diff(ticks)) if len(ticks) > 1 else 1
    for j, m in enumerate(names):
        rs = [r for r in rows if r["method"] == m]
        for idx, pulsed in enumerate((False, True)):
            ss = [r for r in rs if bool(r["disturbance"]) == pulsed]
            xs = sorted(set(r["M"] for r in ss))
            if xs:
                axes[idx].plot(
                    np.array(xs) + (j - (len(names) - 1) / 2) * gap * 0.04,
                    [np.mean([x["success"] for x in ss if x["M"] == v]) for v in xs],
                    marker="o",
                    label=m,
                    color=COLORS[m],
                    alpha=0.9,
                )
    for idx, ax in enumerate(axes[:2]):
        ax.set(
            title=("Disturbed" if idx else "Nominal")
            + f" · H={d['condition']['H']}, K={d['condition']['K']}",
            xlabel="Network evaluations per policy call",
            ylabel="Success fraction",
            ylim=(-0.06, 1.06),
        )
        ax.set_xticks(ticks, labels=list(map(str, ticks)))
        _legend(ax)
    native = d["condition"]["M"]
    pairs = [
        r
        for r in d["paired"]["within_seed"]
        if r["M"] == native and not r["disturbance"] and r["success_difference"] is not None
    ]
    if pairs:
        y = np.arange(len(pairs))
        means = np.array([r["success_difference"] for r in pairs])
        ci = np.array([r["paired_within_seed_percentile_95"] for r in pairs])
        axes[2].errorbar(
            means,
            y,
            xerr=np.maximum(0, np.stack((means - ci[:, 0], ci[:, 1] - means))),
            fmt="o",
            color="#386077",
        )
        axes[2].set_yticks(y, labels=[r["contrast"] for r in pairs])
        axes[2].axvline(0, color="#777", lw=0.8)
    else:
        _empty(axes[2], "No paired nominal rollouts")
    axes[2].set(
        title=f"Paired nominal contrast · M={native}",
        xlabel="Difference in success fraction",
        xlim=(-1.05, 1.05),
    )


def figures(run, job, ds, out):
    """Return named paths to matching PNG/PDF figures plus plot-level chart records."""
    out = Path(out) / "figures"
    out.mkdir(parents=True, exist_ok=True)
    d = _collect(run, job, ds)
    outputs = {"chart-data": write_json(out / "chart-data.json", d)}
    context = f"{ds.task.replace('_', ' ')}  ·  {run.c['profile']}  ·  pipeline seed {job['seed']}"

    def save(fig, name, title):
        fig.suptitle(title + "\n" + context, fontsize=13)
        for ax in fig.axes:
            ax.spines[["top", "right"]].set_visible(False)
            ax.tick_params(labelsize=8)
            ax.grid(axis="y", lw=0.4, color="#dce0e3")
            ax.set_axisbelow(True)
        for ext in ("png", "pdf"):
            path = out / (name + "." + ext)
            fig.savefig(path, dpi=155, bbox_inches="tight", facecolor="white")
            outputs[name + "-" + ext] = path
        plt.close(fig)

    with plt.rc_context(
        {"axes.titlesize": 10, "axes.labelsize": 9, "font.size": 9, "font.family": "DejaVu Sans"}
    ):
        f, ax = plt.subplots(1, 2, figsize=(10, 3.6), layout="constrained")
        _line(ax[0], d["wm_learning"], "model", "step", "score")
        _line(ax[1], d["policy_learning"], "method", "targets", "loss")
        ax[0].set(
            title="World model · diamond marks selected validation score",
            xlabel="Optimizer updates",
            ylabel="Validation forecast score",
        )
        ax[1].set(
            title="Policy · diamond marks last-step EMA selection",
            xlabel="Supervised targets in stage",
            ylabel="Batch training loss",
        )
        save(f, "learning", "Fit and checkpoint selection")
        f, ax = plt.subplots(1, 2, figsize=(10, 3.7), layout="constrained")
        _forecast_plot(ax, d["forecast"], ds.task)
        save(f, "forecast", "Recorded-command forecast errors")
        f = plt.figure(figsize=(13, 3.9), layout="constrained")
        _local_plot(f, d)
        save(f, "local", "Command support and verified local accuracy")
        f = plt.figure(figsize=(11, 8), layout="constrained")
        _teacher_plot(f, d)
        save(f, "teacher", "Corrective supervision and physical audit")
        f = plt.figure(figsize=(13, 3.9), layout="constrained")
        _policy_plot(f, d)
        save(f, "policy", "Matched policy performance and conditional 95% paired intervals")
        f, axes = plt.subplots(1, 2, figsize=(11.5, 4), layout="constrained")
        im = d["student_imitation"]
        targets = ("predicted_history", "actual_history")
        for a, metric, y, title in zip(
            axes,
            ("command_rmse", "actual_gain_vs_unchanged"),
            ("Native command RMSE", "Actual gain over unchanged expert"),
            ("First B sampled student commands", "Actual endpoint + follow-through"),
        ):
            keys = sorted(
                {(r["method"], r.get("source", "A")) for r in im},
                key=lambda x: (x[1], list(METHODS).index(x[0]) if x[0] in METHODS else 20, x[0]),
            )
            for j, cond in enumerate(targets):
                x, ydata = [], []
                for i, (m, source) in enumerate(keys):
                    rows = [
                        r
                        for r in im
                        if r["condition"] == cond
                        and r["stratum"] == "accepted"
                        and r["method"] == m
                        and r.get("source", "A") == source
                    ]
                    if rows and rows[0][metric]["episode_balanced_mean"] is not None:
                        x.append(i + (j - 0.5) * 0.18)
                        ydata.append(rows[0][metric]["episode_balanced_mean"])
                if x:
                    a.scatter(
                        x,
                        ydata,
                        s=45,
                        marker=("o", "D")[j],
                        color=("#b46923", "#346791")[j],
                        label=("Predicted history", "Actual history")[j],
                    )
            if not a.has_data():
                _empty(a, "No accepted held-out student examples with this endpoint")
            else:
                a.set_xticks(range(len(keys)), labels=[f"{m} · {s}" for m, s in keys])
                _legend(a)
                if metric == "actual_gain_vs_unchanged":
                    a.axhline(0, color="#858585", lw=0.8)
            a.set_ylabel(y)
            a.set_title(title)
        save(f, "student", "Accepted held-out examples · means by source and physical case cluster")
        f, ax = plt.subplots(1, 2, figsize=(11, 4.2), layout="constrained")
        bykind = defaultdict(float)
        for r in d["steps"]:
            if r["status"] == "completed":
                bykind[r["kind"]] += r["seconds"]
        ax[0].barh(list(bykind), list(bykind.values()), color="#688ca1")
        ax[0].set(xlabel="Observed stage wall time (s)", title="Completed work in this shard")
        for method in dict.fromkeys(r["method"] for r in d["rollouts"]):
            rows = [
                r
                for r in d["rollouts"]
                if r["status"] == "completed"
                and not r["disturbance"]
                and r["method"] == method
                and r["latency_ms"] is not None
            ]
            by_m = sorted(set(r["M"] for r in rows))
            if by_m:
                ax[1].plot(
                    by_m,
                    [np.median([r["latency_ms"] for r in rows if r["M"] == m]) for m in by_m],
                    marker="o",
                    label=method,
                    color=COLORS[method],
                )
        _legend(ax[1])
        ax[1].set(
            xlabel="Network evaluations",
            ylabel="Median of per-episode median call times (ms)",
            title="Online sampling latency · batch size one",
        )
        save(f, "cost", "Offline cost and online latency")
        horizons = sorted(set(r["lead"] for r in d["spread"]))
        f, axs = plt.subplots(
            1,
            max(1, len(horizons)),
            figsize=(max(5, 3 * len(horizons)), 3.8),
            layout="constrained",
            squeeze=False,
        )
        if not horizons:
            _empty(axs[0, 0], "No ensemble disagreement estimate in this run")
        for ax, h in zip(axs[0], horizons):
            for phase in sorted(set(r["phase"] for r in d["spread"])):
                rs = [r for r in d["spread"] if r["phase"] == phase and r["lead"] == h]
                ax.scatter(
                    [r["spread"] for r in rs],
                    [r["normalized_error"] for r in rs],
                    label=phase,
                    s=12,
                    alpha=0.7,
                )
            ax.set(
                title=f"Lead {h}",
                xlabel="Ensemble RMS disagreement",
                ylabel="Central normalized obs. RMS error",
            )
            _legend(ax)
        save(f, "calibration", "Error and disagreement by native lead and anchor phase")
    return outputs
