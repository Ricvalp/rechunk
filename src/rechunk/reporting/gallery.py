"""A local linked review of the complete numerical cohort, including failed branches."""

from collections import Counter
import html
import os
from pathlib import Path

import numpy as np

from rechunk.artifacts import file_hash, read, write_json
from rechunk.visualization.media import (
    audit_frames,
    forecast_frames,
    movie,
    policy_frames,
    solver_frames,
)


def fmt(x):
    return "—" if x is None else f"{x:.4g}"


def rel(out, path):
    return os.path.relpath(Path(path).resolve(), out.resolve())


def read_verified(p, entry):
    path = p.parent / entry["file"]
    if file_hash(path) != entry["sha256"]:
        raise ValueError(f"case payload changed {path}")
    return read(path)


def selected(rows, seed):
    valid = [r for r in rows if r["status"] == "completed"]
    if not valid:
        return {}
    result = {"fixed random": valid[np.random.default_rng(seed).integers(len(valid))]["id"]}
    comparable = sorted(
        (r for r in valid if r["delta_actual"] is not None), key=lambda r: r["delta_actual"]
    )
    if comparable:
        result["median actual gain"] = comparable[len(comparable) // 2]["id"]
        result["largest actual gain"] = comparable[-1]["id"]
        result["largest model optimism"] = max(
            comparable, key=lambda r: r["delta_pred"] - r["delta_actual"]
        )["id"]
    rejects = [r for r in valid if not r["candidate"]["accepted"]]
    if rejects:
        result["first rejection"] = rejects[0]["id"]
    return result


def timeline(out, row):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    c = row["candidate"]
    q = c["q"]
    t = c["t"]
    H = c["H"]
    B = c["B"]
    K = c["K"]
    fig, axes = plt.subplots(3, 1, figsize=(9, 6.8), sharex=True, layout="constrained")
    for j, ax in enumerate(axes[:2]):

        def plot(start, values, label, color):
            ax.plot(
                np.arange(start, start + len(values)),
                np.asarray(values)[:, j],
                ".-",
                color=color,
                label=label,
            )

        plot(t, c["chunk"], "old chunk", "#585879")
        plot(t, c["modeled_prefix"], "modeled prefix", "#597caa")
        plot(q, c["cache"], "retained suffix", "#abc2d5")
        plot(q, c["final_commands"], "corrective commands", "#d15a28")
        plot(q + B, c["reference_target"][B:], "copied expert tail", "#4c8164")
        ax.axvline(q, color="black", lw=0.7, ls=":")
        ax.set_ylabel(f"Command {'xy'[j]} (native)")
    axes[0].legend(ncol=3, fontsize=8)
    ax = axes[2]
    for start, length, y, title, color in (
        (t, K, 3, "predicted prefix", "#597caa"),
        (q, H - K, 2, "cache", "#abc2d5"),
        (q, B, 1, "correction", "#d15a28"),
        (q + B, H - B, 1, "expert tail", "#4c8164"),
        (q + B, c["L_f"], 0, "follow-through", "#314145"),
    ):
        ax.broken_barh([(start, length)], (y - 0.3, 0.6), facecolors=color)
        ax.text(start, y + 0.32, title, fontsize=8)
    ax.set(yticks=[], ylim=(-0.6, 4), xlabel="Reference command index (half-open intervals)")
    fig.suptitle(
        f"{row['id']}  •  synthetic decision q={q}  •  first follow-through observation {q + B + 1}"
    )
    path = out / (row["id"] + "-timeline.png")
    fig.savefig(path, dpi=155)
    plt.close(fig)
    return path


def table(headers, rows):
    esc = lambda s: html.escape(str(s))
    return (
        "<table><thead><tr>"
        + "".join("<th>" + esc(x) + "</th>" for x in headers)
        + "</tr></thead><tbody>"
        + "".join(
            "<tr>" + "".join("<td>" + esc(x) + "</td>" for x in row) + "</tr>" for row in rows
        )
        + "</tbody></table>"
    )


def summary(run, job, ds):
    prefix = job["id"].rsplit("/", 1)[0] + "/"
    get = lambda n, k: run.output(prefix + n, k)
    ip = get("audit", "cases")
    rows = [read_verified(ip, x) for x in read(ip)]
    rp = get("evaluate", "rollouts")
    pp = read(rp)
    lm = get("labels", "labels")
    labels = read(lm)
    models = {}
    for kind in run.c["world"]["families"] + ["reference"]:
        if prefix + "recorded-" + kind not in run.jobs:
            continue
        for name, result in read(get("recorded-" + kind, "scores")).items():
            key = result["central"]
            models[name] = result["summary"][key]
    cfg = run.c["condition"]
    aggs = []
    for m in ("F", "R", "F+C", "R+C", "DP"):
        train = run.record(prefix + m)
        training = read(get(m, "training")) if train["status"] == "completed" else {}
        for M in run.c["evaluation_M"]:
            for mag in (0, 10 if ds.task == "pusht" else 0.25):
                cell = [
                    r
                    for r in pp
                    if r["method"] == m
                    and r.get("M") == M
                    and r["disturbance"] == mag
                    and r["status"] == "completed"
                ]
                exposed = [r for r in cell if r["exposed_commands"] > 0]
                recovery = [r["recovery_steps"] for r in exposed if r["recovery_steps"] is not None]
                aggs.append(
                    dict(
                        method=m,
                        M=M,
                        pulse=mag,
                        n=len(cell),
                        successes=sum(r["success"] for r in cell) if cell else None,
                        exposed=len(exposed) if cell else None,
                        pulse_end_successes=len(recovery) if cell else None,
                        recovery_steps_successes=recovery,
                        recovery_statuses=dict(Counter(r["termination"] for r in exposed)),
                        median_ms=np.median(
                            [r["latency_ms"] for r in cell if r["latency_ms"] is not None]
                        )
                        if cell
                        else None,
                        routes_switched=sum((r["route_switches"] or 0) > 0 for r in cell)
                        if cell and ds.task != "pusht"
                        else None,
                        mean_peak_overlap=np.mean([r["peak_overlap"] for r in cell])
                        if cell and ds.task == "pusht"
                        else None,
                        mean_terminal_overlap=np.mean([r["terminal_overlap"] for r in cell])
                        if cell and ds.task == "pusht"
                        else None,
                        original_targets=training.get("original_targets"),
                        synthetic_targets=training.get("synthetic_targets"),
                        distinct_labels=training.get("unique_synthetic_examples_seen"),
                        reason=train.get("reason"),
                    )
                )
    local = {}
    for key in sorted({k for r in rows for k in r.get("local", {})}):
        cases = [r["local"][key] for r in rows if key in r.get("local", {})]
        measured = [c for c in cases if c.get("physical_errors") and c.get("predicted") is not None]
        names = (
            ["position", "block_position", "angle_degrees"]
            if ds.task == "pusht"
            else ["position", "velocity", "clearance_error"]
        )
        last = {
            m: [
                c["physical_errors"][m][-1]
                for c in measured
                if len(c["physical_errors"][m]) == cfg["K"] + cfg["B"] + cfg["L_f"]
            ]
            for m in names
        }

        def support_median(key):
            peaks = [max(c[key]["kth"]) for c in cases if c.get(key) and len(c[key]["kth"])]
            return float(np.median(peaks)) if peaks else None

        local[key] = dict(
            cases=len(cases),
            full_endpoints=len(last["position"]),
            unavailable_forecasts=len(cases) - len(measured),
            median_endpoint_error={m: np.median(v) if v else None for m, v in last.items()},
            median_max_actual_kNN=support_median("support_actual"),
            median_max_pred_kNN=support_median("support_predicted"),
        )
    out = dict(
        dataset_hash=ds.dataset_hash,
        split_hash=ds.split_hash,
        normalizer_hash=ds.norm_hash,
        task=ds.task,
        train_seed=job["seed"],
        scope=run.plan["scope"],
        split={k: len(v) for k, v in ds.split.items()},
        models=models,
        local=local,
        labels=labels,
        cohort=len(rows),
        case_status=dict(Counter(r["status"] for r in rows)),
        selection=selected(rows, 113),
        policy=aggs,
    )
    for accepted in (True, False):
        group = [
            r for r in rows if r["status"] == "completed" and r["candidate"]["accepted"] == accepted
        ]
        eligible = [r for r in group if r["delta_actual"] is not None]
        out["accepted_audit" if accepted else "rejected_audit"] = dict(
            attempts=len(group),
            comparable=len(eligible),
            improved=sum(r["delta_actual"] > 0 for r in eligible),
            median_actual=np.median([r["delta_actual"] for r in eligible]) if eligible else None,
            median_pred=np.median([r["delta_pred"] for r in eligible]) if eligible else None,
        )
    return out, rows, ip, pp, rp, lm


def report(run, job, ds, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = {**run.c["condition"], "seed": job["seed"]}
    data, rows, ip, policies, rp, lm = summary(run, job, ds)
    path = write_json(out / "summary.json", data)
    parts = []

    def link(path, text):
        return (
            '<a href="'
            + html.escape(rel(out, path), quote=True)
            + '">'
            + html.escape(str(text))
            + "</a>"
        )

    def video(p, title, record):
        parts.append(
            f'<article><h3>{html.escape(title)}</h3><video controls preload="none" poster="{p.stem}.gif" src="{p.name}"></video><p>'
            + link(record, "Numerical record")
            + " · "
            + link(p.with_suffix(".gif"), "GIF preview")
            + "</p></article>"
        )

    parts.extend(
        [
            f"<h1>{ds.task.replace('_', ' ')} · {run.c['profile'].replace('_', ' ')}</h1>",
            f"<p>Pipeline seed {job['seed']}. {data['split']['train']} training episodes. {data['cohort']} fixed physical audit cases. "
            f"Native commands every 0.1 s. H={cfg['H']}, K={cfg['K']}, B={cfg['B']}, M={cfg['M']}.</p>",
            "<p>"
            + link(run.plan_path, "Run manifest")
            + " · "
            + link(path, "Numerical summary")
            + " · "
            + link(lm, "Frozen training-label manifest")
            + " · "
            + link(ip, "Complete audit index")
            + " · "
            + link(rp, "Complete rollout index")
            + "</p>",
        ]
    )
    data_gallery = run.root / "reports/data-review/index.html"
    if data_gallery.exists():
        parts.append(link(data_gallery, "Original data and replay review"))
    visual_path = (
        run.root
        / "reports"
        / run.run_id
        / job["id"].rsplit("/", 1)[0]
        / "visual_review"
        / "index.html"
    )
    if visual_path.exists():
        parts.append(
            "<p>" + link(visual_path, "Visual forecast and reconstruction review") + "</p>"
        )
    parts.append(
        "<h2>Recorded-command forecasts</h2><p>Episode-balanced means at the default ten-command teacher horizon. Distances use native coordinates.</p>"
    )
    metric = (
        ["position", "block_position", "angle_degrees"]
        if ds.task == "pusht"
        else ["position", "velocity"]
    )
    parts.append(
        table(
            ["model", *metric],
            [
                [n, *[fmt(m["10"].get(k, {}).get("episode_mean")) for k in metric]]
                for n, m in data["models"].items()
            ],
        )
    )
    parts.append("<h2>Correction quality</h2>")
    labels = data["labels"]
    parts.append(
        f"<p>{labels['count']} of {labels['attempts']} production proposals passed the frozen model filters, from {labels['accepted_episodes']} training episodes. Physical audit membership was selected before filtering.</p>"
    )
    parts.append(
        table(
            [
                "audit decision",
                "cases",
                "measured endpoints",
                "improved",
                "median predicted gain",
                "median actual gain",
            ],
            [
                [
                    k,
                    *[
                        fmt(data[k + "_audit"][a])
                        for a in (
                            "attempts",
                            "comparable",
                            "improved",
                            "median_pred",
                            "median_actual",
                        )
                    ],
                ]
                for k in ("accepted", "rejected")
            ],
        )
    )
    parts.append("<h2>Matched policy rollouts</h2>")
    parts.append(
        table(
            ["method", "M", "pulse", "success / total", "exposed", "median ms", "status"],
            [
                [
                    r["method"],
                    r["M"],
                    r["pulse"],
                    f"{r['successes']}/{r['n']}" if r["n"] else "—",
                    fmt(r["exposed"]),
                    fmt(r["median_ms"]),
                    r["reason"] or "completed",
                ]
                for r in data["policy"]
            ],
        )
    )
    try:
        from .figures import figures

        figs = figures(run, job, ds, out)
    except ModuleNotFoundError as e:
        if not e.name.endswith(".figures"):
            raise
        figs = {}
    for name, p in figs.items():
        if Path(p).suffix == ".png":
            parts.append(
                f'<figure><a href="{rel(out, p)}"><img loading="lazy" src="{rel(out, p)}"></a><figcaption>{html.escape(name)}</figcaption></figure>'
            )
    parts.append("<h2>Paired cases</h2>")
    mapped = {}
    for k, v in data["selection"].items():
        mapped.setdefault(v, []).append(k)
    for r in rows:
        if r["id"] not in mapped:
            continue
        case = ip.parent / (r["id"] + ".json")
        f = out / (r["id"] + "-branches.mp4")
        movie(f, audit_frames(ds.task, r, cfg))
        video(f, r["id"] + " · " + ", ".join(mapped[r["id"]]), case)
    example = next((r for r in rows if r["id"] == data["selection"].get("fixed random")), None)
    if example:
        case = ip.parent / (example["id"] + ".json")
        for k in ("perturb-0-fixed", "F", "R", "optimizer"):
            if not example.get("local", {}).get(k, {}).get("physical_errors"):
                continue
            f = out / (example["id"] + "-forecast-" + k + ".mp4")
            movie(f, forecast_frames(ds.task, example, k, cfg))
            video(f, "Matched-command forecast · " + k, case)
        if example["candidate"]["solver"]["intermediate"]:
            f = out / (example["id"] + "-optimization.mp4")
            movie(f, solver_frames(ds.task, example, cfg))
            video(f, "Offline optimization at a fixed physical time", case)
        f = timeline(out, example)
        parts.append(
            f'<figure><img src="{f.name}"><figcaption>Label assembly from saved commands. '
            + link(case, "Complete encoded history and masks")
            + "</figcaption></figure>"
        )
    parts.append(
        "<h2>All physical cases</h2><p>" + html.escape(str(data["case_status"])) + "</p><ul>"
    )
    for r in rows:
        parts.append(
            "<li>"
            + link(ip.parent / (r["id"] + ".json"), r["id"])
            + " · "
            + html.escape(str(r.get("phase", "")) + " " + str(r.get("reason", "")))
            + " · "
            + ("accepted" if r.get("candidate", {}).get("accepted") else "rejected or unavailable")
            + "</li>"
        )
    parts.append("</ul><h2>Paired policy executions</h2>")
    seeds = sorted({r["seed"] for r in policies if "seed" in r})
    if seeds:
        for mag in sorted({r["disturbance"] for r in policies if "disturbance" in r}):
            group = [
                read_verified(rp, r)
                for r in policies
                if r.get("seed") == seeds[0] and r["disturbance"] == mag and r["M"] == cfg["M"]
            ]
            f = out / f"policies-s{seeds[0]}-pulse{mag}.mp4"
            movie(f, policy_frames(ds.task, group, job["seed"]))
            video(f, "Shared reset and noise stream · pulse " + str(mag), rp)
    from rechunk.visualization.student_media import student_media

    ev_id = job["id"].rsplit("/", 1)[0] + "/evaluate"
    ev_outputs = {
        key: run.output(ev_id, key)
        for key in run.record(ev_id)["outputs"]
        if key.startswith("student-")
    }
    for clip in student_media(ds.task, ev_outputs, out, cfg):
        video(Path(clip["video"]), clip["title"], Path(clip["record"]))
    html_path = out / "index.html"
    html_path.write_text(
        """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>ReCHUNK experiment review</title><style>body{margin:2rem auto;max-width:1140px;padding:0 18px;font:16px/1.5 system-ui;color:#172d3a;background:#fbfcfa}h1,h2{font-family:Georgia,serif}h2{border-top:1px solid #b6c4bf;padding-top:1rem}table{border-collapse:collapse}td,th{padding:5px 12px;text-align:left;border-bottom:1px solid #ddd}img,video{width:auto;max-width:100%;height:auto}a{color:#08558b}figure{margin:20px 0}article{margin:24px 0}</style><main>"""
        + "".join(parts)
        + "</main></html>"
    )
    return {
        "gallery": html_path,
        "summary": path,
        **{n: p for n, p in figs.items() if Path(p).suffix == ".json"},
    }
