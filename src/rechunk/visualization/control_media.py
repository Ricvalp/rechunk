"""Matched inference controls: a physical clock and a per-panel budget/cache label."""

import html
import os
from pathlib import Path


from rechunk.artifacts import read
from .media import frame, movie, panel


def frames(task, rows, init, seed):
    length = max(r["native_steps"] for r in rows)
    for t in range(length + 1):
        panels = []
        for row in rows:
            n = row["native_steps"]
            idx = min(t, n)
            calls = row["calls"]
            last = calls[min(idx // row["K"], len(calls) - 1)] if calls else {}
            u = row["issued"][idx - 1] if idx else None
            pulse = (
                row["pulse_start"] is not None
                and row["pulse_start"] <= idx < row["pulse_start"] + 4
            )
            note = (
                "terminal · " + row["termination"]
                if t >= n
                else "disturbance pulse"
                if pulse
                else "native physical execution"
            )
            panels.append(
                panel(
                    task,
                    f"{row['method']} · M{row['M']} · {row['cache_mode']}",
                    row["observations"],
                    idx,
                    command=u,
                    plan=last.get("chunk"),
                    cache=last.get("cache"),
                    subtitle=note,
                )
            )
        yield frame(
            panels,
            f"{task}  reset {init}  pipeline seed {seed}  ·  paired physical command {t}  ·  H{rows[0]['H']} K{rows[0]['K']}",
            "Blue simulator pose  ·  Red issued absolute command  ·  Grey plan  ·  Violet cache  ·  Terminal frames held",
        )


def render(source, results):
    summary = read(results)
    diagnostic = Path(results).parent
    plan = read(diagnostic / "plan.json")
    task = plan["spec"]["task"]
    seed = plan["spec"]["pipeline_seed"]
    reset = min(r["seed"] for r in summary["cases"])
    out = source.root / "reports" / diagnostic.name
    out.mkdir(parents=True, exist_ok=True)

    def link(p, label):
        return (
            f'<a href="{html.escape(os.path.relpath(p, out), quote=True)}">{html.escape(label)}</a>'
        )

    parts = [
        '<!doctype html><html lang="en"><meta charset="utf-8"><title>Inference controls</title>',
        "<style>body{font:16px/1.5 system-ui;max-width:78rem;margin:2rem auto;padding:0 1rem;color:#172d3a}video{max-width:100%}th,td{padding:.35rem .6rem;text-align:left}table{border-collapse:collapse}tr{border-bottom:1px solid #c4cecb}</style>",
        f"<h1>Push-T inference controls</h1><p>Pipeline seed {seed}. All conditions use the same 12 development resets, initial Gaussian draws and native disturbance rule. "
        "Timings are from one CPU evaluation lane on a shared host.</p>",
        link(results, "Full paired numerical results")
        + " · "
        + link(diagnostic / "plan.json", "Case plan and resource caps"),
        "<table><tr><th>Policy</th><th>M</th><th>Cache</th><th>Pulse</th><th>Success</th><th>Native reference</th><th>Mean terminal overlap</th><th>First replan command RMSE</th></tr>",
    ]
    for c in summary["cells"]:
        first = c["median_first_replan_paired_K_rmse"]
        parts.append(
            "<tr>"
            + "".join(
                "<td>" + html.escape(str(v)) + "</td>"
                for v in (
                    c["method"],
                    c["M"],
                    c["cache_mode"],
                    c["disturbance"],
                    f"{c['successes']}/{c['episodes']}",
                    f"{c['reference_successes']}/{c['episodes']}",
                    round(c["mean_terminal_overlap"], 3),
                    "—" if first is None else round(first, 2),
                )
            )
            + "</tr>"
        )
    parts.append(
        "</table><p>First-replan comparisons share the identical measured history and policy noise. Later actions use histories reached by each policy.</p>"
    )
    for m in ("DP", "R", "R+C"):
        cases = [
            r
            for r in summary["cases"]
            if r["seed"] == reset and r["disturbance"] == 0 and r["method"] == m
        ]
        if not cases:
            continue
        paths = [diagnostic / r["file"] for r in cases]
        rows = [read(p) for p in paths]
        original = source.root / rows[0]["reference"]
        rows.insert(0, read(original))
        paths.insert(0, original)
        video = movie(out / f"{m}-paired-{reset}.mp4", frames(task, rows, reset, seed))
        parts.append(
            f'<h2>{m} · predefined first nominal reset {reset}</h2><video controls preload="none" src="{video.name}" poster="{video.stem}.gif"></video><p>'
            + " · ".join(link(p, "Record " + str(i + 1)) for i, p in enumerate(paths))
            + " · "
            + link(video.with_suffix(".gif"), "GIF")
            + "</p>"
        )
    parts.append("<h2>All paired physical records</h2><ul>")
    for r in summary["cases"]:
        parts.append("<li>" + link(diagnostic / r["file"], r["id"]) + "</li>")
    parts.append("</ul></html>")
    gallery = out / "index.html"
    gallery.write_text("".join(parts))
    return gallery
