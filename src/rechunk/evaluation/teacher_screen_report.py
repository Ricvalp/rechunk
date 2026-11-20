"""Local screen report built from immutable per-case evaluation records."""

from pathlib import Path
import html

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from rechunk.artifacts import read
from rechunk.visualization.media import movie, audit_frames


def report(out, result):
    rows = result["results"]
    done = [r for r in rows if r["status"] == "completed"]
    tasks = list(dict.fromkeys(r["task"] for r in rows))
    fig, axes = plt.subplots(
        len(tasks), 2, figsize=(12, 3.7 * len(tasks)), squeeze=False, constrained_layout=True
    )
    titles = ["Predicted and measured change in G", "Accepted and physically improved cases"]
    for (ax, bx), task in zip(axes, tasks):
        these = [r for r in done if r["task"] == task]
        x = np.arange(len(these))
        if not these:
            continue
        for k, r in enumerate(these):
            cases = [read(out / f) for f in r["case_records"]]
            vals = [
                a["delta_actual"]
                for a in cases
                if a.get("status") == "completed" and a["delta_actual"] is not None
            ]
            ax.scatter(
                np.full(len(vals), k),
                vals,
                alpha=0.3,
                s=10,
                color="#3571a2",
                label="case" if k == 0 else None,
            )
        ax.plot(
            x,
            [r["mean_predicted_gain"] for r in these],
            "s--",
            label="predicted mean",
            color="#d87535",
        )
        ax.plot(x, [r["mean_actual_gain"] for r in these], "o-", label="real mean", color="#24648e")
        bx.bar(
            x - 0.18,
            [r["accepted"] for r in these],
            width=0.36,
            label="model accepted",
            color="#7a67a2",
        )
        bx.bar(
            x + 0.18,
            [r["physically_improved"] for r in these],
            width=0.36,
            label="actual ΔG > 0",
            color="#488778",
        )
        bx.set_ylim(0, max(r["cases"] for r in these) + 1)
        for axis, title in zip((ax, bx), titles):
            axis.set_xticks(
                x, [r["name"].replace("_", " ") for r in these], rotation=25, ha="right"
            )
            axis.set_title(task + " · " + title)
            axis.legend(fontsize=8)
            axis.grid(axis="y", alpha=0.2)
        ax.axhline(0, color="#444", lw=0.6)
        ax.set_ylabel("ΔG, normalized squared residual")
        bx.set_ylabel("Count")
    fig.savefig(out / "teacher_screen.png", dpi=150)
    fig.savefig(out / "teacher_screen.pdf")
    plt.close(fig)
    videos = []
    for task in tasks:
        r = next((r for r in done if r["task"] == task and r["name"] in ("cem", "cem_v2")), None)
        if not r:
            continue
        rows_c = [read(out / f) for f in r["case_records"]]
        first = next((i for i, c in enumerate(rows_c) if c.get("status") == "completed"), None)
        if first is None:
            continue
        row = rows_c[first]
        stem = task + "-" + r["name"] + "-first-validation"
        movie(
            out / (stem + ".mp4"),
            audit_frames(task, row, row["candidate"] | {"seed": row["case_seed"]}),
        )
        videos.append(
            f'<section><h3>{task} · CEM · first verified proposal</h3><video controls preload="none" src="{stem}.mp4"></video><p><a href="{r["case_records"][first]}">Numerical record</a> · <a href="{stem}.gif">GIF</a></p></section>'
        )
    intro = (
        "All configurations use the same frozen validation proposals. The baseline row reuses its original audit. "
        "The alternative solvers and horizons are development diagnostics. The production label acceptance rules and students are unchanged. "
        "Each branch starts with a verified source A replay. Improvement is a decrease in normalized terminal-history and follow-through cost, excluding edit cost. "
        "Changing B or follow-through changes the physical time and objective, so mean gains across these settings measure different endpoints."
    )
    lines = [
        "# Bounded teacher screen",
        "",
        intro,
        "",
        "| Task | Setting | Cases | Accepted | Measured improvements / comparable | Mean predicted ΔG | Mean actual ΔG | Solver forward / backward transitions per case | Median solver ms |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    trs = []

    def value(n):
        return "—" if n is None else f"{n:.4g}"

    for r in rows:
        if r["status"] != "completed":
            continue
        parts = [
            r["task"],
            r["name"],
            r["cases"],
            r["accepted"],
            f"{r['physically_improved']}/{r['comparable']}",
            value(r["mean_predicted_gain"]),
            value(r["mean_actual_gain"]),
            f"{r['forward_per_case']:g} / {r['backward_per_case']:g}",
            value(r["median_solver_ms"]),
        ]
        lines.append("| " + " | ".join(map(str, parts)) + " |")
        trs.append("<tr>" + "".join(f"<td>{html.escape(str(s))}</td>" for s in parts) + "</tr>")
    reach_text = (
        "The toy reference minimizes G separately from the edit-penalized teacher objective. Exact free-space dynamics make the stacked "
        "normalized residual affine in the corrective commands. Unconstrained least squares and a convex supporting-plane bound over the paired native action/edit balls bound the minimum from below. "
        "SLSQP seeks a feasible sequence within the two balls. A witness must pass swept obstacle, workspace, early-termination, terminal RMS and follow-through RMS checks. "
        "A lower bound above the sum of the two allowed squared residual contributions rules out meeting both thresholds. All other cases remain unresolved unless there is a witness. "
        "Acceptance also checks support, disagreement and improvement; these feasibility results answer only the residual question."
    )
    lines += [
        "",
        "## Exact toy minimum rejoining cost",
        "",
        reach_text,
        "",
        "| Task | Setting | Evaluated | Feasible witnesses meeting both tolerances | Bounds forcing failure | Unresolved |",
        "|---|---|---:|---:|---:|---:|",
    ]
    reachrows = []
    for r in done:
        a = r.get("minimum_G")
        if not a:
            continue
        unresolved = a["comparable"] - a["witness_both"] - a["certified_failure"]
        parts = [
            r["task"],
            r["name"],
            a["comparable"],
            a["witness_both"],
            a["certified_failure"],
            unresolved,
        ]
        lines.append("| " + " | ".join(map(str, parts)) + " |")
        reachrows.append("<tr>" + "".join(f"<td>{s}</td>" for s in parts) + "</tr>")
    line = "Adam counts backward transitions separately. The four CEM rounds of ten candidates approximate the total transition count of 20 one-start Adam updates plus their backward passes. Forward/backward cost, vectorization and CPU contention make the measured times differ. Counts include initial/final objective evaluations."
    lines += [
        "",
        "## Solver and execution accounting",
        "",
        line,
        "",
        f"Additional simulator native commands: {sum(r['native_steps'] for r in done)}. Training runs: 0. GPU-hours: 0. CPU jobs ran sequentially, potentially alongside the parent pilot. Case clusters are source episodes. No case was removed after rejection.",
        "",
        "[Numerical index, rejection counts and case paths](summary.json) · [Audits and screen gallery](index.html) · [Frozen job manifest](plan.json)",
    ]
    (out / "REPORT.md").write_text("\n".join(lines) + "\n")
    case_links = []
    for r in done:
        items = " ".join(
            f'<a href="{f}">{Path(f).stem.split("-")[-1]}</a>' for f in r["case_records"]
        )
        case_links.append(f"<li>{r['task']} · {r['name']} · {items}</li>")
    (
        out / "index.html"
    ).write_text(f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Bounded teacher screen</title><style>
    body{{font:16px/1.55 system-ui;color:#182430;max-width:1150px;margin:2rem auto;padding:0 1rem}}p{{max-width:85ch}}table{{border-collapse:collapse;font-size:14px}}th,td{{padding:.4rem .55rem;border-bottom:1px solid #d6dbe0;text-align:right}}th:first-child,td:first-child{{text-align:left}}img,video{{display:block;max-width:100%}}a{{color:#14537e}}section{{max-width:800px}}
    </style><h1>Bounded teacher screen</h1><p>{intro}</p><p><a href="summary.json">Complete numerical index</a> · <a href="plan.json">Prespecified plan and caps</a> · <a href="REPORT.md">Markdown report</a></p>
    <img src="teacher_screen.png" alt="Predicted and real improvements and counts by teacher configuration"><p><a href="teacher_screen.pdf">Vector figure</a></p><table><thead><tr>
    <th>Task</th><th>Setting</th><th>Cases</th><th>Accepted</th><th>Real gains / comparable</th><th>Mean predicted gain</th><th>Mean real gain</th><th>Forward / backward</th><th>Median ms</th>
    </tr></thead><tbody>{"".join(trs)}</tbody></table><p>{line}</p><h2>Exact toy minimum rejoining cost</h2><p>{reach_text}</p><table><tr><th>Task</th><th>Setting</th><th>Cases</th><th>Witnesses</th><th>Certified failures</th><th>Unresolved</th></tr>{"".join(reachrows)}</table><h2>Paired execution</h2>{"".join(videos)}<h2>All proposed cases</h2><ul>{"".join(case_links)}</ul></html>""")
