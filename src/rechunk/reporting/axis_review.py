"""Cross-condition development review. Reads only the explicitly named suite and completed indices."""

import argparse
import csv
import html
import os
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from rechunk.artifacts import file_hash, read, write_json
from rechunk.runner import Run
from .figures import COLORS, METHODS


def _plan(root, entry):
    path = (root / entry["path"]).resolve()
    if not path.is_relative_to(root / "manifests") or file_hash(path) != entry["sha256"]:
        raise ValueError("suite references an invalid plan or checksum")
    r = Run(path)
    if r.final:
        raise ValueError("the pilot-axis review accepts only development plans")
    return r


def _ticks(rows, metric):
    measured = [r[metric] for r in rows if r.get(metric) is not None]
    return np.mean(measured) if measured else None


def _state(run, prefix, name):
    stage = run.record(prefix + name)
    return {
        k: stage.get(k)
        for k in (
            "status",
            "reason",
            "outputs",
            "inherited_from",
            "wall_seconds",
            "physical_native_steps",
        )
    }


def _arm(name, run, task, seed):
    pre = f"{task}/s{seed}/"
    c = run.c
    cond = c["condition"]
    methods = list(METHODS) + [m["name"] for m in c.get("policy_controls", [])]
    states = {
        jid[len(pre) :]: _state(run, pre, jid[len(pre) :])
        for jid in run.jobs
        if jid.startswith(pre)
    }

    def ready(stage):
        return states[stage]["status"] == "completed"

    label = {}
    if ready("labels"):
        data = read(run.output(pre + "labels", "labels"))
        label = {
            k: data.get(k)
            for k in (
                "attempts",
                "count",
                "attempt_episodes",
                "accepted_episodes",
                "accepted_phases",
                "sha256",
                "proposal_checkpoint_hash",
                "world_model_checkpoint_hash",
                "signature",
            )
        }
    index = run.output(pre + "evaluate", "rollouts") if ready("evaluate") else None
    index_rows = read(index) if index else []
    groups = {}
    for row in index_rows:
        if row["status"] == "completed" and row.get("cache_mode", "native") == "native":
            k = (row["method"], row["M"], row["disturbance"])
            seen = groups.setdefault(k, {})
            if row["seed"] in seen:
                raise ValueError("duplicate rollout within arm and condition")
            seen[row["seed"]] = row
    cells = []
    for method in methods:
        p = states[method]
        trained = read(run.output(pre + method, "training")) if ready(method) else {}
        display_method = run.jobs[pre + method]["settings"]["method"]
        frac = (
            run.jobs[pre + method]["settings"].get("synthetic_fraction", 0.25)
            if "+" in method
            else 0.0
        )
        for M in c["evaluation_M"]:
            for disturbance in (0, 10 if task == "pusht" else 0.25):
                rows = list(groups.get((method, M, disturbance), {}).values())
                if rows and {r["seed"] for r in rows} != {
                    c["evaluation_seed_base"] + i for i in range(c["rollout_cases"])
                }:
                    raise ValueError("completed rollout cell differs from declared reset list")
                status = (
                    "completed"
                    if rows
                    else (p["status"] if not ready(method) else states["evaluate"]["status"])
                )
                reason = (
                    None
                    if rows
                    else p["reason"]
                    or states["evaluate"]["reason"]
                    or (
                        "rollout index pending"
                        if not ready("evaluate")
                        else "no matched completed rollouts"
                    )
                )
                if not rows and status == "completed":
                    status = "unavailable"
                cells.append(
                    dict(
                        arm=name,
                        method=method,
                        method_family=display_method,
                        H=cond["H"],
                        K=cond["K"],
                        B=cond["B"],
                        training_M=cond["M"],
                        evaluation_M=M,
                        budget_mode="matched" if M == cond["M"] else "inference_only",
                        disturbance=disturbance,
                        synthetic_fraction=frac,
                        status=status,
                        reason=reason,
                        expected_resets=c["rollout_cases"],
                        observed_resets=len(rows),
                        successes=sum(r["success"] for r in rows) if rows else None,
                        success_rate=_ticks(rows, "success"),
                        mean_terminal_overlap=_ticks(rows, "terminal_overlap")
                        if task == "pusht"
                        else None,
                        mean_peak_overlap=_ticks(rows, "peak_overlap") if task == "pusht" else None,
                        episodes_exposed=sum(r["exposed_commands"] > 0 for r in rows)
                        if rows
                        else None,
                        checkpoint_hash=trained.get("checkpoint_hash"),
                        warm_start_hash=trained.get("warm_start_hash"),
                        label_manifest_hash=trained.get("label_manifest_hash"),
                        sampling_trace=trained.get("sampling_trace"),
                        stage_targets=trained.get("stage_targets"),
                        synthetic_targets=trained.get("synthetic_targets"),
                        original_targets=trained.get("original_targets"),
                        distinct_labels=trained.get("unique_synthetic_examples_seen"),
                        parent_policy_reused=bool(states[method]["inherited_from"]),
                    )
                )
    return dict(
        name=name,
        plan=str(run.plan_path.relative_to(run.root)),
        config_hash=run.plan["config_hash"],
        parent=run.c.get("policy_axis_parent"),
        condition=cond,
        labels=label,
        statuses=states,
        inherited=[stage for stage, s in states.items() if s["inherited_from"]],
        gallery=(
            str(run.output(pre + "report", "gallery").relative_to(run.root))
            if ready("report")
            else None
        ),
        rollout_index=str(index.relative_to(run.root)) if index else None,
        rollout_index_hash=file_hash(index) if index else None,
        cells=cells,
    ), groups


def _comparison(a, b):
    ids = sorted(a.keys() & b.keys())
    if not ids:
        return {"paired_resets": 0, "success_difference": None, "terminal_overlap_difference": None}
    d = np.array([int(a[i]["success"]) - int(b[i]["success"]) for i in ids])
    bootstrap = np.random.default_rng(1219).choice(d, (2000, len(d)), replace=True).mean(axis=1)
    terminal = [
        a[i]["terminal_overlap"] - b[i]["terminal_overlap"]
        for i in ids
        if a[i].get("terminal_overlap") is not None and b[i].get("terminal_overlap") is not None
    ]
    return dict(
        paired_resets=len(ids),
        success_difference=d.mean(),
        conditional_success_interval=np.quantile(bootstrap, [0.025, 0.975]),
        terminal_overlap_difference=np.mean(terminal) if terminal else None,
        terminal_overlap_pairs=len(terminal),
        shared_exposure=sum(
            a[i]["exposed_commands"] > 0 and b[i]["exposed_commands"] > 0 for i in ids
        ),
    )


def collect(suite_path):
    suite_path = Path(suite_path).resolve()
    suite = read(suite_path)
    root = suite_path.parents[2]
    task, seed = suite["task"], suite["seed"]
    parent = _plan(root, suite["parent_plan"])
    base, original = _arm("parent", parent, task, seed)
    models = [base]
    contrasts = []
    for entry in suite["entries"]:
        name = entry["name"]
        child = _plan(root, entry)
        if child.c["policy_axis_parent"] != suite["parent_plan"]:
            raise ValueError("axis parent lineage mismatch")
        arm, groups = _arm(name, child, task, seed)
        arm["planned_inheritance"] = entry["reused_stage_names"]
        models.append(arm)
        for cell in arm["cells"]:
            m, mode, M, mag = (
                cell["method"],
                cell["method_family"],
                cell["evaluation_M"],
                cell["disturbance"],
            )
            if cell["parent_policy_reused"]:
                continue
            paired = groups.get((m, M, mag), {})
            ref = "R+C" if mode == "R+E" else mode
            ref_M = base["condition"]["M"]
            original_refs = [("parent H16/K4/B4/M8", ref_M)]
            if M != ref_M:
                original_refs.append(("parent M8-trained at same inference M", M))
            for reference, base_m in original_refs:
                comparison = _comparison(paired, original.get((ref, base_m, mag), {}))
                contrasts.append(
                    dict(
                        arm=name,
                        method=m,
                        disturbance=mag,
                        reference=reference,
                        reference_method=ref,
                        evaluation_M=M,
                        reference_M=base_m,
                        **comparison,
                    )
                )
            if m.startswith("R+C-p"):
                paired_f = groups.get((m.replace("R+C", "F+C", 1), M, mag), {})
                contrasts.append(
                    dict(
                        arm=name,
                        method=m,
                        disturbance=mag,
                        reference="fresh at same mixture",
                        reference_method=m.replace("R+C", "F+C", 1),
                        evaluation_M=M,
                        reference_M=M,
                        **_comparison(paired, paired_f),
                    )
                )
    return root, dict(
        scope="pilot development",
        suite=str(suite_path.relative_to(root)),
        suite_hash=file_hash(suite_path),
        task=task,
        pipeline_seed=seed,
        estimated=suite["estimated"],
        caps=suite["caps"],
        arms=models,
        paired=contrasts,
    )


PANELS = [
    ("Chunk length H", [(8, "short-H"), (16, "parent"), (32, "long-H")]),
    ("Execution length K", [(2, "short-K"), (4, "parent"), (8, "long-K")]),
    ("Matched training M", [(2, "two-evaluations"), (4, "four-evaluations"), (8, "parent")]),
    ("Inference-only M", [(2, "parent"), (4, "parent"), (8, "parent")]),
    ("Synthetic fraction", [(0.1, "mixture"), (0.25, "parent"), (0.5, "mixture")]),
]


def _charts(data, out):
    arms = {r["name"]: r for r in data["arms"]}
    saved = []
    for metric, ylabel in (
        ("success_rate", "Success fraction"),
        ("mean_terminal_overlap", "Mean terminal overlap"),
    ):
        measured = [
            r[metric] for arm in arms.values() for r in arm["cells"] if r[metric] is not None
        ]
        ymax = min(1.0, max(0.25, np.ceil(4 * max(measured, default=0.0)) / 4))
        fig, axes = plt.subplots(2, 5, figsize=(16, 6.5), sharey=True, layout="constrained")
        for col, (title, settings) in enumerate(PANELS):
            for i, mag in enumerate((0, 10 if data["task"] == "pusht" else 0.25)):
                ax = axes[i, col]
                candidates = METHODS if col != 4 else ("F+C", "R+C")
                for j, method in enumerate(candidates):
                    vals = []
                    for x, arm in settings:
                        if arm not in arms:
                            vals.append(np.nan)
                            continue
                        lookup = (
                            method + "-p" + str(int(x * 100))
                            if col == 4 and arm == "mixture"
                            else method
                        )
                        M = x if col in (2, 3) else arms[arm]["condition"]["M"]
                        row = next(
                            (
                                c
                                for c in arms[arm]["cells"]
                                if c["method"] == lookup
                                and c["disturbance"] == mag
                                and c["evaluation_M"] == M
                            ),
                            None,
                        )
                        vals.append(row[metric] if row and row[metric] is not None else np.nan)
                    ax.plot(
                        np.arange(len(settings)) + (j - (len(candidates) - 1) / 2) * 0.042,
                        vals,
                        color=COLORS[method],
                        marker="o",
                        ms=3.8,
                        lw=1.1,
                        label=method,
                    )
                ax.set_xticks(range(len(settings)), labels=[str(x) for x, _ in settings])
                ax.set_xlim(-0.3, len(settings) - 0.7)
                ax.set_ylim(-0.045 * ymax, 1.045 * ymax)
                ax.grid(axis="y", alpha=0.28, lw=0.6)
                ax.spines[["top", "right"]].set_visible(False)
                if i == 0:
                    ax.set_title(title, fontsize=11)
                if col == 0:
                    ax.set_ylabel(("Disturbed" if mag else "Nominal") + " · " + ylabel)
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="outside lower center", ncol=5, frameon=False)
        fig.suptitle(f"{data['task']}  ·  development seed {data['pipeline_seed']}  ·  {ylabel}")
        for ext in ("png", "pdf"):
            path = out / (metric + "." + ext)
            fig.savefig(path, dpi=155, bbox_inches="tight")
            saved.append(path)
        plt.close(fig)
    return saved


def review(suite_path, out=None):
    root, data = collect(suite_path)
    out = Path(out or root / "reports" / Path(suite_path).parent.name)
    out.mkdir(parents=True, exist_ok=True)
    numeric = write_json(out / "axis-results.json", data)
    flat = [c for arm in data["arms"] for c in arm["cells"]]
    csv_path = out / "policy-cells.csv"
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(flat[0]))
        writer.writeheader()
        writer.writerows(flat)
    _charts(data, out)

    def link(p, text):
        return (
            '<a href="'
            + html.escape(os.path.relpath(p, out), quote=True)
            + '">'
            + html.escape(text)
            + "</a>"
        )

    def scalar(v, places=3):
        return (
            "—"
            if v is None
            else f"{v:.{places}f}"
            if isinstance(v, (float, np.floating))
            else str(v)
        )

    def table(headers, rows):
        return (
            "<table><thead><tr>"
            + "".join("<th>" + html.escape(v) + "</th>" for v in headers)
            + "</tr></thead><tbody>"
            + "".join(
                "<tr>" + "".join("<td>" + html.escape(scalar(v)) + "</td>" for v in r) + "</tr>"
                for r in rows
            )
            + "</tbody></table>"
        )

    parts = [
        '<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Policy horizon and mixture comparisons</title>',
        "<style>body{font:16px/1.5 system-ui;max-width:90rem;margin:2rem auto;padding:0 1rem;color:#1b343b}h1,h2{font-family:Georgia,serif}th,td{padding:.3rem .65rem;border-bottom:1px solid #ccd4d3;text-align:left}table{border-collapse:collapse;font-size:.88rem}img{max-width:100%}summary{cursor:pointer}section{overflow-x:auto}</style>",
        f"<h1>Policy horizons, inference budgets and corrective mixtures</h1><p>{data['task']} · development pipeline seed {data['pipeline_seed']}. "
        f"Each available cell uses the same {data['arms'][0]['cells'][0]['expected_resets']} independent resets and disturbance directions. Points use slight horizontal offsets to show tied outcomes. Gaps mark unavailable completed results.</p>",
        link(root / data["suite"], "Explicit suite and caps")
        + " · "
        + link(numeric, "Plot data, parent lineage and paired contrasts")
        + " · "
        + link(csv_path, "All policy cells (CSV)"),
        "<p>The matched-M conditions train the cache producer and freeze teacher proposals at the indicated M. The inference-only curve resamples each original M=8-trained checkpoint at M=2, 4 and 8. "
        "Changing K leaves the native physical command interval at 0.1 s. K=2 also sets B=2 to satisfy the correction bound. "
        "The mixture and unchanged-target arms reuse the parent label file. Each other child generates fresh projected proposals and corrective labels for its own horizon and budget.</p>",
    ]
    for metric in ("success_rate", "mean_terminal_overlap"):
        parts.append(
            '<figure><img src="'
            + metric
            + '.png"><figcaption>'
            + link(out / (metric + ".pdf"), "Export figure as PDF")
            + "</figcaption></figure>"
        )
    overview = []
    for a in data["arms"]:
        cond = a["condition"]
        l = a["labels"]
        states = Counter(s["status"] for s in a["statuses"].values())
        coverage = f"{l['count']}/{l['attempts']}" if l else None
        r = "reused" if "labels" in a["inherited"] else "generated" if l else "pending"
        overview.append(
            [
                a["name"],
                cond["H"],
                cond["K"],
                cond["B"],
                cond["M"],
                coverage,
                l.get("accepted_episodes"),
                r,
                a["statuses"]["evaluate"]["status"],
                ", ".join(f"{n} {k}" for k, n in states.items()),
            ]
        )
    parts.extend(
        [
            "<h2>Realized label coverage and execution status</h2>",
            table(
                [
                    "Arm",
                    "H",
                    "K",
                    "B",
                    "Train M",
                    "Accepted / attempted",
                    "Accepted source episodes",
                    "Labels",
                    "Evaluation",
                    "Stages",
                ],
                overview,
            ),
        ]
    )
    parts.append(
        "<h2>Shared-reset differences</h2><p>Within-arm differences use the same initialization ID, pulse condition and pipeline seed. "
        "Both the stage-matched native parent M=8 and the parent evaluated at the same M are recorded for low-M child comparisons. Conditional intervals resample initialization IDs. "
        "Measurements here come from a single development training seed.</p>"
    )
    for arm in data["arms"]:
        name = arm["name"]
        parts.append(
            "<details><summary>"
            + html.escape(name)
            + " · "
            + html.escape(arm["statuses"]["evaluate"]["status"])
            + "</summary><section>"
        )
        pointers = [link(root / arm["plan"], "Child plan" if name != "parent" else "Parent plan")]
        for k, label in (("rollout_index", "Rollout records"), ("gallery", "Per-arm gallery")):
            if arm[k]:
                pointers.append(link(root / arm[k], label))
        parts.append(
            "<p>"
            + " · ".join(pointers)
            + "</p><p>Completed inherited stages: "
            + html.escape(", ".join(arm["inherited"]) or "none")
            + "</p>"
        )
        parts.append(
            table(
                [
                    "Method",
                    "Eval M",
                    "Pulse",
                    "Success / resets",
                    "Exposed",
                    "Terminal overlap",
                    "Stage targets",
                    "Synthetic draws",
                    "Distinct labels",
                    "Status",
                ],
                [
                    [
                        c["method"],
                        c["evaluation_M"],
                        c["disturbance"],
                        f"{c['successes']}/{c['observed_resets']}"
                        if c["observed_resets"]
                        else None,
                        c["episodes_exposed"],
                        c["mean_terminal_overlap"],
                        c["stage_targets"],
                        c["synthetic_targets"],
                        c["distinct_labels"],
                        c["status"] + (" · " + c["reason"] if c["reason"] else ""),
                    ]
                    for c in arm["cells"]
                ],
            )
        )
        compared = [r for r in data["paired"] if r["arm"] == name]
        if compared:
            parts.append(
                table(
                    [
                        "Method",
                        "Reference",
                        "Reference method",
                        "Pulse",
                        "Paired resets",
                        "Δ success",
                        "Δ terminal overlap",
                    ],
                    [
                        [
                            p["method"],
                            p["reference"],
                            p["reference_method"],
                            p["disturbance"],
                            p["paired_resets"],
                            p["success_difference"],
                            p["terminal_overlap_difference"],
                        ]
                        for p in compared
                    ],
                )
            )
        parts.append("</section></details>")
    path = out / "index.html"
    path.write_text("".join(parts) + "</html>")
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    print(review(args.suite, args.out))
