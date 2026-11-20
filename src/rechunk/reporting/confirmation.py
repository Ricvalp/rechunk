"""Condense the frozen, paired Push-T results without pooling repeated resets as independent seeds."""

from pathlib import Path
import argparse
from collections import Counter

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from rechunk.artifacts import read, write_json, file_hash
from rechunk.policies.diagnostics import paired_contrasts


def aggregate(run):
    if not run.final:
        raise ValueError("a frozen confirmation plan is required")
    freeze = read(run.plan_path.parent / "frozen.json")
    if freeze["config_hash"] != run.plan["config_hash"]:
        raise ValueError("wrong freeze receipt")
    out = run.root / "reports" / run.run_id
    out.mkdir(exist_ok=True, parents=True)
    rows = []
    inputs = {}
    for j in run.jobs.values():
        if j["kind"] != "evaluate":
            continue
        p = run.output(j["id"], "rollouts")
        inputs[j["id"]] = file_hash(p)
        rows.extend(
            dict(r, task=j["task"], pipeline_seed=j["seed"])
            for r in read(p)
            if r["status"] == "completed"
        )
    comparison = paired_contrasts(rows)
    exposure = []
    for task in run.c["tasks"]:
        for seed in run.c["seeds"]:
            for method in ("F", "R", "F+C", "R+C", "DP"):
                for mag in (0, 10 if task == "pusht" else 0.25):
                    rs = [
                        r
                        for r in rows
                        if r["task"] == task
                        and r["pipeline_seed"] == seed
                        and r["method"] == method
                        and r["disturbance"] == mag
                    ]
                    exposed = [r for r in rs if r["exposed_commands"]]
                    ended = [r for r in exposed if r["pulse_end"] is not None]
                    ticks = [r["recovery_steps"] for r in ended if r["recovery_steps"] is not None]
                    exposure.append(
                        dict(
                            task=task,
                            seed=seed,
                            method=method,
                            disturbance=mag,
                            n=len(rs),
                            successes=sum(r["success"] for r in rs),
                            exposed=len(exposed),
                            complete_pulse=len(ended),
                            recovered=len(ticks),
                            success_after_pulse_seconds=[t * 0.1 for t in ticks],
                            ended_without_success=Counter(
                                r["termination"] for r in ended if not r["success"]
                            ),
                            mean_progress_after_pulse=np.mean(
                                [r["post_pulse_progress"] for r in ended]
                            )
                            if ended
                            else None,
                            exposure_status=Counter(r["exposure_status"] for r in rs),
                        )
                    )
    path = write_json(
        out / "paired-seed-effects.json",
        dict(
            config_hash=run.plan["config_hash"],
            index_checksums=inputs,
            interpretation="Each confidence interval resamples paired resets within a fixed fitted pipeline. The mean treats each pipeline as one unit. The same final reset list is used across seeds.",
            exposure=exposure,
            **comparison,
        ),
    )
    by_seed = comparison["within_seed"]
    labels = ["R+C minus F+C", "R+C minus R", "F+C minus F", "R minus F", "F minus DP"]
    conditions = sorted({(r["task"], r["M"], r["disturbance"]) for r in by_seed})
    fig, axes = plt.subplots(
        1,
        len(conditions),
        figsize=(6.4 * len(conditions), 4.3),
        layout="constrained",
        squeeze=False,
        sharey=True,
    )
    colors = ["#1c626c", "#b55226", "#675498"]
    for (task, m, mag), ax in zip(conditions, axes[0]):
        cond = [r for r in by_seed if (r["task"], r["M"], r["disturbance"]) == (task, m, mag)]
        for n, seed in enumerate(run.c["seeds"]):
            points = {
                r["contrast"]: r
                for r in cond
                if r["pipeline_seed"] == seed and r["success_difference"] is not None
            }
            for i, label in enumerate(labels):
                if label not in points:
                    continue
                r = points[label]
                x = r["success_difference"] * 100
                lo, hi = np.array(r["paired_within_seed_percentile_95"]) * 100
                y = i + (n - (len(run.c["seeds"]) - 1) / 2) * 0.18
                color = colors[n % len(colors)]
                ax.plot([lo, hi], [y, y], color=color, lw=1)
                ax.scatter(x, y, color=color, s=21, label=f"seed {seed}" if i == 0 else None)
        ax.axvline(0, color="#555b60", lw=0.8)
        ax.set(
            yticks=np.arange(len(labels)),
            yticklabels=labels,
            xlabel="Difference in native success (percentage points)",
            title=f"{task} · M={m} · pulse={mag:g}",
        )
        ax.grid(axis="x", alpha=0.18)
        ax.legend(fontsize=8)
    axes[0, 0].invert_yaxis()
    fig.suptitle(
        "Paired final resets, conditional 95% bootstrap intervals for each trained pipeline"
    )
    for ext in ("png", "pdf"):
        fig.savefig(out / ("paired-seed-effects." + ext), dpi=170)
    plt.close(fig)
    return path


if __name__ == "__main__":
    from rechunk.runner import Run

    p = argparse.ArgumentParser()
    p.add_argument("--plan", type=Path, required=True)
    print(aggregate(Run(p.parse_args().plan)))
