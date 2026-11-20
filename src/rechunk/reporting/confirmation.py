"""Condense the frozen, paired Push-T results without pooling repeated resets as independent seeds."""

from pathlib import Path
import argparse
from collections import Counter, defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from rechunk.artifacts import read, write_json, file_hash
from rechunk.policies.diagnostics import paired_contrasts


def validate_cohort(run, job, entries):
    """Require each fitted method to retain every declared reset, including failures."""
    schema = run.c["condition"]
    prefix = job["id"].rsplit("/", 1)[0] + "/"
    resets = set(
        range(run.c["evaluation_seed_base"], run.c["evaluation_seed_base"] + run.c["rollout_cases"])
    )
    groups = defaultdict(list)
    method_hashes = {}
    omitted = {r["method"]: r.get("reason") for r in entries if r["status"] == "not-run"}
    pulse = 10 if job["task"] == "pusht" else 0.25
    for r in entries:
        if r["status"] == "not-run":
            continue
        if (
            r["status"] != "completed"
            or r["training_seed"] != job["seed"]
            or (r["H"], r["K"]) != (schema["H"], schema["K"])
            or r["M"] not in run.c["evaluation_M"]
            or r["disturbance"] not in (0, pulse)
            or r.get("cache_mode", "native") != "native"
            or type(r["success"]) is not bool
        ):
            raise ValueError(
                "final rollout has an incompatible condition, seed, or success indicator"
            )
        if r["method"] not in method_hashes:
            stage = run.record(prefix + r["method"])
            method_hashes[r["method"]] = stage.get("outputs", {}).get("policy", {}).get("sha256")
        if r["checkpoint_hash"] != method_hashes[r["method"]]:
            raise ValueError("rollout checkpoint differs from the named final policy")
        groups[r["method"], r["M"], r["disturbance"]].append(r["seed"])
    for method in ("F", "R", "F+C", "R+C", "DP"):
        stage = run.record(prefix + method)
        if stage["status"] == "not-run" and method in omitted:
            if any(key[0] == method for key in groups):
                raise ValueError(f"unavailable {method} also has outcome records")
            continue
        if stage["status"] != "completed" or method in omitted:
            raise ValueError(f"missing final policy stage or inconsistent omission for {method}")
        for M in run.c["evaluation_M"]:
            for mag in (0, pulse):
                ids = groups[method, M, mag]
                if len(ids) != len(resets) or set(ids) != resets:
                    raise ValueError(
                        f"incomplete or duplicate final reset cohort at {job['id']} {method} M={M}, pulse={mag}"
                    )
    rows = [
        dict(r, task=job["task"], pipeline_seed=job["seed"])
        for r in entries
        if r["status"] == "completed"
    ]
    return rows, omitted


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
    missing = {}
    for j in run.jobs.values():
        if j["kind"] != "evaluate":
            continue
        p = run.output(j["id"], "rollouts")
        inputs[j["id"]] = file_hash(p)
        source_rows, omissions = validate_cohort(run, j, read(p))
        rows.extend(source_rows)
        missing[j["id"]] = omissions
    comparison = paired_contrasts(rows)
    exposure = []
    for task in run.c["tasks"]:
        for seed in run.c["seeds"]:
            for method in ("F", "R", "F+C", "R+C", "DP"):
                for M in run.c["evaluation_M"]:
                    for mag in (0, 10 if task == "pusht" else 0.25):
                        rs = [
                            r
                            for r in rows
                            if r["task"] == task
                            and r["pipeline_seed"] == seed
                            and r["method"] == method
                            and r["M"] == M
                            and r["disturbance"] == mag
                        ]
                        exposed = [r for r in rs if r["exposed_commands"]]
                        ended = [r for r in exposed if r["pulse_end"] is not None]
                        ticks = [
                            r["recovery_steps"] for r in ended if r["recovery_steps"] is not None
                        ]
                        exposure.append(
                            dict(
                                task=task,
                                seed=seed,
                                method=method,
                                M=M,
                                disturbance=mag,
                                n=len(rs),
                                successes=sum(r["success"] for r in rs) if rs else None,
                                exposed=len(exposed) if rs else None,
                                complete_pulse=len(ended) if rs else None,
                                recovered=len(ticks) if rs else None,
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
            expected_reset_count=run.c["rollout_cases"],
            reset_range=[
                run.c["evaluation_seed_base"],
                run.c["evaluation_seed_base"] + run.c["rollout_cases"] - 1,
            ],
            unavailable_methods=missing,
            exposure=exposure,
            **comparison,
        ),
    )
    by_seed = comparison["within_seed"]
    labels = [
        "R+C minus F+C",
        "R+C minus R",
        "F+C minus F",
        "R minus F",
        "R+C minus DP",
        "F minus DP",
    ]
    conditions = sorted({(r["task"], r["M"], r["disturbance"]) for r in by_seed})
    fig, axes = plt.subplots(
        1,
        len(conditions),
        figsize=(6.4 * len(conditions), 4.3),
        layout="constrained",
        squeeze=False,
        sharey=True,
        sharex=True,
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
        f"{run.c['rollout_cases']} paired final resets · within-pipeline 95% bootstrap intervals"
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
