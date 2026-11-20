"""Assemble cross-run reports using named manifests. Never selects jobs by modification time."""

import argparse
from collections import Counter
import html
import os
from pathlib import Path

import numpy as np
import yaml

from rechunk.artifacts import file_hash, read, write_json
from rechunk.runner import Run
from .axis_review import review as review_axes
from .cohorts import export
from .gallery import fmt
from .milestone import mdtable, publish
from .support import support_report
from .confirmation import aggregate
from .native_audits import native_audits
from .html_report import publish_html


def release(root, dst, config):
    root, dst = Path(root).resolve(), Path(dst).resolve()
    catalog = yaml.safe_load(Path(config).read_text())

    def link(path, title):
        return f"[{title}]({os.path.relpath(path, dst)})"

    def getruns():
        return {
            k: Run(root / catalog[k]) for k in ("smoke", "first_pilot", "pilot", "confirmation")
        }

    runs = getruns()
    pilot = runs["pilot"]
    confirm = runs["confirmation"]
    axis_page = review_axes(root / catalog["policy_axes"])

    def listed_links(group):
        return [
            (name, root / path)
            for name, path in catalog.get(group, {}).items()
            if (root / path).exists()
        ]

    development_links = listed_links("supplements")

    def page(run):
        return root / "reports" / run.run_id / "index.html"

    def fig(run, task, seed, chart):
        return page(run).parent / task / f"s{seed}/report/figures" / (chart + ".png")

    def summary(run, task, seed):
        return read(run.output(f"{task}/s{seed}/report", "summary"))

    suite = read(root / catalog["policy_axes"])
    axes = {x["name"]: Run(root / x["path"]) for x in suite["entries"]}
    complete = lambda r: all(r.record(j)["status"] in ("completed", "not-run") for j in r.jobs)
    final_ready = complete(confirm)
    final_links = listed_links("final_supplements") if final_ready else []
    supplements = development_links + final_links
    for label, r in runs.items():
        if complete(r):
            related = {"pilot": development_links, "confirmation": final_links}.get(label, ())
            publish(r.plan_path, page(r).parent, related)
            export(r)
            support_report(r)
            native_audits(r)
    records = {}
    for name, r in {**runs, **axes}.items():
        arr = [r.record(j) for j in r.jobs]
        records[name] = dict(
            plan=str(r.plan_path.relative_to(root)),
            config=r.c,
            scope=r.plan["scope"],
            counts=dict(Counter(a["status"] for a in arr)),
            jobs=[
                dict(
                    id=x["id"],
                    status=x["status"],
                    reason=x.get("reason"),
                    wall_seconds=x.get("wall_seconds"),
                    physical_steps=x.get("physical_native_steps"),
                )
                for x in arr
            ],
        )
    deferred = []
    for spec in catalog.get("deferred", []):
        path = root / spec["plan"]
        if not path.exists():
            continue
        pending = Run(path)
        jobs = []
        for key in pending.jobs:
            receipt = pending.record(key)
            state = receipt["status"]
            jobs.append(
                dict(
                    id=key,
                    status="not-run" if state == "planned" else state,
                    reason=spec["reason"] if state == "planned" else receipt.get("reason"),
                    settings=receipt["settings"],
                )
            )
        deferred.append(
            {**spec, "config": pending.c, "planned_budget": pending.plan["estimated"], "jobs": jobs}
        )
    write_json(root / "reports/deferred.json", deferred)
    write_json(root / "reports" / "run-ledger.json", records)
    legend = link(root / "reports" / "run-ledger.json", "Machine-readable job inventory")

    def tag(r, t, s):
        return f"{t}/s{s}/"

    s0 = pilot.c["seeds"][0]
    pd = {t: summary(pilot, t, s0) for t in pilot.c["tasks"]}
    fs = confirm.c["seeds"]
    fd = {s: summary(confirm, "pusht", s) for s in fs} if final_ready else {}
    p_wm = link(
        page(pilot).parent / "WORLD_MODEL_AND_LABEL_REPORT.md",
        "Full development forecast and teacher tables",
    )
    p_policy = link(
        page(pilot).parent / "POLICY_COMPARISON_REPORT.md", "Full development policy tables"
    )
    w = [
        "# World-model and corrective-label report",
        "## What happened on original Push-T",
        "The state model followed the pusher much more accurately than the block. Some optimized commands improved real rejoining even when the model rejected them. The student experiments measure whether that gain carried through to task completion. "
        + link(page(pilot), "Development gallery")
        + " · "
        + p_wm,
        "All strict Push-T fitting used the same 185 original training episodes and train-only normalization. Ten other complete episodes supplied validation diagnostics and a final eleven were reserved for frozen evaluation. Both toy datasets contain 180/10/10 episodes. The number of windows, generated labels and repeated supervised presentations are separate from these physical data counts. "
        + link(dst / "DATASET_CARD.md", "Dataset card")
        + " · "
        + link(root / "splits/pusht.json", "Actual split IDs"),
        "## Recorded and counterfactual forecasts",
        "The table gives episode-balanced mean error ten native commands ahead on development demonstrations. The state ensemble row uses its validation-selected member. Position errors are native coordinate units and angular error uses the wrapped difference in degrees.",
        mdtable(
            ["Push-T predictor", "pusher position", "block position", "block angle (°)"],
            [
                [
                    k,
                    *[
                        fmt(v["10"][m]["episode_mean"])
                        for m in ("position", "block_position", "angle_degrees")
                    ],
                ]
                for k, v in pd["pusht"]["models"].items()
            ],
        ),
        "Increasing a fixed-direction command perturbation from 0 to 20 units raised median block endpoint error from 11.30 to 12.71 on the physical cohort. Median maximum reached-history kNN distances were 0.161 and 0.173. Fresh and revision proposals reached 0.168 and 0.182 respectively. The optimizer reached 0.179 and had median block error 12.32, compared with 14.79 on natural R chunks. These distributions overlap. A small pusher error or support distance alone gave limited information about block error. "
        + link(fig(pilot, "pusht", s0, "local"), "Support and error by command distribution")
        + " · "
        + link(
            root / catalog["supplements"]["Model families under identical physical commands"],
            "Identical-commands comparison including DINO",
        ),
        "At ten steps the learned state predictor had 15.75 units of average block error on recorded commands. Constant-velocity extrapolation had 12.00. The scratch visual model had 34.01. The separately adapted generic DINO model received 160 task-specific updates with frozen externally pretrained features. It had 44.81 units of block error on its smaller 24-case recorded-command evaluation; compare the models on identical commands in the counterfactual supplement. "
        + link(
            root / catalog["supplements"]["Scratch visual readout and recursive forecasts"],
            "Real-frame reconstruction versus recursive prediction",
        )
        + " · "
        + link(
            dst / "docs/WORLD_MODELS.md", "Model families, reliability and data-efficiency screen"
        ),
        "## Acceptance and physical execution",
        "Development cohorts were fixed before filtering. ΔG is the normalized full-history and fixed follow-through cost of unchanged expert commands minus that of the alternative, both from the same physical branch. The table gives actual improvements over comparable measured endpoints. All three development cohorts contained 64 cases.",
    ]

    def auditrow(name, d):
        a = d["accepted_audit"]
        b = d["rejected_audit"]
        l = d["labels"]
        return [
            name,
            f"{l['count']}/{l['attempts']}",
            l["accepted_episodes"],
            f"{a['improved']}/{a['comparable']}",
            fmt(a["median_actual"]),
            f"{b['improved']}/{b['comparable']}",
            fmt(b["median_actual"]),
        ]

    header = [
        "condition",
        "labels accepted",
        "source train episodes",
        "accepted improved",
        "median ΔG",
        "rejected improved",
        "median ΔG",
    ]
    w += [
        mdtable(header, [auditrow(t, d) for t, d in pd.items()]),
        "On Push-T, the most frequent failed criterion was the required relative improvement. The unchanged continuation sometimes left little error to correct. The overlapping counts and sequential funnel preserve cases that failed more than one check. Recorded contact counts are a timing proxy. Independent replay gives physical anchor phases for this cohort and shows where the recorded integers differ. "
        + link(fig(pilot, "pusht", s0, "teacher"), "Acceptance and predicted versus measured gain")
        + " · "
        + link(dst / "docs/CONTACT_TIMING.md", "Replay contact audit"),
        "The fitted linear reference recovers the toy dynamics to numerical precision. On both toy tasks larger local accelerations raised the central predictor’s error. The exact-dynamics and minimum-rejoining witnesses separate a feasible control from a poor solver. On the bounded screen, duplicate elite seeds in the original small-population CEM caused premature variance collapse. The preserved and corrected CEM runs show how much that implementation detail changed acceptance. "
        + link(
            dst / "docs/TEACHER_SCREEN.md", "Eight configurations, exact witnesses and paired clips"
        ),
    ]
    native_path = page(pilot).parent / "physical-task-metrics.json"
    native = read(native_path)["pusht/s17/audit"]["decision"]["True"]
    w.append(
        f"Among model-accepted development cases, the correction increased actual final block–goal overlap in {native['improved_native_metric']}/{native['comparable_native_endpoints']} paired branches. Median overlap change was {fmt(native['median_difference'])}. Rejoining the recorded history and increasing overlap are distinct measured objectives. "
        + link(native_path, "Native progress, early termination and swept clearance by branch")
    )
    w += [
        "## Did natural proposals stay inside the validation support limit?",
        "All 64 verified Push-T physical F and R trajectories and all 64 optimized trajectories stayed below the calibrated joint five-neighbor threshold of 0.552 throughout the ten-command horizon. Substantial block errors remained inside that region. In the single-route toy, 1/64 F, 3/64 R, and 20/64 optimized trajectories crossed the measured threshold of 0.126. Optimization could move the query into sparser regions even when the original generated prefix was nearby. "
        + link(
            page(pilot).parent / "physical-support.json",
            "Every distribution, threshold and measured denominator",
        )
        + ".",
        "For the Push-T terminal history, the 0.16 RMS limit spans 14 coordinates. If every other residual vanished, it would admit roughly 61 native units of pusher x error, 39 units of block x error or a 34.8° orientation discrepancy in one pose. Simultaneous errors share that allowance. The filter therefore enforces a weaker physical endpoint condition than a 0.16-unit position tolerance. "
        + link(
            page(pilot).parent / "physical-support.json",
            "Coordinate and follow-through conversions",
        ),
    ]
    if fd:
        w += [
            "## Frozen Push-T results",
            mdtable(header, [auditrow(f"pipeline {s}", d) for s, d in fd.items()]),
            "Each seed refits the predictor, bootstrap members, baseline and corrective students. The source episodes for fitting stay identical across seeds. The eleven test episodes and the fixed final physical cohort were evaluated only after the development selection was frozen. "
            + link(dst / "docs/CONFIRMATION_SELECTION.md", "Frozen selection")
            + " · "
            + link(
                page(confirm).parent / "WORLD_MODEL_AND_LABEL_REPORT.md",
                "Final per-seed forecast and audit tables",
            ),
        ]
        native_path = page(confirm).parent / "physical-task-metrics.json"
        native = read(native_path)
        overlap_rows = []
        for seed in fs:
            accepted = native[f"pusht/s{seed}/audit"]["decision"].get("True")
            if accepted:
                overlap_rows.append(
                    [
                        seed,
                        accepted["comparable_native_endpoints"],
                        accepted["improved_native_metric"],
                        accepted["unchanged_native_metric"],
                        fmt(accepted["median_difference"]),
                    ]
                )
        if overlap_rows:
            w.extend(
                [
                    "Native block–goal overlap provides a second physical endpoint. The table compares the optimized and unchanged continuations from the same starting state among model-accepted cases. "
                    + link(native_path, "Physical native scores for both branches"),
                    mdtable(
                        [
                            "seed",
                            "comparable pairs",
                            "higher overlap",
                            "equal overlap",
                            "median change",
                        ],
                        overlap_rows,
                    ),
                ]
            )
        forecasts = []
        for seed, d in fd.items():
            state = d["models"]["state"]["10"]
            forecasts.append(
                [
                    seed,
                    state["block_position"]["cases"],
                    fmt(state["position"]["episode_mean"]),
                    fmt(state["block_position"]["episode_mean"]),
                    fmt(state["angle_degrees"]["episode_mean"]),
                    fmt(d["models"]["velocity"]["10"]["block_position"]["episode_mean"]),
                ]
            )
        w.extend(
            [
                "On the eleven held-out episodes, the state predictor tracked pusher position closely. The table compares its ten-command forecast with constant-velocity block extrapolation on the same recorded windows. Means give each source episode equal weight.",
                mdtable(
                    [
                        "seed",
                        "windows",
                        "pusher error",
                        "block error",
                        "angle error (°)",
                        "constant-velocity block error",
                    ],
                    forecasts,
                ),
                "The three physical audits used the same 64 unique starting anchors. The model, proposed commands and accepted subset changed with the pipeline seed. Physical replay identified only one unique anchor at contact onset, limiting what can be inferred about that phase. "
                + link(dst / "docs/FINAL_CONTACT.md", "Measured final contact phases"),
            ]
        )
        coverages = []
        for seed in fd:
            path = page(confirm).parent / "pusht" / f"s{seed}/reliability/summary.json"
            if path.is_file():
                measured = {
                    r["distribution"]: r["episode_mean_coverage"]
                    for r in read(path)["distribution_horizons"]
                    if r["horizon"] == 10
                }
                coverages.append(
                    [
                        seed,
                        *[
                            f"{100 * measured[k]:.1f}%"
                            for k in ("expert_test", "F", "R", "optimizer")
                        ],
                    ]
                )
        if coverages:
            w.extend(
                [
                    "The empirical 90% error bounds were estimated on validation episodes within bins of ensemble spread. The table shows the fraction of ten-command forecasts inside their bound, weighting source episodes equally. The error combines normalized pusher position, block position and block orientation.",
                    mdtable(
                        ["seed", "recorded test", "natural F", "natural R", "optimized"], coverages
                    ),
                ]
            )
    case_examples = []
    example_runs = [(pilot, t, s0, d) for t, d in pd.items()]
    if fd:
        example_runs.append((confirm, "pusht", fs[0], fd[fs[0]]))
    for run, task, seed, data in example_runs:
        index = run.output(f"{task}/s{seed}/audit", "cases")
        files = {Path(v["file"]).stem: index.parent / v["file"] for v in read(index)}
        directory = page(run).parent / task / f"s{seed}/report"
        for role in ("largest actual gain", "largest model optimism", "first rejection"):
            case_id = data["selection"].get(role)
            if case_id not in files:
                continue
            row = read(files[case_id])
            movie = directory / f"{case_id}-branches.mp4"
            case_examples.append(
                [
                    f"{task} · {run.c['profile']}",
                    role,
                    link(movie, case_id) if movie.is_file() else case_id,
                    "accepted" if row["candidate"]["accepted"] else "rejected",
                    fmt(row["delta_pred"]),
                    fmt(row["delta_actual"]),
                    link(files[case_id], "record"),
                ]
            )
    w += [
        "## Case-level evidence",
        f"These are the prespecified extreme and rejection selections for the first listed pipeline seed ({s0}). Each clip synchronizes the common prefix and physical continuations. The full galleries also include fixed-random and median-gain cases.",
        mdtable(
            [
                "condition",
                "selection rule",
                "paired movie",
                "teacher decision",
                "predicted ΔG",
                "actual ΔG",
                "data",
            ],
            case_examples,
        ),
        " · ".join(link(path, name) for name, path in supplements),
        p_wm + " · " + legend,
    ]
    p = [
        "# Matched policy comparison",
        "## Primary Push-T contrast",
        "R+C and F+C receive the same saved predicted histories and optimized target chunks. Their matched-budget success difference measures the additional benefit of revising the generated cache. F, R and the matched-input DDIM policy use the same original episodes. The deployed policy uses no learned dynamics or solver. "
        + link(dst / "docs/POLICIES.md", "Backbone, objective and sampling protocol"),
    ]

    def cell(d, method, pulse, M=8):
        return next(
            v for v in d["policy"] if v["method"] == method and v["M"] == M and v["pulse"] == pulse
        )

    methods = ["F", "R", "F+C", "R+C", "DP"]
    if fd:
        final_statistics = read(aggregate(confirm))
        primary_m = confirm.c["condition"]["M"]
        primary = {
            (v["pipeline_seed"], v["disturbance"]): v
            for v in final_statistics["within_seed"]
            if v["task"] == "pusht" and v["M"] == primary_m and v["contrast"] == "R+C minus F+C"
        }
        rows = []
        for seed, d in fd.items():
            for pulse in (0, 10):
                cs = [cell(d, m, pulse, primary_m) for m in methods]
                rows.append(
                    [
                        seed,
                        pulse,
                        *[f"{v['successes']}/{v['n']}" if v["n"] else "unavailable" for v in cs],
                        fmt(primary.get((seed, pulse), {}).get("success_difference")),
                    ]
                )
        p += [mdtable(["pipeline seed", "pulse", *methods, "R+C − F+C"], rows)]
        ds = [
            r["success_difference"]
            for (_, pulse), r in primary.items()
            if pulse == 0 and r["success_difference"] is not None
        ]
        if ds:
            p.append(
                f"The mean nominal R+C minus F+C success difference over {len(ds)} trained pipelines was {100 * np.mean(ds):+.1f} percentage points, spanning {100 * min(ds):+.1f} to {100 * max(ds):+.1f} points across seeds. Each fitted method was evaluated on the same {final_statistics['expected_reset_count']} final initializations at each seed. The table preserves between-seed variability. "
                + link(
                    page(confirm).parent / "POLICY_COMPARISON_REPORT.md",
                    "All per-seed contrasts, paired intervals, exposure and recovery",
                )
            )
    if fd:
        contrasts = [
            r
            for r in final_statistics["across_seeds"]
            if r["task"] == "pusht"
            and r["M"] == primary_m
            and r["disturbance"] == 0
            and r["contrast"] in ("F+C minus F", "R+C minus R", "R minus F")
        ]
        p.extend(
            [
                "The table isolates the effect of adding corrective examples to each policy and the effect of revising with demonstration-only supervision. Entries are differences in nominal success, in percentage points.",
                mdtable(
                    ["contrast", *[f"seed {s}" for s in fs], "seed mean"],
                    [
                        [
                            r["contrast"],
                            *[
                                f"{100 * r['per_seed'][str(s)]:+.1f}"
                                if str(s) in r["per_seed"]
                                else "—"
                                for s in fs
                            ],
                            f"{100 * r['mean_success_difference']:+.1f}",
                        ]
                        for r in contrasts
                    ],
                ),
            ]
        )
        p.append(
            link(
                page(confirm).parent / "paired-seed-effects.png",
                "Paired differences and per-seed uncertainty",
            )
            + " · "
            + link(
                page(confirm).parent / "paired-seed-effects.json",
                "Exported contrasts and disturbance recovery measurements",
            )
        )
        example_dir = page(confirm).parent / "pusht" / f"s{fs[0]}/report"
        reset = confirm.c["evaluation_seed_base"]
        p.append(
            f"The first listed final reset ({reset}, training seed {fs[0]}) is shown on a shared physical clock for all five policies. The clips overlay planned and issued actions and retain each terminal frame. "
            + link(example_dir / f"policies-s{reset}-pulse0.mp4", "Nominal rollout")
            + " · "
            + link(example_dir / f"policies-s{reset}-pulse10.mp4", "Four-command disturbance")
        )
    if fd:
        recovery = [
            x
            for x in final_statistics["exposure"]
            if x["M"] == primary_m and x["disturbance"] and x["method"] in ("R+C", "F+C")
        ]
        p.append("## Four-command disturbance and observed recovery")
        p.append(
            mdtable(
                [
                    "seed",
                    "method",
                    "exposed / N",
                    "full pulse",
                    "recovered",
                    "post-pulse failures",
                    "median seconds to success among recovered",
                ],
                [
                    [
                        x["seed"],
                        x["method"],
                        f"{x['exposed']}/{x['n']}",
                        x["complete_pulse"],
                        x["recovered"],
                        ", ".join(
                            f"{count} {reason}" for reason, count in x["ended_without_success"].items()
                        ) or ("0" if x["n"] else "—"),
                        fmt(np.median(x["success_after_pulse_seconds"])) if x["recovered"] else "—",
                    ]
                    for x in recovery
                ],
            )
        )
        p.append(
            "Recovery time runs from the end of the four-command pulse to native success. Timeouts remain in the failure column. The per-rollout index records the remaining command budget and progress for each exposed episode."
        )
    p += [
        "## Development experiments",
        "Matched training and inference used H=16, K=4, M=8. Each entry is nominal successes over 12 paired resets per task at pipeline seed 17.",
        mdtable(
            ["condition", *methods],
            [
                [t, *[f"{cell(d, m, 0)['successes']}/{cell(d, m, 0)['n']}" for m in methods]]
                for t, d in pd.items()
            ],
        ),
        "Only the two-route toy showed a sizable nominal R+C advantage in this pilot. No method switched committed side in these nominal runs. The success difference therefore offers limited evidence about route switching. Single-route R+C entered the goal disk on 12/12 runs, yet never met the speed limit inside it. No eligible original supervised decision lay within 0.20 m of the goal. Each anchor requires 16 future commands, so the final 15 observations cannot start a supervised chunk. "
        + link(dst / "docs/TOY_STOPPING.md", "Stopping-speed and coverage audit")
        + " · "
        + link(fig(pilot, "two_routes", s0, "policy"), "Two-route policies and paired outcomes")
        + " · "
        + p_policy,
        "On Push-T, all 12 disturbed episodes at M=8 were exposed for each method. F solved one nominal episode and DP solved one disturbed episode. Movement toward the goal was more common than reaching the native success criterion. Full indexed records include peak and terminal overlap, post-pulse progress, actual clipped commands, time to success, terminal reason and remaining observation budget. "
        + link(pilot.output("pusht/s17/evaluate", "rollouts"), "Rollout records"),
        "## Was the teacher distilled?",
        "The pilot accepted 79 distinct training corrections across 74 episodes. Each augmented student presented 19,200 synthetic targets in 76,800 post-warm decisions. On the 19 accepted validation audit cases, R+C missed the first four corrective commands by 55.18 native units RMS with a fixed sampled noise draw, weighting source episodes equally. Better teacher rejoining did not guarantee accurate student commands. "
        + link(
            pilot.output("pusht/s17/evaluate", "student-R+C"),
            "Commands and physical student branches",
        ),
        "The unchanged-expert-target R+E control used the same warm start, synthetic histories, cache, sampled training IDs and draw multiplicities. R+E and R+C both scored 0/12 nominal and 0/12 disturbed on the development resets. Their mean nominal final overlaps were 0.223 and 0.107 respectively. This pilot supplies no task-success advantage specific to optimizing the labels. "
        + link(
            root
            / catalog["supplements"]["Predicted-history control using unchanged expert targets"],
            "Fixed-cohort control and videos",
        ),
    ]
    if fd:
        imitation = []
        for seed in fs:
            for method in ("F+C", "R+C"):
                job = f"pusht/s{seed}/evaluate"
                key = "student-" + method
                if key not in confirm.record(job).get("outputs", {}):
                    continue
                sample = confirm.output(job, key)
                for r in read(sample)["rejoin_by_stratum"]:
                    if (r["condition"], r["stratum"], r["source"]) != (
                        "predicted_history",
                        "accepted",
                        "A",
                    ):
                        continue
                    imitation.append(
                        [
                            seed,
                            link(sample, method),
                            r["cases"],
                            r["contributing_episodes"],
                            fmt(r["command_rmse"]["episode_balanced_mean"]),
                            fmt(r["actual_gain_vs_unchanged"]["episode_balanced_mean"]),
                        ]
                    )
        if imitation:
            p.extend(
                [
                    "On the frozen model-accepted physical cases, each student received the teacher's predicted decision history. The first four commands of one fixed policy sample were compared with the teacher and then physically executed. Command RMSE uses native Push-T units. Negative physical gain means the student rejoined the reference less closely than the unchanged expert continuation. Means weight the contributing source episodes equally.",
                    mdtable(
                        [
                            "seed",
                            "student records",
                            "cases",
                            "episodes",
                            "teacher command RMSE",
                            "student physical ΔG",
                        ],
                        imitation,
                    ),
                ]
            )
    axis_rows = []
    for name, r in axes.items():
        if name in {"mixture", "unchanged-target"}:
            continue
        if complete(r):
            ix = read(r.output("pusht/s17/evaluate", "rollouts"))
            M = r.c["condition"]["M"]
            vals = []
            for method in methods:
                rows = [
                    v
                    for v in ix
                    if v.get("M") == M and v["disturbance"] == 0 and v["method"] == method
                ]
                vals.append(f"{sum(v['success'] for v in rows)}/{len(rows)}" if rows else "—")
            axis_rows.append([name, r.c["condition"]["H"], r.c["condition"]["K"], M, *vals])
        else:
            axis_rows.append(
                [
                    name,
                    r.c["condition"]["H"],
                    r.c["condition"]["K"],
                    r.c["condition"]["M"],
                    *["pending"] * 5,
                ]
            )
    p += [
        "## Bounded horizon and inference experiments",
        mdtable(["development arm", "H", "K", "trained M", *methods], axis_rows),
        "Changing H/K/M regenerates the relevant cache chains and teacher proposals. The primary pilot also contains inference-only comparisons at M=2 and 4 using the M=8-trained checkpoints. Training and rollout resources, per-seed numbers, error bars conditional on each trained pipeline, and all saved label IDs are linked in the detailed records. "
        + link(root / catalog["policy_axes"], "Resolved pilot-axis manifests")
        + " · "
        + link(axis_page, "H, K and M curves with all paired comparisons")
        + " · "
        + p_policy
        + " · "
        + legend,
    ]
    if complete(axes["mixture"]):
        mix = next(
            arm
            for arm in read(axis_page.parent / "axis-results.json")["arms"]
            if arm["name"] == "mixture"
        )
        mixture_rows = [
            [
                f"{c['synthetic_fraction']:.0%}",
                c["method_family"],
                c["synthetic_targets"],
                c["disturbance"],
                f"{c['successes']}/{c['observed_resets']}" if c["observed_resets"] else c["status"],
                fmt(c["mean_terminal_overlap"]),
            ]
            for c in sorted(
                mix["cells"],
                key=lambda c: (c["synthetic_fraction"], c["method_family"], c["disturbance"]),
            )
            if c["method_family"] in ("F+C", "R+C") and c["budget_mode"] == "matched"
        ]
        p.extend(
            [
                "## Synthetic sampling fraction",
                "The mixture study reused the primary pilot's 79 accepted labels and the same total number of post-warm targets. The table gives actual synthetic presentations and paired Push-T outcomes at M=8 for seed 17. "
                + link(axis_page, "Mixture curves, checkpoints and label provenance"),
                mdtable(
                    [
                        "synthetic fraction",
                        "student",
                        "synthetic presentations",
                        "pulse",
                        "successes / resets",
                        "mean terminal overlap",
                    ],
                    mixture_rows,
                ),
            ]
        )
    # Editorial interpretations below refer to the archived development evidence.
    # Independent reruns always keep their measured tables, even when floating-point,
    # timing or sampling differences change the original research snapshot.
    deferred_link = link(
        root / "reports/deferred.json",
        "Deferred confirmation conditions, reasons, seeds and job configurations",
    )
    w.append(deferred_link)
    p.append(deferred_link)
    evidence_path = Path(config).with_name("release_evidence.json")
    expected = read(evidence_path) if evidence_path.is_file() else {}
    archived = bool(expected) and all(
        (root / k).is_file() and file_hash(root / k) == v for k, v in expected.items()
    )
    if not archived:
        publish(pilot.plan_path, dst, supplements)
        w = [(dst / "WORLD_MODEL_AND_LABEL_REPORT.md").read_text()]
        p = [(dst / "POLICY_COMPARISON_REPORT.md").read_text()]
        if fd:
            for body, name in (
                (w, "WORLD_MODEL_AND_LABEL_REPORT.md"),
                (p, "POLICY_COMPARISON_REPORT.md"),
            ):
                body.append(
                    "## Frozen confirmation\n\n"
                    + link(page(confirm).parent / name, "Measured per-seed confirmation tables")
                )
    (dst / "WORLD_MODEL_AND_LABEL_REPORT.md").write_text("\n\n".join(w) + "\n")
    (dst / "POLICY_COMPARISON_REPORT.md").write_text("\n\n".join(p) + "\n")
    publish_html(dst, root)
    entries = [
        ("World models and corrective labels", root / "reports/world-model-and-labels.html"),
        ("Matched policy comparison", root / "reports/policy-comparison.html"),
        ("Development pilot, all three tasks", page(pilot)),
        ("First one-seed pilot", page(runs["first_pilot"])),
        ("Smoke results", runs["smoke"].output("single_route/s17/report", "gallery")),
        *supplements,
    ]
    if fd:
        entries.insert(
            0, ("Frozen Push-T results, three independently fitted pipelines", page(confirm))
        )
        entries.append(
            (
                "Final paired success differences and within-seed uncertainty",
                page(confirm).parent / "paired-seed-effects.png",
            )
        )
    for name, r in axes.items():
        if complete(r):
            entries.append(
                (name + " · policy-axis results", r.output("pusht/s17/report", "gallery"))
            )
    index = root / "reports/index.html"

    def panel(title, path):
        return f'<li><a href="{html.escape(os.path.relpath(path, index.parent))}">{html.escape(title)}</a></li>'

    index.write_text(
        '<!doctype html><html lang="en"><meta charset="utf-8"><title>ReCHUNK experiment index</title><style>body{font:18px/1.65 system-ui;color:#18313d;max-width:60rem;margin:4rem auto;padding:0 1rem}h1{font-family:Georgia,serif}a{color:#15588a}</style><h1>ReCHUNK experiment index</h1><p>Open a condition to inspect the proposed commands, model predictions, physical branches and sampled student behavior. Each movie links to its case record.</p><ul>'
        + "".join(panel(n, x) for n, x in entries)
        + "</ul></html>"
    )
    return index


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/experiments/release.yaml")
    p.add_argument("--root", type=Path, default=Path("artifacts"))
    p.add_argument("--out", type=Path, default=Path("."))
    a = p.parse_args()
    print(release(a.root, a.out, a.config))
