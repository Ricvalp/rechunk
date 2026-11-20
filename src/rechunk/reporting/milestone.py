"""Publish numerical milestone tables from an explicit, complete run manifest."""

import argparse
from collections import defaultdict
import html
import os
from pathlib import Path

import numpy as np

from rechunk.artifacts import read
from rechunk.data import Dataset
from rechunk.runner import Run
from .gallery import fmt, read_verified


def mdtable(labels, rows):
    def fmtrow(xs):
        return "| " + " | ".join(str(x).replace("|", "/").replace("\n", " ") for x in xs) + " |"

    return "\n".join([fmtrow(labels), fmtrow(["---"] * len(labels)), *[fmtrow(r) for r in rows]])


def publish(plan, destination, extra_links=()):
    run = Run(plan)
    dst = Path(destination)
    dst.mkdir(parents=True, exist_ok=True)

    def link(path, name):
        return f"[{name}]({os.path.relpath(path, dst)})"

    title = f"{run.c['profile'].replace('_', ' ')} · pipeline seeds {', '.join(map(str, run.c['seeds']))}"
    intro = (
        f"{title}. The episode split is fixed across fitted components. A command spans 0.1 s. "
        "The central teacher uses the deterministic residual state model, with the training-only joint support index. "
        "Candidate selection and physical evaluation use separate artifacts. All tables use development conditions."
        if not run.final
        else title
        + ". Frozen final conditions. Per-seed differences preserve shared evaluation initializations."
    )
    wm = ["# World models and corrective labels", intro]
    policy = ["# Policy comparison", intro]
    wm.append(
        "## What the measurements cover\n\nEpisode counts refer to original physical trajectories. Forecast means weight source episodes equally. The fixed physical audit cohorts use generated baseline-reviser chunks. Optimizer gain is the decrease in normalized squared terminal-history plus follow-through discrepancy, excluding the edit penalty. Positive gain means closer physical rejoining. Each case starts from a fresh verified replay. Some branches end before the fixed horizon."
    )
    policy.append(
        "## Matched comparisons\n\nF generates from Gaussian noise. R starts from its editable generated cache. Both augmented policies use a single accepted training file and the same sampled synthetic IDs. All four start their main training phase from one empty-cache warm start. DP uses the same causal pose/command history and future-action targets with a cosine diffusion schedule and deterministic DDIM sampler. M counts actual network evaluations. The prespecified primary contrast is R+C minus F+C at H=16, K=4, M=8."
    )
    wm_lines = []
    pol_lines = []
    links = []
    for task in run.c["tasks"]:
        for seed in run.c["seeds"]:
            tag = f"{task}/s{seed}/"
            if run.record(tag + "report")["status"] != "completed":
                continue
            get = lambda job, key: run.output(tag + job, key)
            gallery = get("report", "gallery")
            links.append((task, seed, gallery))
            d = read(get("report", "summary"))
            ds = Dataset.open(run.root, task, run.c.get("train_limit"))
            ip = get("audit", "cases")
            cases = [read_verified(ip, v) for v in read(ip)]
            eligible = [c for c in cases if c["status"] == "completed"]
            lm = d["labels"]
            cfg = run.c["condition"]
            ev = read(get("evaluate", "rollouts"))
            units = (
                "native Push-T coordinates and degrees"
                if task == "pusht"
                else "metres and metres per second"
            )
            wm += [
                "## " + task + f" · seed {seed}",
                f"{d['split']['train']} train, {d['split']['validation']} validation, {d['split']['test']} test episodes. "
                f"{sum(len(ds.episode(i).obs) - 1 for i in ds.split['train']):,} measured training transitions. "
                f"Dataset SHA-256 `{ds.dataset_hash}`. "
                + link(run.root / "splits" / (task + ".json"), "Episode IDs")
                + " · "
                + link(gallery, "Indexed gallery"),
            ]
            names = (
                ["position", "block_position", "angle_degrees"]
                if task == "pusht"
                else ["position", "velocity"]
            )
            wm += [
                "### Recorded forecasts",
                f"Ten-command endpoint errors, in {units}. P90 is the window-level 90th percentile for position. The gallery gives every native horizon and phase, worst cases and denominators.",
                mdtable(
                    ["predictor", *names, "P90 position", "episodes", "windows"],
                    [
                        [
                            k,
                            *[fmt(v["10"][m]["episode_mean"]) for m in names],
                            fmt(v["10"]["position"]["case_p90"]),
                            v["10"]["position"]["episodes"],
                            v["10"]["position"]["cases"],
                        ]
                        for k, v in d["models"].items()
                    ],
                ),
            ]
            if task != "pusht":
                lin = read(get("recorded-reference", "scores"))["linear"]
                wm.append(
                    "Train-only linear reference design and conditioning. `"
                    + str(lin.get("fit_report") or lin["linear_fit"])
                    + "`."
                )
            wm += [
                "### Perturbations, frozen proposals and optimized commands",
                "Each cell reports the median over cases with a measured ten-command endpoint. The k-nearest distance is the median case maximum along the actual reached trajectory and also includes cases truncated by termination. Fixed and smooth perturbations share directions and durations.",
                mdtable(
                    ["commands", "measured / selected", *names, "actual kNN", "predicted kNN"],
                    [
                        [
                            k,
                            f"{v['full_endpoints']}/{v['cases']}",
                            *[fmt(v["median_endpoint_error"][m]) for m in names],
                            fmt(v["median_max_actual_kNN"]),
                            fmt(v["median_max_pred_kNN"]),
                        ]
                        for k, v in d["local"].items()
                    ],
                ),
            ]
            wm += [
                "### Production coverage and verified physical changes",
                f"{lm['count']}/{lm['attempts']} training candidates passed, from {lm['accepted_episodes']}/{lm['attempt_episodes']} attempted source episodes. "
                f"Accepted phases {lm['accepted_phases']}. Overlapping rejection counts {lm['overlapping_rejections']}. "
                + link(
                    get("labels", "labels"),
                    "Thresholds, sequential funnel and signed-margin record pointers",
                )
                + ".",
                mdtable(
                    [
                        "decision",
                        "attempted",
                        "comparable",
                        "physically improved",
                        "median predicted ΔG",
                        "median measured ΔG",
                    ],
                    [
                        [
                            label,
                            *[
                                fmt(d[label + "_audit"][key])
                                for key in [
                                    "attempts",
                                    "comparable",
                                    "improved",
                                    "median_pred",
                                    "median_actual",
                                ]
                            ],
                        ]
                        for label in ["accepted", "rejected"]
                    ],
                ),
                "Gallery selection uses a seeded random case, median and largest measured improvements, largest predicted optimism, and the first rejection. "
                + " · ".join(
                    link(ip.parent / (case + ".json"), f"{choice} ({case})")
                    for choice, case in d["selection"].items()
                )
                + ".",
            ]
            if task != "pusht":
                gains = [
                    c["branches"]["unchanged"]["metrics"]["G"]
                    - c["branches"]["exact"]["metrics"]["G"]
                    for c in eligible
                    if c["branches"]["unchanged"]["metrics"] and c["branches"]["exact"]["metrics"]
                ]
                wm.append(
                    f"The exact-equation reference improved {sum(x > 0 for x in gains)}/{len(gains)} comparable physical branches under the same action/edit bounds. Median exact ΔG was {fmt(np.median(gains)) if gains else '—'}. Its commands were evaluation-only."
                )
            a = d["accepted_audit"]
            r = d["rejected_audit"]
            wm_lines.append(
                [
                    task,
                    seed,
                    f"{lm['count']}/{lm['attempts']}",
                    f"{a['improved']}/{a['comparable']}",
                    f"{r['improved']}/{r['comparable']}",
                ]
            )
            policy += [
                "## " + task + f" · seed {seed}",
                link(gallery, "Rollout and student imitation gallery")
                + " · "
                + link(
                    get("evaluate", "rollouts"),
                    "Per-rollout scores, exposures and trajectory index",
                ),
            ]
            header = [
                "method",
                "M",
                "pulse",
                "success / N",
                "exposed",
                "success after full pulse",
                "median ms",
                "terminal overlap" if task == "pusht" else "rollouts switching side",
            ]

            def row(v):
                return [
                    v["method"],
                    v["M"],
                    v["pulse"],
                    f"{v['successes']}/{v['n']}" if v["n"] else v["reason"],
                    fmt(v["exposed"]),
                    fmt(v["pulse_end_successes"]),
                    fmt(v["median_ms"]),
                    fmt(v["mean_terminal_overlap"] if task == "pusht" else v["routes_switched"]),
                ]

            policy.append(mdtable(header, [row(v) for v in d["policy"]]))
            policy.append(
                "The disturbance begins on the command after the first eligible contact onset (Push-T), or entry past x = −0.55 m (toy). It lasts four commands. Exposed failures and timeouts remain in the denominator. Each rollout record includes the remaining time budget, actual clipped pulse, recovery status and latency excluding rendering. M values differing from the training M are inference-only conditions."
            )
            budgets = []
            for m in ("F", "R", "F+C", "R+C", "DP"):
                stage = run.record(tag + m)
                if stage["status"] != "completed":
                    budgets.append([m, stage.get("reason"), *["—"] * 6])
                    continue
                train = read(get(m, "training"))
                budgets.append(
                    [
                        m,
                        train["inherited_targets"],
                        train["original_targets"],
                        train["synthetic_targets"],
                        train["unique_synthetic_examples_seen"],
                        train["unique_synthetic_episodes_seen"],
                        fmt(train["synthetic_targets"] / train["unique_synthetic_examples_seen"])
                        if train["unique_synthetic_examples_seen"]
                        else "—",
                        train["parameters"],
                    ]
                )
            policy.append(
                mdtable(
                    [
                        "method",
                        "warm targets",
                        "stage original",
                        "stage synthetic",
                        "distinct labels",
                        "source episodes",
                        "mean draws/label",
                        "parameters",
                    ],
                    budgets,
                )
            )
            from rechunk.policies.diagnostics import paired_contrasts

            paired = paired_contrasts(
                [r | dict(task=task, pipeline_seed=seed) for r in ev if r["status"] == "completed"]
            )
            cond = [
                r for r in paired["within_seed"] if r["M"] == cfg["M"] and r["disturbance"] == 0
            ]
            policy.append(
                mdtable(
                    [
                        "primary-budget nominal contrast",
                        "paired resets",
                        "Δ success",
                        "paired 95% percentile interval",
                    ],
                    [
                        [
                            r["contrast"],
                            r["shared_initializations"],
                            fmt(r["success_difference"]),
                            "—"
                            if r["paired_within_seed_percentile_95"] is None
                            else " to ".join(map(fmt, r["paired_within_seed_percentile_95"])),
                        ]
                        for r in cond
                    ],
                )
            )
            policy.append(
                "Intervals resample shared initialization IDs within the displayed pipeline seed. At low success rates a degenerate interval can reflect identical observed outcomes across these resets."
            )
            for v in d["policy"]:
                if v["M"] == cfg["M"] and v["pulse"] == 0:
                    pol_lines.append(
                        [
                            task,
                            seed,
                            v["method"],
                            f"{v['successes']}/{v['n']}" if v["n"] else v["reason"],
                        ]
                    )
            results = read(get("evaluate", "student-imitation"))["methods"]
            policy.append(
                mdtable(
                    [
                        "sampled student",
                        "predicted-history command RMSE",
                        "actual-history command RMSE",
                        "held-out cases",
                    ],
                    [
                        [
                            m,
                            fmt(
                                x["summary"]["predicted_history"][
                                    "episode_balanced_mean_command_rmse"
                                ]
                            ),
                            fmt(
                                x["summary"]["actual_history"]["episode_balanced_mean_command_rmse"]
                            ),
                            x["summary"]["predicted_history"]["examples"],
                        ]
                        for m, x in results.items()
                    ],
                )
            )
            cost = defaultdict(float)
            steps = 0
            counted = 0
            for jid, j in run.jobs.items():
                if jid.startswith(tag):
                    rec = run.record(jid)
                    cost[j["kind"]] += rec.get("wall_seconds", 0.0)
                    if "physical_native_steps" in rec:
                        counted += 1
                        steps += rec["physical_native_steps"]
            policy.append(
                "Offline and evaluation wall time, seconds per stage on this host. "
                + ", ".join(f"{k} {v:.2f}" for k, v in cost.items())
                + f". Instrumented physical commands including replay and probes: {steps} across {counted} stage records. "
                + link(run.plan_path.parent / "jobs" / task / f"s{seed}", "Stage records")
                + "."
            )
    wm.insert(
        2,
        mdtable(
            [
                "condition",
                "seed",
                "training labels passed",
                "accepted improved",
                "rejected improved",
            ],
            wm_lines,
        ),
    )
    policy.insert(
        2, mdtable(["condition", "seed", "policy", "nominal successes at training M"], pol_lines)
    )
    for doc in (wm, policy):
        doc.extend(
            [
                "## Reproduction and open work",
                link(run.plan_path, "Exact experiment DAG and caps")
                + " · "
                + link(
                    run.root / "reports/data-review/index.html", "Original data and replay videos"
                ),
            ]
        )
        if extra_links:
            doc.append(" · ".join(link(p, n) for n, p in extra_links))
    for name, doc in [
        ("WORLD_MODEL_AND_LABEL_REPORT.md", wm),
        ("POLICY_COMPARISON_REPORT.md", policy),
    ]:
        (dst / name).write_text("\n\n".join(doc) + "\n")
    index = run.root / "reports" / run.run_id / "index.html"
    heading = "Frozen confirmation experiments" if run.final else "Development experiments"
    section = (
        f"<h1>{heading}</h1><p>Select a task and pipeline seed to inspect forecasts, "
        "the complete case index, optimizer traces, movie previews and policy rollouts.</p>"
    )
    section += (
        "<ul>"
        + "".join(
            f'<li><a href="{os.path.relpath(p, index.parent)}">{html.escape(t)} · seed {s}</a></li>'
            for t, s, p in links
        )
        + "</ul>"
    )
    section += '<p><a href="../data-review/index.html">Original data and replay checks</a></p>'
    for label, p in extra_links:
        section += f'<p><a href="{os.path.relpath(p, index.parent)}">{html.escape(label)}</a></p>'
    index.write_text(
        '<!doctype html><html lang="en"><meta charset="utf-8"><title>ReCHUNK results</title><style>body{max-width:65rem;margin:3rem auto;padding:0 1rem;font:18px/1.65 system-ui;color:#172e3f}h1{font-family:Georgia,serif}a{color:#165c87}</style>'
        + section
        + "</html>"
    )
    return index


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--plan", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    print(publish(a.plan, a.out))
