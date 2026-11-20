"""Frozen held-out Push-T contact strata. Each original episode is replayed once."""

import argparse
import fcntl
import time
from collections import Counter
from hashlib import sha256
from pathlib import Path

from rechunk.artifacts import digest, file_hash, read, write_json
from rechunk.data import Dataset
from rechunk.evaluation.contact_timing import agreement, link_cohort, run_replay
from rechunk.runner import Run


def prepare(exp):
    freeze_path = exp.plan_path.parent / "frozen.json"
    freeze = read(freeze_path)
    if (
        not exp.final
        or "pusht" not in exp.c["tasks"]
        or freeze["config_hash"] != exp.plan["config_hash"]
        or not freeze["rationale"].strip()
        or sha256(freeze["rationale"].encode()).hexdigest() != freeze["selection_sha256"]
    ):
        raise ValueError("invalid frozen final confirmation")
    ds = Dataset.open(exp.root, "pusht", exp.c.get("train_limit"))
    ids = ds.split["test"]
    lengths = ds.meta["lengths"]
    nc = sum(lengths[i] - 1 for i in ids)
    plan = {
        "version": 1,
        "task": "pusht",
        "source_kind": "simulator_evaluation",
        "split": "test",
        "confirmation_plan_sha256": file_hash(exp.plan_path),
        "freeze_receipt_sha256": file_hash(freeze_path),
        "dataset_hash": ds.dataset_hash,
        "split_hash": ds.split_hash,
        "episode_ids": ids,
        "seeds": exp.c["seeds"],
        "native_commands": nc,
        "caps": {
            "native_commands": nc,
            "gpu_hours": 0,
            "training_runs": 0,
            "concurrent_jobs": 1,
        },
        "setup": "Exactly one replay with legacy seed equal to the episode ID, using each recorded command with a measured successor in stored order.",
        "phase": "Frozen development rule: rotation >3 deg first. Otherwise measured zero to positive contact gives onset, positive to positive gives sustained, zero gives stationary below 0.5 px displacement norm or free motion.",
        "pairing": "All fixed completed source-A audit cases joined by episode_id and reference_time; list unavailable cases. Preserve original proxy sampling and all candidate/branch outcomes.",
        "primary_offset": 1,
        "offsets": [-1, 0, 1, 2],
        "status": "planned",
    }
    out = exp.root / "final_prediction_tests" / exp.run_id / "contact_timing"
    return ds, plan, out


def summarize(ds, exp, plan, out, traces):
    products = link_cohort(
        ds,
        traces,
        out,
        exp.plan_path,
        final_plan=plan,
    )
    groups = []
    anchors = set()
    onsets = set()
    for seed in exp.c["seeds"]:
        if seed not in products:
            groups.append({"seed": seed, "status": exp.record(f"pusht/s{seed}/audit")["status"]})
            continue
        rec = read(products[seed])
        rows = [r for r in rec["cohort"] if r["status"] == "measured"]
        anchors.update((r["episode_id"], r["t"]) for r in rows)
        onsets.update(
            (r["episode_id"], r["t"])
            for r in rows
            if r["real_recorded_command_phase"] == "contact_onset"
        )
        phases = {
            k: dict(Counter(r[k] for r in rows))
            for k in (
                "frozen_phase",
                "real_recorded_command_phase",
                "real_generated_prefix_first_phase",
            )
        }
        transitions = Counter((r["frozen_phase"], r["real_recorded_command_phase"]) for r in rows)
        groups.append(
            {
                "seed": seed,
                "status": "completed",
                "paired_cases": products[seed].name,
                "parent_index": rec["fixed_parent_index"],
                "fixed_cases": rec["unchanged_frozen_cases"],
                "source_A": len(rows),
                "unavailable": rec["unchanged_frozen_cases"] - len(rows),
                "source_episodes": len({r["episode_id"] for r in rows}),
                "changed": rec["phase_changes"],
                "counts": phases,
                "paired_counts": [
                    {"proxy": a, "measured": b, "cases": v}
                    for (a, b), v in sorted(transitions.items())
                ],
                "physical_gain_by_measured_phase": rec[
                    "by_actual_predeclared_reference_transition_phase"
                ],
            }
        )
    ticks = [agreement(traces, k) for k in plan["offsets"]]
    write_json(
        out / "agreement.json",
        {
            "contact_plan_hash": digest(plan),
            "trace_sha256": file_hash(out / "traces.json"),
            "offsets": ticks,
        },
    )
    return write_json(
        out / "summary.json",
        {
            "scope": "frozen_final_prediction_evaluation",
            "confirmation_plan_sha256": plan["confirmation_plan_sha256"],
            "plan_sha256": file_hash(out / "plan.json"),
            "traces_sha256": file_hash(out / "traces.json"),
            "physical_native_steps": traces["physical_native_steps"],
            "trace_episodes": len(traces["episodes"]),
            "max_coordinate_error": max(r["pose_max_abs"] for r in traces["episodes"]),
            "max_wrapped_angle_error": max(r["angle_max_abs_wrapped"] for r in traces["episodes"]),
            "trace_cpu_stage_seconds": read(out / "replay_time.json")["wall_seconds"]
            if (out / "replay_time.json").exists()
            else None,
            "seeds": groups,
            "distinct_measured_anchors": len(anchors),
            "distinct_measured_onset_anchors": len(onsets),
        },
    )


def write_doc(root, out, dest, summary):
    import os

    def link(path, name):
        return f"[{name}]({os.path.relpath(path, dest.parent)})"

    primary = next(x for x in read(out / "agreement.json")["offsets"] if x["offset"] == 1)
    onset_total = primary["onset_true_positive"] + primary["onset_false_negative"]
    lines = [
        "# Contact phases on frozen Push-T test anchors",
        f"The frozen confirmation reserves {summary['trace_episodes']} original Push-T test episodes. Each received one independent seeded replay over its measured-successor commands, for **{summary['physical_native_steps']:,} evaluation-only physical commands**. Source-A pose checks use the same 0.0001 px coordinate and 0.000002 rad wrapped-angle limits as the validation audit. The largest observed coordinate and wrapped-angle differences were {summary['max_coordinate_error']:.3g} px and {summary['max_wrapped_angle_error']:.3g} rad. The production labels and original proposal sampling use the archived proxy. "
        + link(out / "plan.json", "Predeclared replay and join")
        + " · "
        + link(out / "traces.json", "Per-command contacts and pose checks"),
        "A phase uses the next recorded command at the reference anchor t. Rotation exceeding three degrees takes precedence. Otherwise, a zero-to-positive counter identifies onset, and consecutive positive counters identify sustained contact. The pinned simulator counter can include contacts with a wall. The sidecar separately classifies the first generated command under the intervention.",
        "| Pipeline seed | Fixed cases | Measured | Source episodes | Changed phase | Paired records |\n|---|---:|---:|---:|---:|---|",
    ]
    phases = (
        "free_motion",
        "stationary",
        "contact_onset",
        "sustained_contact",
        "rotation",
    )
    ptab = [
        "| Seed | Phase | Archived proxy | Measured under recorded command | Measured under generated first command |",
        "|---|---|---:|---:|---:|",
    ]
    for row in summary["seeds"]:
        if row["status"] != "completed":
            lines[-1] += f"\n| {row['seed']} | — | — | — | — | {row['status']} |"
            continue
        lines[-1] += (
            f"\n| {row['seed']} | {row['fixed_cases']} | {row['source_A']} | {row['source_episodes']} | {row['changed']} | "
            + link(out / row["paired_cases"], "Paired cases")
            + " · "
            + link(root / row["parent_index"], "Frozen audit")
            + " |"
        )
        for phase in phases:
            c = row["counts"]
            ptab.append(
                f"| {row['seed']} | {phase.replace('_', ' ')} | {c['frozen_phase'].get(phase, 0)} | {c['real_recorded_command_phase'].get(phase, 0)} | {c['real_generated_prefix_first_phase'].get(phase, 0)} |"
            )
    lines.extend(
        [
            "\n".join(ptab),
            f"Across the completed seed cohorts there are {summary['distinct_measured_anchors']} distinct episode/time anchors. The number of distinct anchors with measured onset is {summary['distinct_measured_onset_anchors']}. The same test episode may support multiple seeds or anchors. Counts describe each fixed cohort. Cross-seed sums repeat physical source episodes. Gain strata and the full proxy-to-measured transition counts are available per seed. "
            + link(out / "summary.json", "All counts and current stage status"),
            f"The archive convention pairs row t+1 with command t. Across {primary['ticks']:,} common interior ticks this matches {primary['onset_true_positive']} of {onset_total} measured onsets, with {primary['onset_false_positive']} additional proxy onsets. The other predeclared offsets use the same interior clocks. "
            + link(out / "agreement.json", "Offset-by-episode agreement"),
            "From the repository root, persist the bounded plan and then run its replay. The join command refreshes the report from saved traces as further frozen audit receipts close.",
            "```bash\n"
            + "\n".join(
                f"uv run python -m rechunk.evaluation.final_contact {stage} --plan {os.path.relpath(root / 'manifests' / out.parent.name / 'plan.json')}"
                for stage in ("plan", "run", "join")
            )
            + "\n```",
        ]
    )
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text("\n\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["plan", "run", "join"])
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--document", type=Path, default=Path("docs/FINAL_CONTACT.md"))
    args = parser.parse_args()
    exp = Run(args.plan)
    ds, plan, out = prepare(exp)
    path = out / "plan.json"
    if path.exists() and read(path) != plan:
        raise ValueError("frozen contact plan or its parents changed")
    if args.stage == "plan":
        if not path.exists():
            write_json(path, plan)
        print(path, plan["native_commands"], "native commands")
        return
    if not path.exists():
        raise ValueError("save the bounded plan before any replay")
    with (out / "writer.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        tp = out / "traces.json"
        if args.stage == "run" and not tp.exists():
            start = time.perf_counter()
            run_replay(ds, out, plan)
            write_json(
                out / "replay_time.json",
                {
                    "plan_hash": digest(plan),
                    "traces_sha256": file_hash(tp),
                    "wall_seconds": time.perf_counter() - start,
                },
            )
        traces = read(tp)
        if (
            traces["plan_hash"] != digest(plan)
            or traces["physical_native_steps"] != plan["native_commands"]
            or [r["episode_id"] for r in traces["episodes"]] != plan["episode_ids"]
        ):
            raise ValueError("trace snapshot differs from predeclared final replay")
        timing_path = out / "replay_time.json"
        if timing_path.exists():
            timing = read(timing_path)
            if timing["traces_sha256"] != file_hash(tp) or timing["plan_hash"] != digest(plan):
                raise ValueError("contact traces differ from their completed replay receipt")
        result = summarize(ds, exp, plan, out, traces)
        write_doc(exp.root, out, args.document, read(result))
        print(result)


if __name__ == "__main__":
    main()
