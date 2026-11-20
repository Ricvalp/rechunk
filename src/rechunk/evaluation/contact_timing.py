"""Validation-only audit of the original recorded contact-count field against replay."""

import argparse
from pathlib import Path

import numpy as np

from rechunk.accounting import physical_budget
from rechunk.artifacts import digest, file_hash, read, write_json
from rechunk.data import Dataset
from rechunk.environments import make_env

from .common import phase, wrapped


def make_plan(ds):
    ids = ds.split["validation"]
    count = sum(len(ds.episode(i).obs) - 1 for i in ids)
    return {
        "version": 1,
        "source_kind": "simulator_evaluation",
        "task": "pusht",
        "split": "validation",
        "dataset_hash": ds.dataset_hash,
        "split_hash": ds.split_hash,
        "episode_ids": ids,
        "native_commands": count,
        "caps": {
            "native_commands": 1140,
            "gpu_hours": 0,
            "training_runs": 0,
            "concurrent_jobs": 1,
        },
        "setup": "one seeded full recorded-command replay per validation episode, no probes",
        "offsets": [-1, 0, 1, 2],
        "primary_offset": 1,
        "metrics": [
            "measured vs recorded count",
            "binary contact",
            "binary onset",
            "block pose replay",
        ],
        "status": "planned",
    }


def run_replay(ds, out, plan):
    if plan["native_commands"] > plan["caps"]["native_commands"]:
        raise ValueError("contact timing audit exceeds cap")
    rows = []
    with physical_budget(plan["native_commands"]) as counter:
        for i in plan["episode_ids"]:
            ep = ds.episode(i)
            env = make_env("pusht", i)
            states = [env.state.copy()]
            measured = []
            try:
                for a in ep.actions[:-1]:
                    x, _, done, info = env.step(a)
                    measured.append(int(info["n_contacts"]))
                    states.append(x)
                    if done:
                        break
            finally:
                env.close()
            n = len(states)
            delta = np.asarray(states) - ep.obs[:n]
            pos = float(np.abs(delta[:, :4]).max())
            ang = float(np.abs(wrapped(delta[:, 4])).max())
            if n != len(ep.obs) or pos > 1e-4 or ang > 2e-6:
                raise ValueError("failed seeded release replay; cannot compare contact clocks")
            rows.append(
                {
                    "episode_id": i,
                    "seed": i,
                    "pose_max_abs": pos,
                    "angle_max_abs_wrapped": ang,
                    "simulated_under_command": measured,
                    "original_at_row": ep.contacts[:, 0].astype(int),
                    "source": "A",
                }
            )
    if counter["steps"] != plan["native_commands"]:
        raise ValueError("native commands not accounted")
    return write_json(
        out / "traces.json",
        {
            "source_kind": "simulator_evaluation",
            "plan_hash": digest(plan),
            "physical_native_steps": counter["steps"],
            "episodes": rows,
        },
    )


def agreement(traces, offset):
    case_metrics = []
    for row in traces["episodes"]:
        raw = np.array(row["original_at_row"])
        sim = np.array(row["simulated_under_command"])
        # Common t population for offsets -1..2, leaving previous t-1 for onset.
        ticks = np.arange(2, len(sim) - 1)
        i = ticks + offset
        a, b = raw[i], sim[ticks]
        recorded = a > 0
        actual = b > 0
        onset_a = recorded & (raw[i - 1] == 0)
        onset_b = actual & (sim[ticks - 1] == 0)
        case_metrics.append(
            {
                "episode_id": row["episode_id"],
                "ticks": len(ticks),
                "exact_count": int((a == b).sum()),
                "binary_agree": int((recorded == actual).sum()),
                "onset_true_positive": int((onset_a & onset_b).sum()),
                "onset_false_positive": int((onset_a & ~onset_b).sum()),
                "onset_false_negative": int((~onset_a & onset_b).sum()),
            }
        )
    totals = {k: sum(int(r[k]) for r in case_metrics) for k in case_metrics[0] if k != "episode_id"}
    return {"offset": offset, **totals, "episodes": case_metrics}


def classify(before, after, prev_contact, now_contact):
    if abs(float(wrapped(after[4] - before[4]))) > np.deg2rad(3):
        return "rotation"
    if now_contact > 0:
        return "sustained_contact" if prev_contact > 0 else "contact_onset"
    return "stationary" if np.linalg.norm(after[:4] - before[:4]) < 0.5 else "free_motion"


def link_cohort(ds, traces, out, planpath, *, final_plan=None):
    from rechunk.runner import Run

    exp = Run(planpath)
    if exp.final:
        expected_out = exp.root / "final_prediction_tests" / exp.run_id / "contact_timing"
        if (
            final_plan is None
            or out.resolve() != expected_out.resolve()
            or final_plan["confirmation_plan_sha256"] != file_hash(exp.plan_path)
            or final_plan["freeze_receipt_sha256"]
            != file_hash(exp.plan_path.parent / "frozen.json")
            or final_plan["split"] != "test"
            or digest(final_plan) != traces["plan_hash"]
        ):
            raise ValueError(
                "final contact strata require the frozen confirmation and its dedicated final traces"
            )
    elif final_plan is not None:
        raise ValueError("final traces cannot be joined to a development cohort")
    trace_map = {r["episode_id"]: r for r in traces["episodes"]}
    outputs = {}
    for seed in exp.c["seeds"]:
        job = f"pusht/s{seed}/audit"
        if exp.final and exp.record(job)["status"] != "completed":
            continue
        ip = exp.output(f"pusht/s{seed}/audit", "cases")
        changes = []
        paired = {}
        for entry in read(ip):
            path = ip.parent / entry["file"]
            if file_hash(path) != entry["sha256"]:
                raise ValueError("cohort payload changed")
            c = read(path)
            if c.get("source") != "A" or c["status"] != "completed":
                changes.append(
                    {
                        "id": c["id"],
                        "status": "unavailable",
                        "reason": "no verified recorded source A",
                    }
                )
                continue
            i, t = c["episode_id"], c["reference_time"]
            if i not in trace_map or (exp.final and i not in ds.split["test"]):
                raise ValueError("anchor belongs to another contact cohort")
            ep = ds.episode(i)
            sig = np.array(trace_map[i]["simulated_under_command"])
            previous = int(sig[t - 1] if t else 0)
            measured = classify(ep.obs[t], ep.obs[t + 1], previous, sig[t])
            observed = phase("pusht", ep, t)
            if observed != c["phase"]:
                raise ValueError("parent cohort phase no longer matches the archived rule")
            intervention = c["branches"]["unchanged"]
            intervention_phase = (
                classify(
                    c["initial"],
                    np.array(intervention["native"][0]),
                    previous,
                    intervention["infos"][0]["n_contacts"],
                )
                if intervention["native"]
                else None
            )
            changes.append(
                {
                    "id": c["id"],
                    "status": "measured",
                    "episode_id": i,
                    "t": t,
                    "frozen_phase": observed,
                    "real_recorded_command_phase": measured,
                    "real_generated_prefix_first_phase": intervention_phase,
                    "original_counts_t_and_next": ep.contacts[t : t + 2, 0].tolist(),
                    "real_before_and_after_recorded_command": [previous, int(sig[t])],
                    "delta_pred": c["delta_pred"],
                    "delta_actual": c["delta_actual"],
                    "accepted": c["candidate"]["accepted"],
                    "parent_sha256": entry["sha256"],
                }
            )
            paired.setdefault(measured, []).append(changes[-1])
        summaries = {}
        for key, group in paired.items():
            valid = [r for r in group if r["delta_actual"] is not None]
            summaries[key] = {
                "cases": len(group),
                "episodes": len({r["episode_id"] for r in group}),
                "accepted": sum(r["accepted"] for r in group),
                "comparable": len(valid),
                "actually_improved": sum(r["delta_actual"] > 0 for r in valid),
                "median_delta_actual": np.median([r["delta_actual"] for r in valid])
                if valid
                else None,
            }
        outputs[seed] = write_json(
            out / (exp.run_id + f"-s{seed}.json"),
            {
                "source_kind": "simulator_evaluation",
                "dataset_hash": ds.dataset_hash,
                "parent_audit_index_sha256": file_hash(ip),
                **(
                    {
                        "split": "test",
                        "confirmed_plan_sha256": final_plan["confirmation_plan_sha256"],
                        "contact_plan_hash": digest(final_plan),
                        "fixed_parent_index": str(ip.relative_to(exp.root)),
                    }
                    if final_plan
                    else {}
                ),
                "unchanged_frozen_cases": len(changes),
                "cohort": changes,
                "phase_changes": sum(
                    r.get("frozen_phase") != r.get("real_recorded_command_phase")
                    for r in changes
                    if r["status"] == "measured"
                ),
                "by_actual_predeclared_reference_transition_phase": summaries,
            },
        )
    return outputs


def main():
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=("plan", "run", "link"))
    p.add_argument("--root", type=Path, default=Path("artifacts"))
    p.add_argument("--cohort", action="append", type=Path, default=[])
    args = p.parse_args()
    ds = Dataset.open(args.root, "pusht")
    plan = make_plan(ds)
    out = args.root / "development_diagnostics" / "contact_timing"
    path = out / "plan.json"
    if args.stage == "plan":
        print(write_json(path, plan))
        return
    if not path.exists() or read(path) != plan:
        raise ValueError("persist the bounded plan first")
    tracepath = out / "traces.json"
    if args.stage == "run" and not tracepath.exists():
        run_replay(ds, out, plan)
    traces = read(tracepath)
    if traces["plan_hash"] != digest(plan):
        raise ValueError("trace provenance mismatch")
    metrics = [agreement(traces, k) for k in plan["offsets"]]
    write_json(
        out / "agreement.json",
        {
            "plan_hash": digest(plan),
            "traces_sha256": file_hash(tracepath),
            "offsets": metrics,
        },
    )
    for parent in args.cohort:
        link_cohort(ds, traces, out, parent)
    for r in metrics:
        print(
            r["offset"],
            r["ticks"],
            r["exact_count"],
            r["binary_agree"],
            r["onset_true_positive"],
            r["onset_false_positive"],
            r["onset_false_negative"],
        )


if __name__ == "__main__":
    main()
