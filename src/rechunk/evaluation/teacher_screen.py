"""Paired development teacher screen on previously frozen validation proposals."""

import argparse
from collections import Counter
from contextlib import contextmanager
import fcntl
from pathlib import Path
import time

import numpy as np
import torch
import yaml

from rechunk.artifacts import digest, file_hash, read, runtime, write_json
from rechunk.data import Dataset, history
from rechunk.environments import verified_demo_env
from rechunk.models import load_predictor
from rechunk.runner import Run
from rechunk.teachers import calibrate, teacher_config
from .audit import Branch, audit_case
from .reachability import min_rejoining_cost


def build_plan(exp, cfg):
    if exp.final or cfg["scope"] != "validation_only":
        raise ValueError("teacher screening requires a development manifest")
    caps = cfg["caps"]
    jobs = []
    names = [v["name"] for v in cfg["methods"]]
    earlier = cfg.get("earlier_screen")
    prior_count = 0
    if earlier:
        previous_path = exp.root / "development_diagnostics" / exp.run_id / earlier / "plan.json"
        previous = read(previous_path)
        if previous["parent"] != exp.run_id:
            raise ValueError("previous screen has different pilot parents")
        prior_names = [s["name"] for s in previous["config"]["methods"]]
        if set(names) & set(prior_names):
            raise ValueError("incremental screen must preserve earlier named settings")
        prior_count = len(prior_names)
    if len(names) != len(set(names)) or len(names) + prior_count > min(
        8, caps["teacher_configurations_per_task"]
    ):
        raise ValueError("repeated methods or too many configurations")
    n = exp.c["audit_cases"]
    if n > caps["max_cases_per_task"] or cfg["seed"] not in exp.c["seeds"]:
        raise ValueError("case or seed cap exceeded")
    for task in cfg["tasks"]:
        if task not in exp.c["tasks"]:
            raise ValueError("task outside requested parent")
        prefix = f"{task}/s{cfg['seed']}/"
        for spec in cfg["methods"]:
            override = {
                k: (v[task] if isinstance(v, dict) else v) for k, v in spec.items() if k != "name"
            }
            ds = Dataset.open(exp.root, task, exp.c.get("train_limit"))
            policy = teacher_config(
                ds,
                {
                    **exp.c["condition"],
                    **exp.c["teacher"],
                    "seed": cfg["seed"],
                    "device": "cpu",
                    **override,
                },
            )
            worst = max(ds.meta["lengths"]) + policy["K"] + policy["B"] + policy["L_f"]
            branch_count = 2 if task == "pusht" else 3
            jobs.append(
                {
                    "task": task,
                    "name": spec["name"],
                    "teacher": policy,
                    "status": "planned",
                    "native_steps_upper": 0
                    if spec["name"] == "baseline"
                    else n * branch_count * worst,
                    "cases": n,
                    "dependencies": [
                        prefix + "audit",
                        prefix + "proposals",
                        prefix + "wm-state",
                        prefix + "wm-ensemble",
                    ],
                    "metrics": [
                        "delta_pred",
                        "delta_actual",
                        "overlapping_rejections",
                        "solver_work",
                        "minimum_G_toy",
                    ],
                }
            )
    projected = {
        "training_runs": 0,
        "max_concurrent_jobs": 1,
        "estimated_gpu_hours": 0,
        "estimated_cpu_hours": 1,
        "simulator_native_steps": sum(j["native_steps_upper"] for j in jobs),
    }
    excess = {k: v for k, v in projected.items() if v > caps[k]}
    if excess:
        raise ValueError(f"screen exceeds configured caps: {excess}")
    return {
        "profile": cfg["profile"],
        "parent": exp.run_id,
        "parent_config_hash": exp.plan["config_hash"],
        "config": cfg,
        "estimated": projected,
        "jobs": jobs,
        "planned_comparisons": len(jobs),
        "selection": "retain original baseline for policy comparison; treat alternatives as exploratory",
        "caps": caps,
        "seed": cfg["seed"],
    }


def get_parents(exp, ds, task, seed):
    pre = f"{task}/s{seed}/"
    model_path = exp.output(pre + "wm-state", "model")
    ensemble_path = exp.output(pre + "wm-ensemble", "model")
    audit = exp.output(pre + "audit", "cases")
    proposal_path = exp.output(pre + "proposals", "validation")
    cases = []
    for entry in read(audit):
        p = audit.parent / entry["file"]
        if file_hash(p) != entry["sha256"]:
            raise ValueError("changed parent audit")
        cases.append(read(p))
    proposals = read(proposal_path)
    if len(cases) != len(proposals):
        raise ValueError("paired cohort count mismatch")
    for row, p in zip(cases, proposals):
        if (
            row["proposal"] != p
            or p["source_split"] != "validation"
            or p["episode_id"] not in ds.split["validation"]
        ):
            raise ValueError("case list diverges from frozen proposal")
    hashes = {
        "model": file_hash(model_path),
        "ensemble": file_hash(ensemble_path),
        "cohort": file_hash(audit),
        "proposals": file_hash(proposal_path),
        "dataset": ds.dataset_hash,
        "split": ds.split_hash,
        "normalizer": ds.norm_hash,
    }
    return (
        load_predictor(model_path, device="cpu"),
        load_predictor(ensemble_path, device="cpu").ensemble_members,
        cases,
        hashes,
    )


def resolve_start(ds, row, cfg):
    if row.get("source") != "A" or not row["verification"].get("source_a_verified"):
        return None
    p = row["proposal"]
    eid, t = p["episode_id"], p["t"]
    ep = ds.episode(eid)

    def restore():
        return verified_demo_env(ds, eid, t, row["verification"])

    return Branch(
        restore,
        ep.obs[: t + 1],
        ep.actions[:t],
        history(ep, t, cfg["L"], ds.norm)[0],
        np.array(p["chunk"]),
        p["source_cache"],
        eid,
        t,
        t,
        "A",
        row["verification"],
    )


def run_job(ds, job, parents, calibration, folder):
    model, ensemble, cohort, hashes = parents
    cfg = calibration.record["config"]
    start = time.perf_counter()
    index = []
    for i, parent in enumerate(cohort):
        case_id = f"{ds.task}-{job['name']}-v{i:02d}"
        branch = resolve_start(ds, parent, cfg)
        if branch is None:
            row = {
                "id": case_id,
                "status": "not-run",
                "reason": "outside verified source A cohort",
                "proposal": parent["proposal"],
                "native_steps": 0,
            }
        else:
            if job["name"] == "baseline":
                if parent["candidate"]["calibration_hash"] != calibration.record["signature"]:
                    raise ValueError("baseline calibration mismatch")
                row = {k: v for k, v in parent.items() if k != "local"}
            else:
                row = audit_case(
                    ds,
                    branch,
                    model,
                    calibration,
                    cfg,
                    parent["case_seed"],
                    ensemble,
                    legacy_cem=job["name"] == "cem",
                )
            row.update(
                id=case_id,
                proposal=parent["proposal"],
                case_seed=parent["case_seed"],
                calibration_hash=calibration.record["signature"],
            )
            row["native_steps"] = (
                0
                if job["name"] == "baseline"
                else sum(branch.clock + b["executed_steps"] for b in row["branches"].values())
            )
            if ds.task != "pusht":
                row["minimum_G"] = min_rejoining_cost(ds, row, cfg)
        p = write_json(folder / (case_id + ".json"), row)
        index.append({"file": p.name, "sha256": file_hash(p), "id": case_id})
    n = sum(read(folder / e["file"])["native_steps"] for e in index)
    if n > job["native_steps_upper"]:
        raise ValueError("simulator interactions exceed declared job cap")
    return write_json(
        folder / "complete.json",
        {
            "status": "completed",
            "source_kind": "simulator_evaluation",
            "task": ds.task,
            "method": job["name"],
            "cohort": index,
            "parents": hashes,
            "teacher": cfg,
            "calibration": calibration.record["signature"],
            "job_wall_seconds": time.perf_counter() - start,
            "native_steps": n,
        },
    )


def run_task(exp, plan, out, task):
    ds = Dataset.open(exp.root, task, exp.c.get("train_limit"))
    jobs = [j for j in plan["jobs"] if j["task"] == task]
    parents = get_parents(exp, ds, task, plan["seed"])
    model, ensemble, cohort, hashes = parents
    if any(j["cases"] != len(cohort) for j in jobs):
        raise ValueError("unexpected cohort size")
    calibrations = {}
    # Freeze EVERY candidate rule for this task before physical execution. Each
    # threshold uses only recorded validation forecasts and original training support.
    for j in jobs:
        cfg = {**j["teacher"], "world_model_checkpoint_hash": hashes["model"]}
        d = out / task / j["name"]
        cal = calibrate(ds, cfg, d, predictor=model, ensemble=ensemble)
        calibrations[j["name"]] = cal
    for j in jobs:
        folder = out / task / j["name"]
        receipt = folder / "complete.json"
        if receipt.exists():
            old = read(receipt)
            if old["parents"] != hashes or any(
                file_hash(folder / e["file"]) != e["sha256"] for e in old["cohort"]
            ):
                raise ValueError("modified completed screen shard")
            continue
        print(task, j["name"], flush=True)
        run_job(ds, j, parents, calibrations[j["name"]], folder)


def aggregate(plan, out):
    rows = []
    for job in plan["jobs"]:
        folder = out / job["task"] / job["name"]
        p = folder / "complete.json"
        if not p.exists():
            rows.append(
                {
                    "task": job["task"],
                    "name": job["name"],
                    "status": "not-run",
                    "reason": "parent audit or job pending",
                }
            )
            continue
        receipt = read(p)
        cases = [read(folder / e["file"]) for e in receipt["cohort"]]
        good = [r for r in cases if r.get("status") == "completed"]
        paired = [r for r in good if r["delta_actual"] is not None]
        reach = [
            r["minimum_G"] for r in good if r.get("minimum_G", {}).get("status") == "evaluated"
        ]
        c = {
            "task": job["task"],
            "name": job["name"],
            "status": "completed",
            "cases": len(cases),
            "valid": len(good),
            "source_episodes": len({r["episode_id"] for r in good}),
            "accepted": sum(r["candidate"]["accepted"] for r in good),
            "comparable": len(paired),
            "physically_improved": sum(r["delta_actual"] > 0 for r in paired),
            "mean_predicted_gain": float(np.mean([r["delta_pred"] for r in good]))
            if good
            else None,
            "mean_actual_gain": float(np.mean([r["delta_actual"] for r in paired]))
            if paired
            else None,
            "native_steps": receipt["native_steps"],
            "job_wall_seconds": receipt["job_wall_seconds"],
            "rejection_reasons": dict(
                Counter(s for r in good for s in r["candidate"]["rejection_reasons"])
            ),
            "forward_per_case": float(
                np.mean([r["candidate"]["solver"]["forward_transitions"] for r in good])
            )
            if good
            else None,
            "backward_per_case": float(
                np.mean([r["candidate"]["solver"]["backward_transitions"] for r in good])
            )
            if good
            else None,
            "median_solver_ms": float(
                np.median([1000 * r["candidate"]["solver"]["solver_wall_seconds"] for r in good])
            )
            if good
            else None,
            "fidelity_by_acceptance": {},
        }
        for accepted in (False, True):
            group = [r for r in paired if r["candidate"]["accepted"] == accepted]
            c["fidelity_by_acceptance"][str(accepted)] = {
                "comparable": len(group),
                "improved": sum(r["delta_actual"] > 0 for r in group),
            }
        if reach:
            c["minimum_G"] = {
                "comparable": len(reach),
                "witness_both": sum(r["witness_both_residuals"] for r in reach),
                "certified_failure": sum(r["bounds_force_threshold_failure"] for r in reach),
                "mean_lower": float(np.mean([r["lower_bound_G"] for r in reach])),
            }
        row_files = [str((folder / e["file"]).relative_to(out)) for e in receipt["cohort"]]
        c["case_records"] = row_files
        rows.append(c)
    result = {
        "scope": "validation_only",
        "comparison": "same frozen proposals and source A histories",
        "plan_hash": digest(plan),
        "results": rows,
        "runtime": runtime(),
    }
    write_json(out / "summary.json", result)
    return result


@contextmanager
def single_writer(out):
    with (out / "writer.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def main():
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=("plan", "run", "report"))
    p.add_argument("--plan", required=True, type=Path)
    p.add_argument("--config", type=Path, default=Path("configs/experiments/teacher_screen.yaml"))
    p.add_argument("--task")
    args = p.parse_args()
    exp = Run(args.plan)
    cfg = yaml.safe_load(args.config.read_text())
    plan = build_plan(exp, cfg)
    out = (
        exp.root / "development_diagnostics" / exp.run_id / ("teacher-screen-" + digest(plan)[:12])
    )
    out.mkdir(parents=True, exist_ok=True)
    manifest = out / "plan.json"
    if args.command == "plan":
        write_json(manifest, plan)
        print(manifest, plan["estimated"], flush=True)
        return
    if not manifest.is_file() or read(manifest) != plan:
        p.error("run the plan command to write the bounded screen manifest first")
    torch.set_num_threads(1)
    with single_writer(out):
        if args.command == "run":
            for task in cfg["tasks"]:
                if not args.task or args.task == task:
                    run_task(exp, plan, out, task)
        result = aggregate(plan, out)
        from .teacher_screen_report import report

        report(out, result)
        print(out / "summary.json", flush=True)


if __name__ == "__main__":
    main()
