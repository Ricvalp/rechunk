"""Bounded one-factor-at-a-time Push-T forecast pilot, independent of policy fitting."""

import argparse
import fcntl
import os
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from rechunk.artifacts import digest, file_hash, read, runtime, write_json
from rechunk.data import Dataset
from rechunk.evaluation.common import phase
from .training import train, lineage


def fixed_cases(ds, count, seed):
    rng = np.random.default_rng(seed)
    times = {
        i: rng.permutation(np.arange(7, len(ds.episode(i).obs) - 32)).tolist()
        for i in ds.split["validation"]
    }
    rows = []
    while len(rows) < count and any(times.values()):
        for eid in rng.permutation(list(times)):
            if times[eid]:
                t = times[eid].pop()
                rows.append(
                    {
                        "episode_id": int(eid),
                        "t": int(t),
                        "phase": phase(ds.task, ds.episode(eid), t),
                    }
                )
                if len(rows) == count:
                    break
    return rows


def plan(root, cfg):
    ds = Dataset.open(root, cfg["task"])
    d = digest(cfg)
    location = root / "manifests" / f"{cfg['name']}-{d[:12]}"
    basis = cfg["timing_basis"]
    jobs = [
        {
            **row,
            "dependencies": ["original_dataset", "fixed_validation_cohort"],
            "seed": cfg["seed"],
            "status": "planned",
        }
        for row in cfg["settings"]
    ]
    estimate = (
        sum(
            cfg["steps"]
            * basis["seconds"]
            / basis["measured_updates"]
            * basis["safety_multiple"]
            * max(1, j["rollout"] / 2)
            for j in jobs
        )
        / 3600
    )
    actual = {
        "training_runs": len(jobs),
        "teacher_configurations": 0,
        "simulator_native_steps": 0,
        "estimated_gpu_hours": estimate,
        "max_concurrent_jobs": 1,
    }
    fail = [k for k in actual if actual[k] > cfg["caps"][k]]
    cases = fixed_cases(ds, cfg["case_count"], cfg["case_seed"])
    record = {
        "config": cfg,
        "config_hash": d,
        **lineage(ds),
        "cases": cases,
        "jobs": jobs,
        "resource_estimate": actual,
        "over_budget": fail,
        "usage": "Stage 1 model-screen pilot. No final prediction cases opened.",
    }
    path = location / "plan.json"
    if path.exists() and record != read(path):
        raise ValueError("preexisting screen manifest differs")
    write_json(path, record)
    if fail:
        raise ValueError(f"caps exceeded: {fail}")
    return path


def fit_all(root, planfile):
    p = read(planfile)
    cfg = p["config"]
    torch.set_num_threads(cfg["cpu_threads"])
    run_id = planfile.parent.name
    with (planfile.parent / "writer.lock").open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        for row in p["jobs"]:
            output = root / "checkpoints" / run_id / row["name"]
            status_path = planfile.parent / row["name"] / "fit.json"
            if status_path.exists() and read(status_path)["status"] == "completed":
                if file_hash(output / "selected.pt") != read(status_path)["checkpoint_hash"]:
                    raise ValueError("screen checkpoint changed")
                continue
            ds = Dataset.open(root, cfg["task"], row["train_limit"])
            model_cfg = {
                k: cfg[k]
                for k in (
                    "steps",
                    "batch_size",
                    "width",
                    "device",
                    "lr",
                    "val_every",
                    "val_cases",
                    "val_horizon",
                    "seed",
                )
            }
            model_cfg.update(L=row["L"], rollout=row["rollout"], family="state")
            record = {
                "status": "running",
                "config": model_cfg,
                "environment": runtime(),
                **lineage(ds),
                "original_train_episodes": len(ds.split["train"]),
            }
            write_json(status_path, record)
            start = time.perf_counter()
            try:
                selected = train(ds, model_cfg, output)
            except BaseException as exc:
                write_json(status_path, {**record, "status": "failed", "reason": str(exc)})
                raise
            sec = time.perf_counter() - start
            write_json(
                status_path,
                {
                    **record,
                    "status": "completed",
                    "seconds": sec,
                    "checkpoint_hash": file_hash(selected),
                    "checkpoint": str(selected.relative_to(root)),
                },
            )
            print(f"{row['name']} completed {sec:.2f}s", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("plan", "fit", "report"))
    parser.add_argument(
        "--root", type=Path, default=Path(os.environ.get("RECHUNK_ROOT", "artifacts"))
    )
    parser.add_argument(
        "--config", type=Path, default=Path("configs/experiments/world_screen.yaml")
    )
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    p = plan(args.root, cfg)
    print(p, read(p)["resource_estimate"], flush=True)
    if args.stage == "fit":
        fit_all(args.root, p)
    elif args.stage == "report":
        from .screen_report import screen_report

        screen_report(args.root, p)


if __name__ == "__main__":
    main()
