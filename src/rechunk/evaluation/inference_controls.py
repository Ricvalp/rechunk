"""Inference-only comparisons on fixed, previously declared development resets."""

import argparse
from collections import defaultdict
import fcntl
import os
from pathlib import Path
import time

import numpy as np
import torch
import yaml

from rechunk.accounting import physical_budget
from rechunk.artifacts import digest, file_hash, read, runtime, write_json
from rechunk.data import Dataset
from rechunk.policies import load_policy
from rechunk.runner import Run
from .policy import rollout


def make_plan(source, spec):
    if source.final or source.plan["scope"] != "development":
        raise ValueError("inference controls consume a development pilot")
    task = spec["task"]
    seed = spec["pipeline_seed"]
    c = source.c
    prefix = f"{task}/s{seed}/"
    dataset = Dataset.open(source.root, task, c.get("train_limit"))
    index = source.output(prefix + "evaluate", "rollouts")
    original = read(index)
    ckpts = {
        m: source.output(prefix + m, "policy")
        for m in sorted({v["method"] for v in spec["conditions"]})
    }
    if spec["reference_M"] != c["condition"]["M"] or spec["reset_count"] != c["rollout_cases"]:
        raise ValueError("control resets and primary inference budget must match the named parent")
    cases = []
    for condition in spec["conditions"]:
        m = condition["method"]
        for i in range(spec["reset_count"]):
            s = c["evaluation_seed_base"] + i
            for mag in spec["pulse_magnitudes"]:
                base = [
                    r
                    for r in original
                    if r.get("method") == m
                    and r.get("M") == spec["reference_M"]
                    and r.get("seed") == s
                    and r.get("disturbance") == mag
                    and r.get("cache_mode") == "native"
                ]
                if len(base) != 1 or base[0]["checkpoint_hash"] != file_hash(ckpts[m]):
                    raise ValueError("missing paired development reference case")
                base = base[0]
                cases.append(
                    dict(
                        id=f"{m}-{condition['cache']}-M{condition['M']}-s{s}-d{mag}",
                        **condition,
                        reset_seed=s,
                        disturbance=mag,
                        reference=str((index.parent / base["file"]).relative_to(source.root)),
                        reference_hash=base["sha256"],
                        status="planned",
                    )
                )
    needed = len(cases) * c["episode_steps"]
    caps = spec["caps"]
    if (
        caps["training_runs"] != 0
        or caps["teacher_configurations"] != 0
        or caps["gpu_hours"] != 0
        or caps["max_concurrent_jobs"] != 1
        or needed > caps["native_steps"]
        or spec["estimated_cpu_lane_hours"] > caps["cpu_lane_hours"]
    ):
        raise ValueError("inference control suite exceeds explicit caps")
    plan = dict(
        spec=spec,
        parent_plan=str(source.plan_path.relative_to(source.root)),
        parent_plan_hash=file_hash(source.plan_path),
        dataset_hash=dataset.dataset_hash,
        split_hash=dataset.split_hash,
        normalizer_hash=dataset.norm_hash,
        checkpoints={
            m: dict(path=str(p.relative_to(source.root)), sha256=file_hash(p))
            for m, p in ckpts.items()
        },
        max_total_native_steps=needed,
        cases=cases,
        scope="development",
        evaluation_budget="inference-only, unchanged trained checkpoints and cache/teacher generation",
        cpu_threads=c["cpu_threads"],
        condition=c["condition"],
        episode_steps=c["episode_steps"],
    )
    directory = (
        source.root / "development_diagnostics" / ("policy-inference-controls-" + digest(plan)[:12])
    )
    plan_path = directory / "plan.json"
    if plan_path.exists() and read(plan_path) != plan:
        raise ValueError("different existing control plan")
    write_json(plan_path, plan)
    return plan_path, plan


def compare(row, reference):
    if not np.array_equal(row["observations"][0], reference["observations"][0]) or not np.allclose(
        row["direction"], reference["direction"]
    ):
        raise ValueError(
            "paired control did not restore its declared state or disturbance direction"
        )
    b = np.asarray(reference["issued"]).reshape(-1, 2)
    a = np.asarray(row["issued"]).reshape(-1, 2)
    n = min(len(a), len(b))
    delta = np.linalg.norm(a[:n] - b[:n], axis=-1)
    matched = None
    if row["cache_mode"] != "native":
        K = row["K"]
        if not np.allclose(a[: min(K, n)], b[: min(K, n)], atol=1e-4, rtol=0):
            raise ValueError("cache manipulation changed the empty-cache initialization")
        if len(row["calls"]) > 1 and len(reference["calls"]) > 1:
            first = np.asarray(row["calls"][1]["chunk"][:K])
            paired = np.asarray(reference["calls"][1]["chunk"][:K])
            matched = float(np.sqrt(np.mean(np.sum((first - paired) ** 2, axis=-1))))
    return dict(
        shared_native_steps=n,
        mean_native_command_delta=float(delta.mean()) if n else None,
        first_replan_paired_K_rmse=matched,
        delta_success=int(row["success"]) - int(reference["success"]),
        delta_terminal_overlap=row["terminal_overlap"] - reference["terminal_overlap"],
        delta_peak_overlap=row["peak_overlap"] - reference["peak_overlap"],
    )


def summarize(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r["method"], r["M"], r["cache_mode"], r["disturbance"]].append(r)
    cells = []
    for (method, M, mode, mag), case in groups.items():
        d = [r["paired"]["delta_success"] for r in case]
        ci = np.percentile(
            np.random.default_rng(1001).choice(d, (2000, len(d))).mean(1), [2.5, 97.5]
        )
        vals = [
            r["paired"]["first_replan_paired_K_rmse"]
            for r in case
            if r["paired"]["first_replan_paired_K_rmse"] is not None
        ]
        cells.append(
            dict(
                method=method,
                M=M,
                cache_mode=mode,
                disturbance=mag,
                episodes=len(case),
                successes=sum(r["success"] for r in case),
                exposed=sum(r["realized_nonzero_pulse_steps"] > 0 for r in case),
                reference_successes=sum(r["reference_success"] for r in case),
                mean_terminal_overlap=np.mean([r["terminal_overlap"] for r in case]),
                mean_peak_overlap=np.mean([r["peak_overlap"] for r in case]),
                mean_terminal_overlap_difference=np.mean(
                    [r["paired"]["delta_terminal_overlap"] for r in case]
                ),
                paired_success_difference=np.mean(d),
                conditional_paired_percentile_95=ci,
                median_episode_mean_command_delta=np.median(
                    [r["paired"]["mean_native_command_delta"] for r in case]
                ),
                median_first_replan_paired_K_rmse=np.median(vals) if vals else None,
                median_call_ms=np.median([r["median_call_ms"] for r in case]),
            )
        )
    return cells


def execute(source, plan_path, plan):
    out = plan_path.parent
    task = plan["spec"]["task"]
    seed = plan["spec"]["pipeline_seed"]
    ds = Dataset.open(source.root, task)
    cfg = {
        **plan["condition"],
        "seed": seed,
        "episode_steps": plan["episode_steps"],
        "evaluation_device": "cpu",
    }
    torch.set_num_threads(plan["cpu_threads"])
    with (out / "writer.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        final = out / "results.json"
        if final.exists():
            if read(final)["plan_hash"] != file_hash(plan_path):
                raise ValueError("plan changed")
            return final
        policies = {
            m: load_policy(source.root / v["path"], ds, device="cpu")
            for m, v in plan["checkpoints"].items()
        }
        shards = []
        elapsed = 0
        steps = 0
        for case in plan["cases"]:
            shard = out / "cases" / (case["id"] + ".json")
            meta = shard.with_suffix(".record.json")
            if meta.is_file() and shard.is_file() and file_hash(shard) == read(meta)["sha256"]:
                summary = read(meta)
            else:
                start = time.perf_counter()
                cpu = time.process_time()
                if elapsed / 3600 >= plan["spec"]["caps"]["cpu_lane_hours"]:
                    raise ValueError(
                        "inference comparison exceeded CPU lane cap; change configuration before resuming"
                    )
                with physical_budget(
                    min(plan["episode_steps"], plan["max_total_native_steps"] - steps)
                ) as count:
                    r = rollout(
                        ds,
                        policies[case["method"]],
                        cfg,
                        case["reset_seed"],
                        case["disturbance"],
                        case["M"],
                        cache_mode=case["cache"],
                    )
                original = source.root / case["reference"]
                if file_hash(original) != case["reference_hash"]:
                    raise ValueError("paired reference changed")
                base = read(original)
                metrics = compare(r, base)
                nn = sum(x["generation_evaluations"] for x in r["calls"])
                if any(x["generation_evaluations"] != case["M"] for x in r["calls"]):
                    raise ValueError("mismatched evaluation counts")
                summary = dict(
                    id=case["id"],
                    method=case["method"],
                    M=case["M"],
                    cache_mode=case["cache"],
                    disturbance=case["disturbance"],
                    seed=case["reset_seed"],
                    paired=metrics,
                    success=r["success"],
                    reference_success=base["success"],
                    terminal_overlap=r["terminal_overlap"],
                    peak_overlap=r["peak_overlap"],
                    realized_nonzero_pulse_steps=int(
                        np.count_nonzero(np.linalg.norm(r["actual_perturbations"], axis=-1) > 1e-7)
                    ),
                    actual_online_network_evaluations=nn,
                    warmup_evaluations=case["M"],
                    native_steps=count["steps"],
                    median_call_ms=float(np.median([x["latency_ms"] for x in r["calls"]])),
                    wall_seconds=time.perf_counter() - start,
                    cpu_seconds=time.process_time() - cpu,
                    host_load_1min=os.getloadavg()[0],
                    status="completed",
                    file=str(shard.relative_to(out)),
                )
                write_json(
                    shard,
                    {
                        **r,
                        **summary,
                        "checkpoint_hash": plan["checkpoints"][case["method"]]["sha256"],
                        "reference": case["reference"],
                        "reference_hash": case["reference_hash"],
                    },
                )
                summary["sha256"] = file_hash(shard)
                write_json(meta, summary)
            shards.append(summary)
            elapsed += summary["wall_seconds"]
            steps += summary["native_steps"]
            if len(shards) % 24 == 0:
                print(
                    f"{len(shards)}/{len(plan['cases'])} completed, {steps} native steps",
                    flush=True,
                )
        return write_json(
            final,
            dict(
                status="completed",
                plan_hash=file_hash(plan_path),
                plan="plan.json",
                hardware=runtime(),
                cells=summarize(shards),
                cases=shards,
                total_native_steps=steps,
                wall_seconds=elapsed,
                cpu_seconds=sum(r["cpu_seconds"] for r in shards),
                evaluation_device="cpu",
                timing="one sequential CPU evaluation lane, batch 1; host shared with other study jobs; warmup excluded",
                peak_reported_one_minute_host_load=max(r["host_load_1min"] for r in shards),
            ),
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent-plan", required=True, type=Path)
    parser.add_argument(
        "--config", default=Path("configs/experiments/policy_inference_controls.yaml"), type=Path
    )
    parser.add_argument("--run", action="store_true")
    parser.add_argument(
        "--render",
        action="store_true",
        help="render the complete numerical results without simulation",
    )
    a = parser.parse_args()
    source = Run(a.parent_plan)
    path, plan = make_plan(source, yaml.safe_load(a.config.read_text()))
    print(
        path,
        len(plan["cases"]),
        "paired new cases;",
        plan["max_total_native_steps"],
        "native-step cap",
        flush=True,
    )
    if a.run:
        print(execute(source, path, plan))
    if a.render:
        from rechunk.visualization.control_media import render

        print(render(source, path.parent / "results.json"))


if __name__ == "__main__":
    main()
