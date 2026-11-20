"""Read sealed stage receipts to refresh offline/online compute and data accounting."""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter, defaultdict
from datetime import UTC, datetime
from hashlib import sha256
from html import escape
from pathlib import Path
from statistics import median

import yaml

from rechunk.artifacts import file_hash, read, write_json
from rechunk.histories import valid_anchors
from rechunk.planning import build

GPU_KINDS = {"wm", "policy", "recorded", "proposals"}
CORE = ("smoke", "first_pilot", "pilot", "confirmation")
ALT = ("confirmation_low_budget", "confirmation_long_execution")
POLICY_COUNTS = (
    "completed_updates",
    "stage_targets",
    "inherited_targets",
    "original_targets",
    "synthetic_targets",
    "unique_synthetic_examples_seen",
    "unique_synthetic_episodes_seen",
    "accepted_example_count",
    "original_anchor_count",
)


def source_pool(root, task, cfg):
    ds = read(root / "original_data" / task / "dataset.json")
    split = read(root / "splits" / f"{task}.json")
    lengths = ds["lengths"]
    d = cfg["condition"]
    result = {}
    for name, ids in split["ids"].items():
        if name == "train":
            ids = ids[: cfg.get("train_limit")]
        ns = [lengths[i] for i in ids]
        result[name] = {
            "episodes": len(ids),
            "rows": sum(ns),
            "adjacent_transitions": sum(n - 1 for n in ns),
            "forecast_windows": sum(max(n - cfg["world"]["rollout"], 0) for n in ns),
            "policy_windows_all_clocks": sum(max(n - d["H"] + 1, 0) for n in ns),
            "eligible_policy_decisions": sum(len(range(0, n - d["H"] + 1, d["K"])) for n in ns),
            "eligible_teacher_decisions": sum(
                sum(
                    t % d["K"] == 0
                    for t in valid_anchors(
                        n, "teacher", **{k: d[k] for k in ("H", "K", "L", "B", "L_f")}
                    )
                )
                for n in ns
            ),
        }
    return {
        "dataset_hash": ds["dataset_hash"],
        "dataset_manifest": f"original_data/{task}/dataset.json",
        "split_manifest": f"splits/{task}.json",
        "splits": result,
    }


def model_presentations(path):
    record = read(path)
    members = [
        read((path.parent / m["path"]).parent / "training.json") for m in record.get("members", ())
    ] or [record]
    windows = transitions = 0
    for m in members:
        c = m["config"]
        steps = m["final_step"]
        warm = min(c["warmup_steps"], steps)
        windows += steps * c["batch_size"]
        transitions += (warm + (steps - warm) * c["rollout"]) * c["batch_size"]
    return {
        "model_fits": len(members),
        "window_presentations": windows,
        "native_transition_target_presentations": transitions,
        "unique_bootstrap_source_episodes_per_fit": [
            len(set(m["episode_sample"])) for m in members
        ],
    }


def resources(j, cfg):
    return "gpu" if cfg["device"].startswith("cuda") and j["kind"] in GPU_KINDS else "cpu"


def stage(root, planpath, cfg, j, environments):
    path = planpath.parent / "jobs" / j["id"] / "stage.json"
    resource = resources(j, cfg)
    base = {
        "id": j["id"],
        "kind": j["kind"],
        "task": j["task"],
        "seed": j["seed"],
        "resource": resource,
        "receipt": str(path.relative_to(root)),
        "status": "planned",
    }
    if not path.exists():
        return base
    raw = path.read_bytes()
    r = json.loads(raw)
    base.update(
        status=r["status"],
        receipt_sha256=sha256(raw).hexdigest(),
        started_unix=r.get("started_unix"),
        seconds=r.get("wall_seconds"),
        native_steps=r.get("physical_native_steps"),
        inherited_from=r.get("inherited_from", {}).get("path"),
        reason=r.get("reason"),
    )
    env = r.get("environment", {})
    env_key = sha256(json.dumps(env, sort_keys=True).encode()).hexdigest()[:16]
    environments.setdefault(env_key, env)
    base["environment"] = env_key
    if r["status"] != "completed" or base["inherited_from"]:
        return base
    outputs = {k: root / v["path"] for k, v in r["outputs"].items()}
    if "training" in outputs:
        src = read(outputs["training"])
        p = {k: src.get(k) for k in POLICY_COUNTS}
        draw_counts = list(src.get("label_draw_counts", {}).values())
        p["draws_per_seen_label"] = (
            {
                "min": min(draw_counts),
                "median": median(draw_counts),
                "max": max(draw_counts),
            }
            if draw_counts
            else None
        )
        p.update(
            manifest=str(outputs["training"].relative_to(root)),
            cache_builds=len(src["bank_history"]),
            cache_build_seconds=sum(x["seconds"] for x in src["bank_history"]),
        )
        base["policy"] = p
    if "model" in outputs:
        src = outputs["model"].parent / "training.json"
        base["world"] = dict(manifest=str(src.relative_to(root)), **model_presentations(src))
    if "labels" in outputs:
        src = read(outputs["labels"])
        ids = set()
        with (outputs["labels"].parent / src["examples"]).open() as stream:
            for row in stream:
                ids.add(json.loads(row)["episode_id"])
        if len(ids) != src["accepted_episodes"]:
            raise ValueError(f"accepted-source count mismatch in {outputs['labels']}")
        base["labels"] = {
            "manifest": str(outputs["labels"].relative_to(root)),
            "attempts": src["attempts"],
            "accepted": src["count"],
            "attempted_episodes": src["attempt_episodes"],
            "accepted_source_episode_ids": sorted(ids),
            "accepted_phases": src["accepted_phases"],
        }
    if j["kind"] == "proposals":
        base["proposal_rows_by_split"] = {k: len(read(v)) for k, v in outputs.items()}
    if "rollouts" in outputs:
        rows = [x for x in read(outputs["rollouts"]) if x["status"] == "completed"]
        by = defaultdict(list)
        for x in rows:
            by[(x["method"], x["M"])].append(x)
        base["online"] = {
            "index": str(outputs["rollouts"].relative_to(root)),
            "trajectories": len(rows),
            "reused_parent_trajectories": sum(
                Path(x["file"]).is_absolute() or ".." in Path(x["file"]).parts for x in rows
            ),
            "executed_native_steps": sum(x["native_steps"] for x in rows),
            "per_method_M": [
                {
                    "method": method,
                    "M": M,
                    "K": cfg["condition"]["K"],
                    "trajectories": len(xs),
                    "native_steps": sum(x["native_steps"] for x in xs),
                    "median_trajectory_median_call_ms": median(x["latency_ms"] for x in xs),
                }
                for (method, M), xs in sorted(by.items())
            ],
        }
    return base


def summarize(stages):
    labels = [s["labels"] for s in stages if "labels" in s]
    accepted_ids = {
        (s["task"], e)
        for s in stages
        if "labels" in s
        for e in s["labels"]["accepted_source_episode_ids"]
    }
    count = Counter(s["status"] for s in stages)
    physical = [s["native_steps"] for s in stages if s.get("native_steps") is not None]
    return {
        "status": dict(count),
        "planned_stages": len(stages),
        "timed_stages": sum(s.get("seconds") is not None for s in stages),
        **{
            f"{resource}_stage_seconds": sum(
                s["seconds"]
                for s in stages
                if s["resource"] == resource and s.get("seconds") is not None
            )
            for resource in ("gpu", "cpu")
        },
        "native_steps_counter_sum": sum(physical) if physical else None,
        "stages_with_counters": len(physical),
        "completed_without_counter": sum(
            s["status"] == "completed" and s.get("native_steps") is None for s in stages
        ),
        "world_window_presentations": sum(
            s.get("world", {}).get("window_presentations", 0) for s in stages
        ),
        **{
            k: sum(s.get("policy", {}).get(k, 0) for s in stages)
            for k in ("stage_targets", "synthetic_targets", "original_targets")
        },
        "train_label_attempts": sum(x["attempts"] for x in labels),
        "accepted": sum(x["accepted"] for x in labels),
        "distinct_accepted_source_episodes": len(accepted_ids),
        "new_production_label_stages": len(labels),
    }


def offline_pipeline_costs(jobs, stages):
    """Charge each completed checkpoint for every distinct prerequisite in its DAG."""
    reached = {}
    receipts = {s["id"]: s for s in stages}
    budgets = []
    for j in jobs:
        ancestors = {j["id"]}
        for parent in j["dependencies"]:
            ancestors.update(reached[parent])
        reached[j["id"]] = ancestors
        endpoint = receipts[j["id"]]
        if j["kind"] != "policy" or "policy" not in endpoint:
            continue
        parents = [receipts[k] for k in sorted(ancestors)]
        if any(s["status"] != "completed" or s.get("inherited_from") for s in parents):
            continue
        training = endpoint["policy"]
        budgets.append(
            {
                "method": j["id"].split("/")[-1],
                "task": j["task"],
                "seed": j["seed"],
                "stages": [s["id"] for s in parents],
                "checkpoint_supervised_draws": training["stage_targets"]
                + training["inherited_targets"],
                "pipeline_gpu_stage_seconds": sum(
                    s["seconds"] for s in parents if s["resource"] == "gpu"
                ),
                "pipeline_cpu_stage_seconds": sum(
                    s["seconds"] for s in parents if s["resource"] == "cpu"
                ),
                "own_policy_fit_seconds": endpoint["seconds"],
                "pipeline_supervised_policy_draws": sum(
                    s.get("policy", {}).get("stage_targets", 0) for s in parents
                ),
            }
        )
    return budgets


def scope_plan(root, name, rel, environments):
    p = root / rel
    plan = read(p)
    cfg = plan["config"]
    stages = [stage(root, p, cfg, j, environments) for j in plan["jobs"]]
    return {
        "name": name,
        "plan": rel,
        "plan_sha256": file_hash(p),
        "condition": cfg["condition"],
        "scope": plan["scope"],
        "training_device": cfg["device"],
        "evaluation_device": cfg["evaluation_device"],
        "cpu_threads": cfg.get("cpu_threads", 2),
        "seeds": cfg["seeds"],
        "evaluation_M": cfg["evaluation_M"],
        "conditions_manifest": str((p.parent / "conditions.json").relative_to(root))
        if (p.parent / "conditions.json").exists()
        else None,
        "estimated": plan["estimated"],
        "caps": cfg["caps"],
        "pools": {task: source_pool(root, task, cfg) for task in cfg["tasks"]},
        "summary": summarize(stages),
        "build_costs": offline_pipeline_costs(plan["jobs"], stages),
        "stages": stages,
    }


def overlap(plans):
    # A stage with an open timer has no final duration. Its occupancy is unknown.
    events = []
    noninherited_gpu = set()
    for plan in plans:
        for s in plan["stages"]:
            if s.get("seconds") is None or s.get("started_unix") is None:
                continue
            key = (plan["name"], s["id"], s["resource"])
            if (
                s["resource"] == "gpu"
                and not s.get("inherited_from")
                and not s["id"].endswith("/recorded-reference")
            ):
                noninherited_gpu.add(key)
            events.extend(
                [
                    (s["started_unix"], 1, key),
                    (s["started_unix"] + s["seconds"], -1, key),
                ]
            )
    active = set()
    shared = mixed = cpu = gpu = new_gpu = 0.0
    peak = peak_cpu = peak_gpu = 0
    example = ()
    previous = None
    for t, delta, key in sorted(events):
        elapsed = 0 if previous is None else t - previous
        nr_cpu = sum(x[2] == "cpu" for x in active)
        if len(active) > 1:
            shared += elapsed
            if 0 < nr_cpu < len(active):
                mixed += elapsed
            if nr_cpu >= 2:
                cpu += elapsed
            if len(active) - nr_cpu >= 2:
                gpu += elapsed
            if len(active & noninherited_gpu) >= 2:
                new_gpu += elapsed
        if elapsed and len(active) > peak:
            peak = len(active)
            example = sorted(active)
        if elapsed:
            peak_cpu = max(peak_cpu, nr_cpu)
            peak_gpu = max(peak_gpu, len(active) - nr_cpu)
        (active.add if delta == 1 else active.remove)(key)
        previous = t
    return {
        "shared_elapsed_seconds": shared,
        "mixed_cpu_gpu_elapsed_seconds": mixed,
        "multiple_cpu_stage_elapsed_seconds": cpu,
        "multiple_gpu_assigned_elapsed_seconds": gpu,
        "multiple_noninherited_gpu_model_stage_elapsed_seconds": new_gpu,
        "peak_live_stages": peak,
        "peak_cpu_stages": peak_cpu,
        "peak_gpu_stages": peak_gpu,
        "peak_example": example,
    }


def measured_references(plan, task, stage_name):
    return [
        s
        for s in plan["stages"]
        if s["task"] == task
        and s["id"].endswith("/" + stage_name)
        and s["status"] == "completed"
        and s.get("seconds") is not None
        and not s.get("inherited_from")
    ]


def forecasts(root, plans, config_dir):
    base = next(p for p in plans if p["name"] == "confirmation")
    pilot = next(p for p in plans if p["name"] == "pilot")
    basis = read(root / base["plan"])["config"]
    dev = read(root / pilot["plan"])["config"]
    result = []
    for name in ALT:
        c = yaml.safe_load((config_dir / f"{name}.yaml").read_text())
        planned = build(c)
        path = f"manifests/{c['profile']}-{planned['config_hash'][:12]}/plan.json"
        d = c["condition"]
        rows = []
        for j in planned["jobs"]:
            name_stage = j["id"].split("/")[-1]
            if j["seed"] != c["seeds"][0]:
                continue

            observed = measured_references(base, j["task"], name_stage)
            ref = basis
            if not observed:
                observed = measured_references(pilot, j["task"], name_stage)
                ref = dev
            if not observed:
                continue
            mult = 1.0
            if j["kind"] == "wm":
                mult = c["world"]["steps"] / ref["world"]["steps"]
            elif j["kind"] == "policy":
                key = "warm_steps" if name_stage == "warm" else "steps"
                numerator, denominator = c["policy"][key], ref["policy"][key]
                if name_stage == "DP":
                    numerator += c["policy"]["warm_steps"]
                    denominator += ref["policy"]["warm_steps"]
                mult = numerator / denominator
            elif j["kind"] == "evaluate":
                mult = (
                    c["rollout_cases"]
                    * len(c["evaluation_M"])
                    / (ref["rollout_cases"] * len(ref["evaluation_M"]))
                )
            elif j["kind"] in ("labels", "audit"):
                n = "production_cases" if j["kind"] == "labels" else "audit_cases"
                mult = (
                    (c[n] / ref[n])
                    * (c["teacher"]["iterations"] / ref["teacher"]["iterations"])
                    * (c["teacher"]["restarts"] / ref["teacher"]["restarts"])
                    * ((d["B"] + d["L_f"]) / (ref["condition"]["B"] + ref["condition"]["L_f"]))
                )
            elif j["kind"] == "recorded":
                mult = c["audit_cases"] / ref["audit_cases"]
            elif j["kind"] == "proposals":
                mult = max(1.0, c["production_cases"] / ref["production_cases"])
            rows.append(
                {
                    "stage": name_stage,
                    "resource": resources(j, c),
                    "observed_receipts": [s["receipt"] for s in observed],
                    "reference_median_seconds": median(s["seconds"] for s in observed),
                    "scale": mult,
                    "projected_seconds_per_seed": mult * median(s["seconds"] for s in observed),
                }
            )
        totals = {
            f"{r}_seconds": len(c["seeds"])
            * sum(x["projected_seconds_per_seed"] for x in rows if x["resource"] == r)
            for r in ("gpu", "cpu")
        }
        result.append(
            dict(
                config=f"{name}.yaml",
                manifest=path,
                manifest_exists=(root / path).exists(),
                condition=d,
                actual_receipts=sum(
                    1
                    for j in planned["jobs"]
                    if ((root / path).parent / "jobs" / j["id"] / "stage.json").exists()
                ),
                rows=rows,
                **totals,
                planned=planned["estimated"],
                caps=c["caps"],
            )
        )
    return result


def supplemental_work(root, catalog, primary):
    rows = []
    parent = (root / primary["plan"]).parent
    entries = [
        (name, rel)
        for scope in ("supplements", "final_supplements")
        for name, rel in catalog.get(scope, {}).items()
    ]
    if len({path for _, path in entries}) != len(entries):
        raise ValueError("A supplemental product is listed more than once in the release")
    for name, rel in entries:
        p = root / rel
        location = p.parent
        row = {
            "name": name,
            "product": rel,
            "available": p.exists(),
            "gpu_seconds": None,
            "cpu_seconds": None,
            "native_steps": None,
            "records": [],
            "scope": "No separate stage timer or interaction ledger.",
        }

        def record(path, records=row["records"]):
            records.append(str(path.relative_to(root)))
            return read(path)

        if location.name.startswith("teacher-screen-") and (location / "summary.json").exists():
            results = record(location / "summary.json")["results"]
            row.update(
                cpu_seconds=sum(r["job_wall_seconds"] for r in results),
                native_steps=sum(r["native_steps"] for r in results),
                scope="CPU solver/filter and paired branches on validation. Baseline reuses saved branches.",
            )
        elif location.name == "data-review":
            captures = []
            native = 0
            for task in primary["pools"]:
                saved = root / "development_diagnostics/data_review" / f"{task}.json"
                verification = root / "development_diagnostics/branch_verification" / f"{task}.json"
                if saved.exists():
                    ref = record(saved)
                    captures.append(ref["capture_seconds"])
                    native += ref["capture_native_steps"]
                if verification.exists():
                    native += sum(r["native_steps"] for r in record(verification)["records"])
            row.update(
                cpu_seconds=sum(captures),
                native_steps=native,
                scope="Capture timer covers gallery replay and encoding its numeric arrays. Interaction count also includes the separate ten-episode branch check per task.",
            )
        elif location.name.startswith("pusht-state-local-screen-"):
            directory = root / "manifests" / location.name
            plan = record(directory / "plan.json")
            fits = [
                record(directory / j["name"] / "fit.json")
                for j in plan["jobs"]
                if (directory / j["name"] / "fit.json").exists()
            ]
            fits = [f for f in fits if f["status"] == "completed"]
            row.update(
                gpu_seconds=sum(
                    f["seconds"] for f in fits if f["config"]["device"].startswith("cuda")
                ),
                cpu_seconds=sum(f["seconds"] for f in fits if f["config"]["device"] == "cpu"),
                native_steps=0,
                training_windows=sum(
                    f["config"]["steps"] * f["config"]["batch_size"] for f in fits
                ),
                scope="Seven declared state screens. Fit timers exclude report generation. Shared means the common baseline inside the screen.",
            )
        elif location.name.startswith("generic-dinov2-"):
            directory = root / "manifests" / location.name
            plan = record(directory / "plan.json")
            entries = [
                record(directory / (j["id"] + ".json"))
                for j in plan["jobs"]
                if (directory / (j["id"] + ".json")).exists()
            ]
            row.update(
                gpu_seconds=sum(x.get("seconds", 0) for x in entries),
                native_steps=0,
                scope="Generic-image encoder prior. Fit and forecast timers exclude fetching weights and gallery rendering.",
            )
            if any("checkpoint" in x for x in entries):
                c = plan["config"]["model"]
                row["training_windows"] = c["steps"] * c["batch_size"]
        elif (
            location.name == "contact_timing"
            and "final_prediction_tests" in p.parts
            and (location / "summary.json").exists()
        ):
            measurement = record(location / "summary.json")
            row.update(
                cpu_seconds=measurement["trace_cpu_stage_seconds"],
                native_steps=measurement["physical_native_steps"],
                scope="Exactly one replay for each of eleven frozen test episodes. Replay timer excludes subsequent joins to each pipeline seed.",
            )
        elif location.name == "contact_timing" and (location / "traces.json").exists():
            row.update(
                native_steps=record(location / "traces.json")["physical_native_steps"],
                scope="Validation episode replay to compare reported contact clocks. No model fitting.",
            )
        elif (
            location.name == "physical_model_comparison"
            and (parent / "physical_model_comparison/status.json").exists()
        ):
            s = record(parent / "physical_model_comparison/status.json")
            row.update(
                cpu_seconds=s["elapsed_seconds"],
                native_steps=0,
                scope="Fits no new parameters. Evaluates models on stored branch commands and states, with report rendering.",
            )
        elif location.name.startswith("policy-inference-controls-"):
            directory = root / "development_diagnostics" / location.name
            if (directory / "results.json").exists():
                r = record(directory / "results.json")
                row.update(
                    cpu_seconds=r["wall_seconds"],
                    process_cpu_seconds=r["cpu_seconds"],
                    peak_host_load_1min=r["peak_reported_one_minute_host_load"],
                    network_evaluations=sum(
                        x["actual_online_network_evaluations"] for x in r["cases"]
                    ),
                    warmup_evaluations=sum(x["warmup_evaluations"] for x in r["cases"]),
                    native_steps=r["total_native_steps"],
                    cpu_threads=read(directory / "plan.json")["cpu_threads"],
                    scope=(
                        f"One shared CPU lane with three PyTorch threads. Case timers sum to {r['wall_seconds']:.2f} wall s and {r['cpu_seconds']:.2f} process CPU s. "
                        f"Peak one-minute host load {r['peak_reported_one_minute_host_load']:.2f}. Gallery rendering is outside the timer."
                    ),
                )
        elif location.name == "reliability" or "toy-stopping" in rel:
            row.update(
                native_steps=0,
                scope="Reanalysis of saved observations and predictions.",
            )
        elif "policy-axis-" in rel or "policy-axes-" in rel:
            row["scope"] = "Stage costs already appear in the policy-axis rows."
        elif "visual_review" in rel:
            row.update(
                native_steps=0,
                scope="Visual readout and forecast rendering on saved observations. Component timers unavailable.",
            )
        elif "compute/index.html" in rel:
            continue
        rows.append(row)
    return rows


def tab(cols, rows):
    line = lambda r: "| " + " | ".join(str(x) for x in r) + " |"
    return "\n".join([line(cols), line(["---"] * len(cols)), *(line(r) for r in rows)])


def links(root, dst, path, title):
    return f"[{title}]({os.path.relpath(root / path, dst)})"


def make_doc(ledger, root, dest, gallery):
    plans = ledger["plans"]
    primary = next(p for p in plans if p["name"] == "pilot")
    confirm = next(p for p in plans if p["name"] == "confirmation")
    prefix = dest.parent
    link = lambda path, title: links(root, prefix, path, title)

    def f(x):
        return "—" if x is None else f"{x:,.2f}"

    def native(s):
        if s["completed_without_counter"]:
            return f"partial ({s['stages_with_counters']} stages metered)"
        return (
            f"{s['native_steps_counter_sum']:,}"
            if s["native_steps_counter_sum"] is not None
            else "—"
        )

    def name(p):
        return link(p["plan"], p["name"])

    def table_summary(p):
        s = p["summary"]
        return [
            name(p),
            "/".join(
                str(s["status"].get(k, 0))
                for k in ("completed", "not-run", "running", "planned", "failed")
            ),
            f(s["gpu_stage_seconds"]),
            f(s["cpu_stage_seconds"]),
            native(s),
            f"{s['world_window_presentations']:,}",
            f"{s['original_targets']:,}",
            f"{s['synthetic_targets']:,}",
        ]

    intervals = ledger["concurrency"]

    def profile_by_kind(p, k):
        stages = [s for s in p["stages"] if s["kind"] == k and s.get("seconds") is not None]
        if not stages:
            return ["—"] * 4
        return [
            len(stages),
            f(sum(s["seconds"] for s in stages if s["resource"] == "gpu")),
            f(sum(s["seconds"] for s in stages if s["resource"] == "cpu")),
            f"{sum(s.get('native_steps') or 0 for s in stages):,}"
            if all(s.get("native_steps") is not None for s in stages)
            else "partial",
        ]

    early = [p for p in plans if p["name"] in ("smoke", "first_pilot")]
    recovered = ", ".join(
        p["name"]
        + " "
        + f"{sum(s.get('online', {}).get('executed_native_steps', 0) for s in p['stages']):,}"
        for p in early
    )
    example = " and ".join(name + " " + stage for name, stage, _ in intervals["peak_example"])
    blocks = [
        "# Compute and information budget",
        f"Receipt snapshot at {ledger['snapshot_utc']}. The three-task primary development pilot used **{primary['summary']['gpu_stage_seconds'] / 3600:.4f} GPU-designated hours**, **{primary['summary']['cpu_stage_seconds'] / 60:.2f} CPU-stage minutes** and **{primary['summary']['native_steps_counter_sum']:,} simulator steps**. "
        f"The frozen Push-T confirmation has {confirm['summary']['status'].get('completed', 0)} of {confirm['summary']['planned_stages']} stage receipts marked complete. "
        + link(
            gallery / "index.html",
            "Exact per-stage times, native counters and manifests",
        )
        + " · "
        + link(gallery / "ledger.json", "Machine-readable accounting"),
        "## Work recorded by the released experiments",
        "Stage times are elapsed seconds. GPU stages follow the one-device reservation used by the Slurm submission script. This includes host-side preparation and the reference forecast stage. The local host did not record scheduler billing, accelerator kernel occupancy, energy or process CPU time for these stages. CPU time in this table means elapsed time for CPU-assigned stages. Work can overlap across plans.",
        tab(
            [
                "plan",
                "done/skipped/running/planned/failed",
                "GPU s",
                "CPU s",
                "native steps",
                "WM window draws",
                "original policy draws",
                "synthetic policy draws",
            ],
            [table_summary(p) for p in plans],
        ),
        "Only stages with a closed timer contribute elapsed time or draws. A skipped stage can incur setup time. Axis receipts that link cached parent outputs contribute their own overhead and zero new training draws. The early smoke and first local pilot predate the stage-level native counter. A zero on a later report receipt cannot recover their simulator use. Rollout-only step counts can still be recovered from individual evaluation indexes. Re-rendered receipts record the most recent render. Initial renders, retries, interactive checks and missing standalone analysis timers have incomplete accounting.",
        f"The early evaluation indexes alone recover {recovered} native rollout steps. These lower bounds exclude branch replay and additional student audits inside the evaluation stage.",
        "## Where time and simulator interactions went",
        tab(
            [
                "stage",
                "pilot receipts",
                "GPU s",
                "CPU s",
                "native steps",
                "confirmation receipts",
                "GPU s",
                "CPU s",
                "native steps",
            ],
            [
                [k, *profile_by_kind(primary, k), *profile_by_kind(confirm, k)]
                for k in (
                    "integrity",
                    "wm",
                    "recorded",
                    "proposals",
                    "labels",
                    "audit",
                    "policy",
                    "evaluate",
                    "report",
                )
            ],
        ),
        "The labels stage covers offline model optimization and filtering. The audit stage covers paired physical verification. Evaluation also includes student audits, and reporting includes milestone rendering. Cache refresh time is a subset of the policy stage. Stage receipts expose payload hashes, native counters and unchanged configuration settings.",
        "## Original trajectories and eligible training decisions",
        "Each native row contains a state and an issued command. Adjacent recorded states provide the native transition targets. A policy may use the final recorded command in a chunk. Each method uses the same frozen episode splits within a plan. Totals across seeds or model families reuse the same physical data.",
        tab(
            [
                "dataset",
                "train/validation/test episodes",
                "training rows",
                "observed train transitions",
                "all-clock H windows",
                "K-spaced policy decisions",
                "eligible teacher anchors",
                "WM R-step windows",
            ],
            [
                [
                    link(v["dataset_manifest"], k),
                    "/".join(
                        str(v["splits"][s]["episodes"]) for s in ("train", "validation", "test")
                    ),
                    *[
                        f"{v['splits']['train'][i]:,}"
                        for i in (
                            "rows",
                            "adjacent_transitions",
                            "policy_windows_all_clocks",
                            "eligible_policy_decisions",
                            "eligible_teacher_decisions",
                            "forecast_windows",
                        )
                    ],
                ]
                for k, v in primary["pools"].items()
            ],
        ),
        "Original source payloads contain 25,650 rows from 206 Push-T demonstrations, 10,342 rows from 200 single-route demonstrations and 10,438 rows from 200 two-route demonstrations. Toy collection issued one action for every stored row. Its 20,780 collection steps are separate from all subsequent simulator audits and policy evaluations.",
        "The table uses the primary H=16, K=B=4, L=2, follow-through=2 and R=2. The ledger recomputes counts for each experiment. Candidate anchors require complete real history, an H-command target at the next decision, and follow-through successors. Fields for original rows, adjacent transitions and eligible windows are reported separately.",
        "## Offline construction and supervision",
        tab(
            [
                "plan/task/seed",
                "production attempts",
                "accepted",
                "distinct accepted source episodes",
                "policy original draws",
                "policy synthetic draws",
            ],
            [
                [
                    p["name"] + "/" + s["task"] + f"/s{s['seed']}",
                    s["labels"]["attempts"],
                    s["labels"]["accepted"],
                    len(s["labels"]["accepted_source_episode_ids"]),
                    f"{sum(k.get('policy', {}).get('original_targets', 0) for k in p['stages'] if k['task'] == s['task'] and k['seed'] == s['seed']):,}",
                    f"{sum(k.get('policy', {}).get('synthetic_targets', 0) for k in p['stages'] if k['task'] == s['task'] and k['seed'] == s['seed']):,}",
                ]
                for p in plans
                for s in p["stages"]
                if "labels" in s
            ],
        ),
        f"The primary pilot accepted {primary['summary']['accepted']} labels from {primary['summary']['train_label_attempts']} proposals across {primary['summary']['distinct_accepted_source_episodes']} task-qualified source episodes. Completed frozen label stages currently supply {confirm['summary']['accepted']} labels from {confirm['summary']['train_label_attempts']} attempts across {confirm['summary']['distinct_accepted_source_episodes']} unique Push-T source episodes, using an episode union across seeds.",
        "A draw means one sampled H-command policy target. World-model draws sample a measured training window per batch item, independently of policy draws. Per-member bootstrap repetition, supervised native-target presentations, cache rebuilds, per-checkpoint warm-start budgets and distinct synthetic examples actually drawn are in the ledger. A shared W0 stage counts once in plan totals. A method’s complete training history includes its inherited W0 draws. Accepted-source episode IDs give the across-seed union for each dataset. Proposal generation, offline acceptance and supervised resampling add no independently observed physical transitions.",
        "## Offline cost of producing one deployable checkpoint",
        "Push-T seed 17 is shared across these five development methods. The columns charge every distinct prerequisite of the final checkpoint exactly once within a row. For corrective students this includes trained dynamics, the R proposal policy, production labels and W0. Other evaluation and model-selection costs appear in the stage totals above. Methods share prerequisite products, so summing this table would double-count work.",
        tab(
            [
                "method",
                "checkpoint target draws",
                "all pipeline policy draws",
                "own policy stage s",
                "pipeline GPU s",
                "pipeline CPU s",
            ],
            [
                [
                    x["method"],
                    f"{x['checkpoint_supervised_draws']:,}",
                    f"{x['pipeline_supervised_policy_draws']:,}",
                    f(x["own_policy_fit_seconds"]),
                    f(x["pipeline_gpu_stage_seconds"]),
                    f(x["pipeline_cpu_stage_seconds"]),
                ]
                for x in primary["build_costs"]
                if x["task"] == "pusht" and x["method"] != "warm"
            ],
        ),
        "## Deployment timing",
        "The runner times one call that returns an H-command chunk and executes up to K commands. Median call times below first take the median per completed trajectory, then the median over nominal and disturbed trajectories. The batch-one timer covers native decoding and projection. Each trajectory makes one independent warm-up call before timing. History assembly, noise generation and physical stepping happen outside the call timer. Calls occur every K commands at the 0.1 s native control interval. Pooled medians depend on the host load and have no real-time guarantee.",
        tab(
            [
                "primary Push-T method",
                "M",
                "K",
                "evaluated trajectories",
                "median per-call ms",
            ],
            [
                [
                    v["method"],
                    v["M"],
                    v["K"],
                    v["trajectories"],
                    f(v["median_trajectory_median_call_ms"]),
                ]
                for s in primary["stages"]
                if s["task"] == "pusht" and "online" in s
                for v in s["online"]["per_method_M"]
            ],
        ),
        "## Resources, concurrent work and supplemental analyses",
        (
            f"The primary and confirmation configure CUDA float32 training, CPU evaluation and {primary['cpu_threads']} PyTorch CPU threads per process on an NVIDIA RTX 5000 Ada Generation. "
            f"The registered DAG receipts show a peak of {intervals['peak_live_stages']} live stages, with up to {intervals['peak_cpu_stages']} CPU stages or {intervals['peak_gpu_stages']} GPU-designated stages concurrently. Co-running stages covered {intervals['shared_elapsed_seconds']:.1f} elapsed seconds, including {intervals['mixed_cpu_gpu_elapsed_seconds']:.1f} s with a GPU- and a CPU-assigned stage and {intervals['multiple_cpu_stage_elapsed_seconds']:.1f} s with multiple CPU stages. "
            f"GPU-designated stages overlapped for {intervals['multiple_gpu_assigned_elapsed_seconds']:.3f} s, including {intervals['multiple_noninherited_gpu_model_stage_elapsed_seconds']:.3f} s after excluding inherited stages and CPU reference forecasts. "
            f"One recorded overlap involved {example}. These are lower bounds for host contention. Independent diagnostics, report renderers, other users and active stages with unclosed timers can share the host. Every receipt carries its environment revision, dirty flag, library versions and precision."
        ),
        tab(
            [
                "supplement",
                "GPU stage s",
                "CPU stage s",
                "native steps",
                "timing scope",
            ],
            [
                [
                    link(s["product"], s["name"]) if s["available"] else s["name"] + " (pending)",
                    f(s["gpu_seconds"]),
                    f(s["cpu_seconds"]),
                    "—" if s["native_steps"] is None else f"{s['native_steps']:,}",
                    s["scope"],
                ]
                for s in ledger["supplements"]
            ],
        ),
        "## Resource forecast for the alternate frozen conditions",
        tab(
            [
                "condition",
                "H/K/B/M",
                "stage receipts present",
                "GPU h (3 seeds)",
                "CPU h (3 seeds)",
                "serial wall h",
                "plan GPU cap h",
                "native-step forecast cap",
            ],
            [
                [
                    link(v["manifest"], v["config"]),
                    "/".join(str(v["condition"][k]) for k in ("H", "K", "B", "M")),
                    v["actual_receipts"],
                    f(v["gpu_seconds"] / 3600),
                    f(v["cpu_seconds"] / 3600),
                    f((v["gpu_seconds"] + v["cpu_seconds"]) / 3600),
                    f(v["caps"]["gpu_hours"]),
                    f"{v['planned']['simulator_steps']:,}",
                ]
                for v in ledger["forecast"]
            ],
        ),
        "Estimates use the per-stage median from available nominal confirmation seeds, with the primary Push-T pilot as fallback. Each projection links its measured receipts in the JSON. Training scales by optimizer updates, evaluation by rollout conditions and reset count, and the teacher by candidate count, optimizer iterations, restarts and B+follow-through. Proposal generation conservatively scales only upward with cases. Cached inference, simulation and report overhead can remain substantial at lower M. The estimates assign no speedup for lower M or fewer K-spaced policy calls. Actual termination, CPU load and file I/O can move timings in either direction.",
        "The Slurm template requests four CPUs, 16 GiB, a four-hour wall limit per array task and one GPU for GPU-designated stages. Each plan serializes its arrays at %1. Queue delays, setup preceding the stage timer and concurrent independent plans fall outside the serial wall forecast. For scheduling headroom, compare twice the point estimate against the declared GPU cap before launch. The proposed training configurations each cap total evaluation interactions at 3.2 million native steps. The table shows the tighter plan-specific prelaunch estimate.",
        "## Refresh",
        "From the repository root, run `uv run python -m rechunk.reporting.compute` after stage receipts close. The command reads the named release plans and writes this document plus the linked stage browser and JSON. It fits no model and launches no simulation.",
    ]
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text("\n\n".join(blocks) + "\n")


def browser(data, root, out):
    h = escape
    dest = root / out

    def link(path):
        return h(os.path.relpath(root / path, dest), quote=True)

    parts = [
        '<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Compute and information accounting</title>',
        "<style>body{font:16px/1.45 system-ui,sans-serif;color:#152c38;max-width:90rem;margin:auto;padding:2rem}table{border-collapse:collapse;width:100%;margin:1em 0;font-variant-numeric:tabular-nums}td,th{text-align:right;padding:.3em .7em;border-bottom:1px solid #d6dddf}td:first-child,th:first-child{text-align:left}a{color:#175a72}section{overflow-x:auto}summary{cursor:pointer;font-size:1.1rem;padding:.5em 0}</style>",
        "<h1>Compute and information accounting</h1><p>"
        + h(data["snapshot_utc"])
        + ' · <a href="ledger.json">Full ledger JSON</a></p>',
        "<p>Stage duration is the measured wall time in its CPU or GPU allocation class. Open stage IDs to inspect their receipts. Empty counters indicate missing measurements. The latest available report receipt represents the most recent render. New draws exclude inherited stages.</p>",
    ]
    for p in data["plans"]:
        parts.append(
            f'<details{" open" if p["name"] in ("pilot", "confirmation") else ""}><summary>{h(p["name"])} · {h(str(p["summary"]["status"]))}</summary><p><a href="{link(p["plan"])}">Plan and resources</a> · {h(str(p["condition"]))}</p><section><table><tr><th>Stage</th><th>Status</th><th>Class</th><th>Wall s</th><th>Native steps</th><th>WM draws</th><th>Policy draws</th><th>Synthetic draws</th><th>Created labels</th></tr>'
        )
        for s in p["stages"]:
            label = h(s["id"])
            if s.get("receipt_sha256"):
                label = f'<a href="{link(s["receipt"])}">{label}</a>'
            vals = [
                s["status"] + (" · reused" if s.get("inherited_from") else ""),
                s["resource"],
                None if s.get("seconds") is None else f"{s['seconds']:.6f}",
                s.get("native_steps"),
                s.get("world", {}).get("window_presentations"),
                s.get("policy", {}).get("stage_targets"),
                s.get("policy", {}).get("synthetic_targets"),
                f"{s['labels']['accepted']}/{s['labels']['attempts']}" if "labels" in s else None,
            ]
            parts.append(
                "<tr><td>"
                + label
                + "</td>"
                + "".join("<td>" + h(str(v) if v is not None else "—") + "</td>" for v in vals)
                + "</tr>"
            )
        parts.append("</table></section></details>")
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "index.html").write_text("\n".join(parts) + "</html>\n")


def refresh(root, release_file, dest):
    catalog = yaml.safe_load(release_file.read_text())
    axes = read(root / catalog["policy_axes"])
    named = (
        [(k, catalog[k]) for k in CORE]
        + [(f"axis {e['name']}", e["path"]) for e in axes["entries"]]
        + [(e["name"], e["plan"]) for e in catalog.get("deferred", [])]
    )
    if len({p for _, p in named}) != len(named):
        raise ValueError("release contains the same stage plan more than once")
    envs = {}
    plans = [scope_plan(root, k, p, envs) for k, p in named]
    gallery = Path("reports/compute")
    ledger = {
        "schema": 1,
        "snapshot_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "release_file": str(release_file),
        "release_sha256": file_hash(release_file),
        "policy_axis_suite": catalog["policy_axes"],
        "plans": plans,
        "environments": envs,
        "concurrency": overlap(plans),
        "forecast": forecasts(root, plans, release_file.parent),
        "supplements": supplemental_work(
            root, catalog, next(p for p in plans if p["name"] == "pilot")
        ),
    }
    write_json(root / gallery / "ledger.json", ledger)
    browser(ledger, root, gallery)
    make_doc(ledger, root, dest, gallery)
    return root / gallery / "index.html"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(os.getenv("RECHUNK_ROOT", "artifacts")))
    parser.add_argument("--release", type=Path, default=Path("configs/experiments/release.yaml"))
    parser.add_argument("--document", type=Path, default=Path("docs/COMPUTE.md"))
    args = parser.parse_args()
    print(refresh(args.root, args.release, args.document))
