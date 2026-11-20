"""Generate a bounded one-factor development suite. The module never submits jobs."""

import argparse
import copy
import os
from pathlib import Path

import yaml

from rechunk.artifacts import digest, file_hash, read, write_json


PRIMARY = ("warm", "F", "R", "DP", "F+C", "R+C")


def inherited_names(cfg):
    worlds = {"wm-" + f for f in cfg["world"]["families"]}
    names = {"integrity", *worlds}
    if cfg["axis_name"] in ("unchanged-target", "mixture"):
        names.update(("proposals", "labels", "audit", *PRIMARY))
        names.update("recorded-" + name for name in [*cfg["world"]["families"], "reference"])
    elif cfg["axis_name"] in ("two-evaluations", "four-evaluations"):
        names.add("warm")
    return names


def _parent(run):
    from rechunk.runner import Run

    parent = run.c["policy_axis_parent"]
    path = run.root / parent["path"]
    if (
        not path.resolve().is_relative_to((run.root / "manifests").resolve())
        or file_hash(path) != parent["sha256"]
    ):
        raise ValueError("policy-axis parent plan checksum or path differs")
    source = Run(path)
    if source.final or run.final or source.c.get("policy_axis_parent"):
        raise ValueError("policy-axis studies consume an original development pilot")
    # Check all scientific choices not explicitly changed by this ablation.
    for k in (
        "world",
        "policy",
        "teacher",
        "production_cases",
        "audit_cases",
        "rollout_cases",
        "evaluation_seed_base",
        "episode_steps",
        "train_limit",
        "central",
        "device",
        "evaluation_device",
    ):
        if run.c.get(k) != source.c.get(k):
            raise ValueError(f"child of fixed policy pilot differs in {k}")
    return source


def reusable_stage(run, job, ds):
    from rechunk.runner import Unavailable

    name = job["id"].rsplit("/", 1)[1]
    if name not in inherited_names(run.c):
        return None
    source = _parent(run)
    parent = source.record(job["id"])
    if parent["status"] == "not-run":
        raise Unavailable("fixed parent: " + parent["reason"])
    if parent["status"] != "completed":
        raise ValueError(f"explicit parent pilot stage still needs execution: {job['id']}")
    for k, v in (
        ("dataset_hash", ds.dataset_hash),
        ("split_hash", ds.split_hash),
        ("normalizer_hash", ds.norm_hash),
    ):
        if parent[k] != v:
            raise ValueError("policy-axis stage cannot reuse a different training split")
    return {k: source.output(job["id"], k) for k in parent["outputs"]}


def inherited_rollouts(run, job, output_dir):
    """Base outcomes have the same frozen H/K/L/B/M, environment and initialization manifest."""
    source = _parent(run)
    if run.c["condition"] != source.c["condition"]:
        raise ValueError("matched target controls require the same rollout condition")
    path = source.output(job["id"], "rollouts")
    rows = []
    for r in read(path):
        if r.get("M") is not None and r["M"] not in run.c["evaluation_M"]:
            continue
        row = dict(r)
        if "file" in row:
            p = path.parent / row["file"]
            if file_hash(p) != row["sha256"]:
                raise ValueError("paired original rollout changed after completion")
            row["file"] = os.path.relpath(p, output_dir)
        rows.append(row)
    parent_outputs = source.record(job["id"])["outputs"]
    return rows, {
        k: source.output(job["id"], k) for k in parent_outputs if k.startswith("student-")
    }


def merge_student_outputs(current, previous):
    p = current["student-imitation"]
    summary = read(p)
    old = read(previous["student-imitation"])
    if old["cases"] != summary["cases"] or old["split"] != summary["split"]:
        raise ValueError("matched control student audit case mismatch")
    combined = {**previous, **current}
    for k, v in old["methods"].items():
        record = previous["student-" + k]
        summary["methods"][k] = {**v, "file": os.path.relpath(record, p.parent)}
    write_json(p, summary)
    return combined


def make_suite(config_file, root, parent_path=None):
    from rechunk.planning import build, make_plan

    spec = yaml.safe_load(Path(config_file).read_text())
    root = Path(root).resolve()
    if parent_path is None:
        parent_path, _ = make_plan(spec["parent_config"], root)
    parent_path = Path(parent_path).resolve()
    if not parent_path.is_relative_to(root / "manifests"):
        raise ValueError("base plan must be in the explicitly supplied portable artifact root")
    p = read(parent_path)
    if p != build(p["config"]) or p["scope"] != "development":
        raise ValueError("invalid development parent plan")
    base = p["config"]
    if base["condition"] != {"H": 16, "K": 4, "L": 2, "B": 4, "L_f": 2, "M": 8}:
        raise ValueError("policy axes require the prespecified H16/K4/B4/M8 parent")
    if spec["task"] not in base["tasks"] or spec["seed"] not in base["seeds"]:
        raise ValueError("policy axis task and seed missing from parent")
    parent = dict(
        path=str(parent_path.relative_to(root)),
        sha256=file_hash(parent_path),
        config_hash=p["config_hash"],
    )
    suite_id = digest([spec, parent])[:12]
    directory = root / "manifests" / ("policy-axes-" + suite_id)
    configs = directory / "configs"
    configs.mkdir(parents=True, exist_ok=True)
    entries = []
    for axis in spec["axes"]:
        name = axis["name"]
        cfg = copy.deepcopy(base)
        cfg.update(
            profile="policy-axis-" + name,
            tasks=[spec["task"]],
            seeds=[spec["seed"]],
            axis_name=name,
            policy_axis_parent=parent,
            budget_basis=spec["budget_basis"],
            caps=spec["per_plan_caps"],
            estimated_hours=spec["estimated_gpu_hours_per_axis"],
        )
        cfg["condition"].update(axis.get("condition", {}))
        cfg["evaluation_M"] = [cfg["condition"]["M"]]
        if "controls" in axis:
            cfg["policy_controls"] = axis["controls"]
            cfg["estimated_hours"] = spec["estimated_gpu_hours_per_control"] * len(axis["controls"])
        config_path = configs / (name + ".yaml")
        serialized = yaml.safe_dump(cfg, sort_keys=False)
        if config_path.exists() and config_path.read_text() != serialized:
            raise ValueError("immutable policy axis config conflict")
        config_path.write_text(serialized)
        plan_path, plan = make_plan(config_path, root)
        entries.append(
            dict(
                name=name,
                path=str(plan_path.relative_to(root)),
                config=str(config_path.relative_to(root)),
                sha256=file_hash(plan_path),
                jobs=len(plan["jobs"]),
                status="planned",
                estimated=plan["estimated"],
                over_budget=plan["over_budget"],
                reused_stage_names=sorted(inherited_names(cfg)),
            )
        )
    estimates = {
        k: (1 if k == "max_concurrent_jobs" else sum(x["estimated"][k] for x in entries))
        for k in spec["suite_caps"]
    }
    flags = [k for k, v in estimates.items() if v > spec["suite_caps"][k]] + [
        e["name"] for e in entries if e["over_budget"]
    ]
    suite = dict(
        scope="development",
        parent_plan=parent,
        seed=spec["seed"],
        task=spec["task"],
        entries=entries,
        estimated=estimates,
        caps=spec["suite_caps"],
        over_budget=flags,
        budget_basis=spec["budget_basis"],
        concurrency="sequential child plans on one accelerator",
    )
    path = directory / "suite.json"
    write_json(path, suite)
    if flags:
        raise ValueError(
            f"one-factor suite exceeds budget: {flags}; revise explicit caps or configurations"
        )
    return path, suite


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/experiments/policy_axes.yaml"))
    parser.add_argument("--root", type=Path, default=Path("artifacts"))
    parser.add_argument("--parent-plan", type=Path)
    parser.add_argument(
        "--dry-run", action="store_true", help="planning always leaves jobs unexecuted"
    )
    a = parser.parse_args()
    path, suite = make_suite(a.config, a.root, a.parent_plan)
    print(path)
    for e in suite["entries"]:
        print(e["name"], e["path"], e["jobs"], "jobs", e["estimated"])
    print("Suite budget", suite["estimated"])


if __name__ == "__main__":
    main()
