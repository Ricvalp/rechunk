"""Read-only analysis of goal dwell, unpadded target coverage and decision-history support."""

import argparse
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial import cKDTree

from rechunk.artifacts import file_hash, read, write_json
from rechunk.data import Dataset, history
from rechunk.runner import Run

GOAL = np.array([1.1, 0.0])
METHODS = ("F", "R", "F+C", "R+C", "DP")


def goal_metrics(states):
    d = np.linalg.norm(states[:, :2] - GOAL, axis=1)
    v = np.linalg.norm(states[:, 2:], axis=1)
    return d, v


def expert_coverage(ds, cfg):
    H, K, L = [cfg[k] for k in ("H", "K", "L")]
    groups = {
        k: dict(count=0, within_20cm=0, within_goal_disk=0, qualified=0)
        for k in (
            "all_rows",
            "all_decisions",
            "policy_input",
            "omitted_decisions",
            "executed_reference_prefix",
            "target_tail",
        )
    }
    features = []
    owners = []
    last_tail = []
    full_features = []
    full_owners = []

    def add(key, d, v):
        cell = groups[key]
        cell["count"] += len(d)
        cell["within_20cm"] += int((d <= 0.20).sum())
        cell["within_goal_disk"] += int((d <= 0.08).sum())
        cell["qualified"] += int(((d <= 0.08) & (v <= 0.10)).sum())

    for eid in ds.split["train"]:
        ds.require_train(eid)
        e = ds.episode(eid)
        d, v = goal_metrics(e.obs)
        add("all_rows", d, v)
        decisions = np.arange(0, len(d), K)
        eligible = decisions[decisions + H <= len(d)]
        omit = decisions[decisions + H > len(d)]
        add("all_decisions", d[decisions], v[decisions])
        add("policy_input", d[eligible], v[eligible])
        add("omitted_decisions", d[omit], v[omit])
        # Count target positions with multiplicity across overlapping chunks.
        for t in eligible:
            add("executed_reference_prefix", d[t : t + K], v[t : t + K])
            add("target_tail", d[t + K : t + H], v[t + K : t + H])
        last_tail.append(
            {
                "episode_id": eid,
                "length": len(d),
                "last_complete_anchor": int(eligible[-1]),
                "last_anchor_distance": float(d[eligible[-1]]),
                "last_anchor_speed": float(v[eligible[-1]]),
                "omitted_native_anchor_clocks": len(d) - 1 - int(eligible[-1]),
            }
        )
        for t in decisions[decisions >= L - 1]:
            h = history(e, t, L, ds.norm)[0]
            full_features.append(h)
            full_owners.append(eid)
            if t + H <= len(d):
                features.append(h)
                owners.append(eid)

    def index(rows, ids):
        x = np.stack(rows)
        owner = np.asarray(ids)
        tree = cKDTree(x)
        normalizer = np.sqrt(x.shape[1])
        # Queries for each full episode use a tree excluding that episode.
        held = []
        for i in ds.split["train"]:
            other = cKDTree(x[owner != i])
            held.extend(other.query(x[owner == i], k=[5])[0][:, 0] / normalizer)
        threshold = float(np.quantile(held, 0.95))
        return tree, normalizer, threshold

    valid = index(features, owners)
    full = index(full_features, full_owners)
    return (
        {
            "counts": groups,
            "per_episode_tail": last_tail,
            "train_5nn_LOEO_p95_eligible": valid[2],
            "train_5nn_LOEO_p95_all_decisions": full[2],
            "history_dimensions": int(valid[0].m),
            "eligible_tree_size": valid[0].n,
            "all_decisions_tree_size": full[0].n,
        },
        valid,
        full,
    )


def stopping(ds, roll, cfg, valid, full):
    states = np.asarray(roll["observations"])
    commands = np.asarray(roll["issued"])
    d, v = goal_metrics(states[1:])
    inside = d <= 0.08
    qualifies = inside & (v <= 0.10)
    best = stretch = 0
    for b in qualifies:
        stretch = stretch + 1 if b else 0
        best = max(best, stretch)
    episodes = SimpleNamespace(obs=states, actions=commands)
    ts = [int(c["t"]) for c in roll["calls"] if c["t"] >= cfg["L"] - 1]
    h = np.stack([history(episodes, t, cfg["L"], ds.norm)[0] for t in ts])
    nearest = {}
    for name, (tree, scale, tolerance) in (("eligible", valid), ("all_expert_decisions", full)):
        nn = tree.query(h, k=[5])[0].ravel() / scale
        nearest[name] = {
            "ticks": ts,
            "k5": nn,
            "first3_median": float(np.median(nn[:3])),
            "last5_median": float(np.median(nn[-5:])),
            "last5_outside_p95": int((nn[-5:] > tolerance).sum()),
            "last5_count": min(5, len(nn)),
            "LOEO_p95": tolerance,
        }
    fate = (
        "success"
        if roll["success"]
        else "never_entered_goal_disk"
        if not inside.any()
        else "entered_but_never_slow_enough"
        if not qualifies.any()
        else "qualified_for_fewer_than_five_consecutive_ticks"
    )
    return {
        "seed": roll["seed"],
        "method": roll["method"],
        "native_steps": roll["native_steps"],
        "termination": roll["termination"],
        "success": roll["success"],
        "dwell_outcome": fate,
        "minimum_distance": float(d.min()),
        "speed_at_closest": float(v[d.argmin()]),
        "closest_tick": int(d.argmin() + 1),
        "in_disk_ticks": int(inside.sum()),
        "qualified_ticks": int(qualifies.sum()),
        "max_qualified_dwell": best,
        "final_distance": float(d[-1]),
        "final_speed": float(v[-1]),
        "final_obs": states[-1].tolist(),
        "slow_outside_at_end": bool(v[-1] <= 0.10 and d[-1] > 0.08),
        "route_switches": roll["route_switches"],
        "support": nearest,
    }


def summarize(rows):
    return {
        "rollouts": len(rows),
        "success": sum(r["success"] for r in rows),
        "terminations": dict(Counter(r["termination"] for r in rows)),
        "dwell_outcomes": dict(Counter(r["dwell_outcome"] for r in rows)),
        "entered_goal_disk": sum(r["in_disk_ticks"] > 0 for r in rows),
        "any_qualified": sum(r["qualified_ticks"] > 0 for r in rows),
        "route_switches": sum(r["route_switches"] for r in rows),
        "slow_outside_at_end": sum(r["slow_outside_at_end"] for r in rows),
        **{
            f"median_{k}": float(np.median([r[k] for r in rows]))
            for k in (
                "minimum_distance",
                "speed_at_closest",
                "max_qualified_dwell",
                "final_distance",
                "final_speed",
            )
        },
        **{
            f"{name}_{term}": float(np.median([r["support"][name][term] for r in rows]))
            for name in ("eligible", "all_expert_decisions")
            for term in ("first3_median", "last5_median")
        },
        **{
            f"{name}_last5_outside_fraction": sum(
                r["support"][name]["last5_outside_p95"] for r in rows
            )
            / sum(r["support"][name]["last5_count"] for r in rows)
            for name in ("eligible", "all_expert_decisions")
        },
    }


def run(planpath):
    run = Run(planpath)
    if run.final:
        raise ValueError("this explanatory analysis uses development rollouts only")
    cfg = run.c["condition"]
    out = run.root / "development_diagnostics" / run.run_id / "toy-stopping"
    result = {
        "parent": run.run_id,
        "settings": cfg,
        "scope": "development nominal rollouts at native training M",
        "simulator_steps_added": 0,
        "training_runs": 0,
        "tasks": {},
    }
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), constrained_layout=True)
    for col, task in enumerate(("single_route", "two_routes")):
        ds = Dataset.open(run.root, task, run.c.get("train_limit"))
        cov, valid, full = expert_coverage(ds, cfg)
        rows = []
        refs = {}
        for seed in run.c["seeds"]:
            pre = f"{task}/s{seed}/"
            index = run.output(pre + "evaluate", "rollouts")
            ref = run.output(pre + "labels", "labels")
            m = read(ref)
            path = ref.parent / m["examples"]
            if file_hash(path) != m["sha256"]:
                raise ValueError("modified accepted examples")
            import json

            synthetic = [json.loads(s) for s in path.read_text().splitlines() if s]
            latest = np.array(
                [
                    ds.norm.decode_obs(np.asarray(c["history"])[(cfg["L"] - 1) * 4 : cfg["L"] * 4])
                    for c in synthetic
                ]
            )
            d, v = goal_metrics(latest) if len(latest) else (np.array([]), np.array([]))
            refs[seed] = {
                "index_sha256": file_hash(index),
                "label_sha256": file_hash(ref),
                "distinct_accepted": len(d),
                "synthetic_within_goal_disk": int((d <= 0.08).sum()),
                "synthetic_within_20cm": int((d <= 0.20).sum()),
            }
            for item in read(index):
                if (
                    item["status"] != "completed"
                    or item["M"] != cfg["M"]
                    or item["disturbance"] != 0
                    or item["method"] not in METHODS
                ):
                    continue
                file = index.parent / item["file"]
                if file_hash(file) != item["sha256"]:
                    raise ValueError("changed rollout")
                r = stopping(ds, read(file), cfg, valid, full)
                r.update(
                    parent_file=str(file.relative_to(run.root)),
                    sha256=item["sha256"],
                    pipeline_seed=seed,
                )
                rows.append(r)
        summary = {
            m: summarize([r for r in rows if r["method"] == m])
            for m in METHODS
            if any(r["method"] == m for r in rows)
        }
        result["tasks"][task] = {
            "dataset": ds.dataset_hash,
            "split": ds.split_hash,
            "normalizer": ds.norm_hash,
            "expert": cov,
            "parents": refs,
            "summary": summary,
            "rollouts": rows,
        }
        ax = axes[0, col]
        for method, marker in (("F", "o"), ("R", "v"), ("F+C", "^"), ("R+C", "s"), ("DP", "+")):
            r = [r for r in rows if r["method"] == method]
            xy = np.array([r["final_obs"][:2] for r in r])
            if len(xy):
                ax.scatter(xy[:, 0], xy[:, 1], label=method, marker=marker, s=24, alpha=0.8)
        ax.add_patch(plt.Circle(GOAL, 0.08, color="#77a476", alpha=0.2))
        ax.set_aspect("equal", adjustable="datalim")
        ax.set(title=task + " · terminal positions", xlabel="x, m", ylabel="y, m")
        ax.legend(fontsize=8, ncol=3)
        ax = axes[1, col]
        x = np.arange(len(summary))
        ax.bar(
            x - 0.18, [a["eligible_first3_median"] for a in summary.values()], 0.36, label="early"
        )
        ax.bar(x + 0.18, [a["eligible_last5_median"] for a in summary.values()], 0.36, label="late")
        ax.axhline(valid[2], color="#933e44", ls="--", label="training LOEO P95")
        ax.set_xticks(x, list(summary))
        ax.legend(fontsize=8)
        ax.set(
            title="Distance to eligible training histories",
            ylabel="Dimension-normalized k=5 distance",
        )
    write_json(out / "stopping.json", result)
    fig.savefig(out / "stopping.png", dpi=160)
    fig.savefig(out / "stopping.pdf")
    plt.close(fig)
    return out / "stopping.json"


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--plan", type=Path, required=True)
    args = p.parse_args()
    print(run(args.plan))
