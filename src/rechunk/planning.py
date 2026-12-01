"""Generate an explicit dependency graph and refuse over-budget launches."""

from copy import deepcopy
from pathlib import Path

import yaml

from .artifacts import digest, read, write_json

METRICS = {
    "integrity": "content hashes, branching and schema",
    "wm": "validation forecast loss and wall time",
    "recorded": "native errors by horizon, source episode and phase",
    "policy": "training loss, original/synthetic presentations, cache provenance, duration",
    "proposals": "fixed anchor IDs and generated chunk hashes",
    "labels": "overlapping rejections and signed margins",
    "audit": "paired actual vs predicted gain and error vs joint support",
    "evaluate": "success, score, exposure, recovery, latency",
    "report": "case index, linked media and tables",
}


def validate(c):
    d = c["condition"]
    if not (1 <= d["B"] <= d["H"] and 1 <= d["K"] < d["H"]) or d["L"] < 1 or d["L_f"] < 0 or d["M"] < 1:
        raise ValueError("require 1 <= B <= H and 1 <= K < H, L >= 1, L_f >= 0 and M >= 1")
    if len(set(c["tasks"])) != len(c["tasks"]) or len(set(c["seeds"])) != len(c["seeds"]):
        raise ValueError("repeated task or seed")
    controls = c.get("policy_controls", [])
    names = {row["name"] for row in controls}
    reserved = {
        "F",
        "R",
        "F+C",
        "R+C",
        "warm",
        "DP",
        "integrity",
        "proposals",
        "labels",
        "audit",
        "evaluate",
        "report",
    }
    if len(names) != len(controls) or names & reserved:
        raise ValueError("duplicate or reserved policy control name")
    for row in controls:
        if (
            set(row) != {"name", "method", "synthetic_fraction"}
            or row["method"] not in ("R+E", "F+C", "R+C")
            or not 0 < row["synthetic_fraction"] < 1
            or not row["name"].replace("+", "").replace("-", "").isalnum()
        ):
            raise ValueError("invalid optional policy control")
    for k in ["audit_cases", "production_cases", "rollout_cases", "episode_steps"]:
        if c[k] <= 0:
            raise ValueError(f"invalid {k}")


def build(config):
    c = deepcopy(config)
    validate(c)
    jobs = []
    for task in c["tasks"]:
        for seed in c["seeds"]:
            prefix = f"{task}/s{seed}/"

            def add(name, kind, deps=(), **settings):
                jobs.append(
                    dict(
                        id=prefix + name,
                        task=task,
                        seed=seed,
                        kind=kind,
                        settings=settings,
                        dependencies=[prefix + d for d in deps],
                        metric=METRICS[kind],
                        status="planned",
                    )
                )

            add("integrity", "integrity")
            families = [
                f for f in c["world"]["families"] if task == "pusht" or f not in ("lewm", "dino")
            ]
            for family in families:
                add("wm-" + family, "wm", ["integrity"], family=family)
                add("recorded-" + family, "recorded", ["wm-" + family], family=family)
            add("recorded-reference", "recorded", ["integrity"], family="reference")
            add("warm", "policy", ["integrity"], method="W0")
            for m in ["F", "R", "DP"]:
                add(m, "policy", ["integrity"] if m == "DP" else ["warm"], method=m)
            add("proposals", "proposals", ["R"])
            central = c.get("central", "state")
            if central not in families:
                raise ValueError("missing central world model")
            wm = ["wm-" + central]
            if "ensemble" in families and central != "ensemble":
                wm += ["wm-ensemble"]
            add("labels", "labels", ["proposals", *wm])
            add("audit", "audit", ["proposals", "F", "R", "labels", *wm])
            for m in ["F+C", "R+C"]:
                add(m, "policy", ["warm", "labels"], method=m)
            controls = c.get("policy_controls", [])
            for control in controls:
                add(
                    control["name"],
                    "policy",
                    ["warm", "labels"],
                    method=control["method"],
                    synthetic_fraction=control["synthetic_fraction"],
                )
            add(
                "evaluate",
                "evaluate",
                ["F", "R", "DP", "F+C", "R+C", "audit", *[x["name"] for x in controls]],
            )
            add(
                "report",
                "report",
                ["evaluate", "audit", *["recorded-" + f for f in [*families, "reference"]]],
            )
    # Conservative upper bound includes full prefix reconstruction for every independent replay.
    native = 0
    for task in c["tasks"]:
        T = min(c["episode_steps"], 100 if task != "pusht" else 300)
        native += len(c["seeds"]) * (
            c["rollout_cases"] * 2 * 5 * len(c["evaluation_M"]) * T
            + c["audit_cases"]
            * ((24 * T) + 34 * (sum(c["condition"][k] for k in ("K", "B", "L_f"))))
            + 10 * T
        )
    counts = dict(
        training_runs=sum(
            (5 if j["settings"].get("family") == "ensemble" else 1)
            for j in jobs
            if j["kind"] in ("wm", "policy")
        ),
        teacher_configurations=len(c["tasks"]),
        simulator_steps=native,
        gpu_hours=c["estimated_hours"],
        max_concurrent_jobs=1,
    )
    if c.get("policy_controls"):
        extra = len(c["policy_controls"])
        for task in c["tasks"]:
            T = min(c["episode_steps"], 100 if task != "pusht" else 300)
            per_student = c["rollout_cases"] * 2 * len(c["evaluation_M"]) * T + c[
                "audit_cases"
            ] * 2 * (T + sum(c["condition"][k] for k in ("K", "B", "L_f")))
            counts["simulator_steps"] += len(c["seeds"]) * extra * per_student
    if "policy_axis_parent" in c:
        from .policies.pilot_axes import inherited_names

        inherited = inherited_names(c)
        counts["training_runs"] = sum(
            1 for j in jobs if j["kind"] == "policy" and j["id"].rsplit("/", 1)[-1] not in inherited
        )
        if c["axis_name"] in ("unchanged-target", "mixture"):
            counts["teacher_configurations"] = 0
            # Original teacher, eval cases, flow weights and audits come from the named parent shard.
            counts["simulator_steps"] = sum(
                len(c["seeds"])
                * len(c["policy_controls"])
                * (
                    c["rollout_cases"]
                    * 2
                    * len(c["evaluation_M"])
                    * min(c["episode_steps"], 100 if t != "pusht" else 300)
                    + c["audit_cases"]
                    * 2
                    * (
                        min(c["episode_steps"], 100 if t != "pusht" else 300)
                        + sum(c["condition"][k] for k in ("K", "B", "L_f"))
                    )
                )
                for t in c["tasks"]
            )
    violations = [k for k, v in counts.items() if v > c["caps"][k]]
    return dict(
        schema=1,
        config=c,
        config_hash=digest(c),
        jobs=jobs,
        estimated=counts,
        over_budget=violations,
        scope="final" if c["profile"] == "confirmation" else "development",
        primary_contrast="R+C minus F+C; nominal H16/K4/M8",
        seed_interpretation="refit entire pipeline within each seed",
    )


def make_plan(config_file, root):
    config = yaml.safe_load(Path(config_file).read_text())
    p = build(config)
    path = Path(root) / "manifests" / f"{config['profile']}-{p['config_hash'][:12]}" / "plan.json"
    if path.exists() and read(path) != p:
        raise ValueError("immutable manifest conflict")
    if not path.exists():
        write_json(path, p)
    # Freeze the actual reset IDs, perturbation directions and paired RNG streams.
    # The schedule contains no measurements; it may be written before fitting.
    import numpy as np

    conditions = []
    for i in range(config["rollout_cases"]):
        sid = config["evaluation_seed_base"] + i
        theta = np.random.default_rng([sid, 974]).uniform(0, 2 * np.pi)
        conditions.append(
            dict(
                reset_seed=sid,
                pulse_direction=[float(np.cos(theta)), float(np.sin(theta))],
                policy_rng_by_training_seed={
                    str(seed): [sid, seed, 872] for seed in config["seeds"]
                },
            )
        )
    schedule = dict(
        config_hash=p["config_hash"],
        scope=p["scope"],
        dt_seconds=0.1,
        pulse_commands=4,
        magnitudes={"pusht": [0, 10], "toy": [0, 0.25]},
        rollouts=conditions,
        recorded_forecast_case_seed=9382,
        audit_case_seed=(20261121 if p["scope"] == "final" else "1301 + pipeline seed"),
    )
    sidecar = path.parent / "conditions.json"
    if sidecar.exists() and read(sidecar) != schedule:
        raise ValueError("fixed condition schedule conflict")
    if not sidecar.exists():
        write_json(sidecar, schedule)
    return path, p
