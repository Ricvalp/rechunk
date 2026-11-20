"""Native task consequences of interventions on the fixed teacher audit cohort."""

from collections import Counter, defaultdict

import numpy as np

from rechunk.artifacts import read, write_json
from .gallery import read_verified


def _group_values(records):
    result = {}
    for key, group in records.items():
        deltas = [r["native_difference"] for r in group if r["native_difference"] is not None]
        result[key] = dict(
            cases=len(group),
            comparable_native_endpoints=len(deltas),
            median_difference=float(np.median(deltas)) if deltas else None,
            improved_native_metric=sum(v > 1e-12 for v in deltas),
            unchanged_native_metric=sum(abs(v) <= 1e-12 for v in deltas),
            corrected_terminations=dict(Counter(str(r["corrected_termination"]) for r in group)),
        )
    return result


def native_audits(run):
    data = {}
    for j in run.jobs.values():
        if j["kind"] != "audit" or run.record(j["id"])["status"] != "completed":
            continue
        task = j["task"]
        ip = run.output(j["id"], "cases")
        records = []
        by_group = defaultdict(list)
        for entry in read(ip):
            case = read_verified(ip, entry)
            group = {}
            for name, branch in case.get("branches", {}).items():
                x = np.asarray(branch["native"])
                infos = branch["infos"]
                if not len(x):
                    continue
                at_horizon = branch["executed_steps"] == branch["planned_steps"]
                group[name] = dict(
                    executed=branch["executed_steps"],
                    planned=branch["planned_steps"],
                    termination=branch["termination"],
                    complete=at_horizon,
                    measured_G=branch["metrics"]["G"] if branch["metrics"] else None,
                    terminal_overlap=infos[-1]["coverage"]
                    if task == "pusht" and at_horizon
                    else None,
                    terminal_goal_distance=float(np.linalg.norm(x[-1, :2] - [1.1, 0]))
                    if task != "pusht" and at_horizon
                    else None,
                    minimum_swept_clearance=min(i["clearance"] for i in infos)
                    if task != "pusht"
                    else None,
                )
            diff = None
            if all(group.get(n, {}).get("complete") for n in ["corrected", "unchanged"]):
                native = "terminal_overlap" if task == "pusht" else "terminal_goal_distance"
                diff = (group["corrected"][native] - group["unchanged"][native]) * (
                    1 if task == "pusht" else -1
                )
            row = dict(
                id=case["id"],
                status=case["status"],
                episode_id=case.get("episode_id"),
                accepted=case.get("candidate", {}).get("accepted"),
                phase=case.get("phase"),
                branches=group,
                native_difference=diff,
                delta_G=case.get("delta_actual"),
                corrected_termination=group.get("corrected", {}).get("termination"),
            )
            records.append(row)
            by_group[str(row["accepted"])].append(row)
        data[j["id"]] = dict(
            native_difference_definition="corrected minus unchanged overlap"
            if task == "pusht"
            else "unchanged minus corrected distance to goal",
            decision=_group_values(by_group),
            cases=records,
        )
    return write_json(run.root / "reports" / run.run_id / "physical-task-metrics.json", data)
