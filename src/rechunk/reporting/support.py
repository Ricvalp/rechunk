"""Physical exposure to the frozen support rule and interpretable residual limits."""

import math

import numpy as np

from rechunk.artifacts import read, write_json
from .gallery import read_verified


def support_report(run):
    tasks = {}
    for j in run.jobs.values():
        if j["kind"] != "audit" or run.record(j["id"])["status"] != "completed":
            continue
        prefix = j["id"].rsplit("/", 1)[0]
        c = read(run.root / "calibration" / run.run_id / prefix / "teacher_calibration.json")
        limit = c["support_max"]
        ip = run.output(j["id"], "cases")
        rows = [read_verified(ip, rec) for rec in read(ip)]
        distributions = {}
        for name in sorted({name for row in rows for name in row.get("local", {})}):
            measured = [
                (row["episode_id"], row["local"][name])
                for row in rows
                if name in row.get("local", {})
            ]
            measured = [
                (eid, r)
                for eid, r in measured
                if r.get("support_actual") and len(r["support_actual"]["kth"])
            ]
            counts = {}
            for key in ["support_predicted", "support_actual"]:
                values = [
                    (eid, max(r[key]["kth"]))
                    for eid, r in measured
                    if r.get(key) and len(r[key]["kth"])
                ]
                counts[key] = dict(
                    trajectories=len(values),
                    episodes=len({e for e, _ in values}),
                    exceedances=sum(x > limit for _, x in values),
                    median_peak=np.median([x for _, x in values]) if values else None,
                )
            distributions[name] = counts
        cfg = c["config"]
        d = 6 if j["task"] == "pusht" else 4
        h = d * cfg["L"] + 2 * (cfg["L"] - 1)

        def single_coordinate(threshold, count):
            scale = threshold * np.sqrt(count)
            return dict(
                pos_or_state=np.asarray(c["native_scales"]["obs_std"]) * scale,
                one_angle_pair_degrees=(
                    math.degrees(2 * math.asin(min(1, scale / 2))) if d == 6 else None
                ),
            )

        tasks[prefix] = dict(
            support_max=limit,
            distributions=distributions,
            h=h,
            one_coordinate_only_terminal=single_coordinate(cfg["terminal_rms_max"], h),
            one_coordinate_at_one_follow_step=single_coordinate(
                cfg["follow_rms_max"], d * cfg["L_f"]
            ),
            interpretation="Largest single-coordinate deviation if all remaining normalized residuals vanish. Limits on the full RMS vector apply jointly. Angle uses a unit-circle chord.",
        )
    return write_json(run.root / "reports" / run.run_id / "physical-support.json", tasks)
