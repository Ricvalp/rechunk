"""Portable geometric-study reports assembled only from saved numerical records."""

import csv
import html
import json
import os
import tempfile
from collections import defaultdict
from html.parser import HTMLParser
from pathlib import Path
from statistics import mean

import imageio_ffmpeg
import numpy as np
from PIL import Image

from rechunk.artifacts import digest, file_hash, read, write_json

from . import report_figures as fig
from .report_media import case_movie


def _csv(path, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="", encoding="utf-8") as handle:
        w = csv.DictWriter(handle, fieldnames=fields)
        w.writeheader()
        for row in rows:
            w.writerow(
                {
                    k: json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v
                    for k, v in row.items()
                }
            )


def _mean(values):
    vals = [v for v in values if fig.finite(v)]
    return mean(vals) if vals else None


def _rollout_tables(rows):
    by = defaultdict(list)
    pairs = defaultdict(list)
    full_exposure_pairs = defaultdict(list)
    stratified = defaultdict(list)
    demos = {(r["seed"], r["family"], r["case_id"]): r for r in rows if r["condition"] == "demo"}
    for r in rows:
        mode = "nominal" if r["mode"] == "closed_loop" and r["bias"] == 0 else r["mode"]
        if mode == "nominal" and not r.get("nominal_primary", True):
            continue
        key = (r["seed"], r["family"], r["model_kind"], r["condition"], mode)
        if mode == "nominal":
            hold = r.get("nominal_hold") or {}
            r = {
                **r,
                **hold,
                "success": r.get("nominal_success", r["success"]),
                "score": r.get("nominal_score", r.get("score")),
                "censored": hold.get("recovery_steps", r.get("recovery_steps")) is None,
            }
        by[key].append(r)
        stratified[(*key, r.get("scheduled_phase"), r["bias"], r.get("exposure"))].append(r)
        demo = demos.get((r["seed"], r["family"], r["case_id"]))
        if demo and r["success"] is not None and demo["success"] is not None:
            delta = int(r["success"]) - int(
                demo.get("nominal_success", demo["success"])
                if mode == "nominal"
                else demo["success"]
            )
            pairs[key].append(delta)
            if r.get("exposure") == demo.get("exposure") == "full":
                full_exposure_pairs[key].append(delta)

    def stats(rr):
        return dict(
            cases=len(rr),
            available=sum(r.get("physical_available", False) for r in rr),
            successes=sum(r["success"] is True for r in rr),
            success_rate=_mean(r["success"] for r in rr),
            mean_task_score=_mean(r.get("score") for r in rr),
            maximum_deviation_mean=_mean(r.get("max_deviation") for r in rr),
            exposed=sum(r.get("exposure") == "full" for r in rr),
            censored=sum(bool(r.get("censored", True)) for r in rr),
            mean_recovery_steps_observed=_mean(
                r.get("recovery_steps") for r in rr if r.get("exposure") == "full"
            ),
            full_exposure_success_rate=_mean(
                r["success"] for r in rr if r.get("exposure") == "full"
            ),
            mean_policy_call_latency_ms=_mean(r.get("latency_ms") for r in rr),
            total_inference_network_evaluations=sum(
                r.get("inference_evaluations", 0) or 0 for r in rr
            ),
        )

    cols = ("seed", "family", "model_kind", "condition", "mode")
    summaries = [
        {
            **dict(zip(cols, k, strict=True)),
            **stats(v),
            "paired_vs_demo_count": len(pairs[k]),
            "paired_success_delta": _mean(pairs[k]),
            "paired_full_exposure_count": len(full_exposure_pairs[k]),
            "paired_full_exposure_delta": _mean(full_exposure_pairs[k]),
        }
        for k, v in by.items()
    ]
    strata = [
        {**dict(zip((*cols, "scheduled_phase", "bias", "exposure"), k, strict=True)), **stats(v)}
        for k, v in stratified.items()
    ]
    return summaries, strata


def _seed_uncertainty(performance, conditions, planned_seeds):
    """Equal-weight seed means; paired differences are formed on shared case IDs within seed."""
    from scipy.stats import t as student_t

    keys = ("family", "model_kind", "condition")
    cells = sorted({tuple(row[k] for k in keys) for row in [*performance, *conditions]})
    completed = defaultdict(set)
    for row in conditions:
        if row.get("status") == "completed":
            completed[tuple(row[k] for k in keys)].add(row["seed"])
    per_seed = {}
    for row in performance:
        cell = tuple(row[k] for k in keys)
        k = (cell, row["mode"], row["seed"])
        if k in per_seed or row["seed"] not in planned_seeds:
            raise ValueError("ambiguous or unplanned training seed for an evaluation estimate")
        per_seed[k] = row
        completed[cell].add(row["seed"])
    output = []
    for cell in cells:
        for mode in ("nominal", "matched", "closed_loop"):
            metrics = ["success_rate", "mean_task_score"]
            if cell[-1] != "demo":
                metrics.append("paired_success_delta")
            if mode != "nominal":
                metrics += ["full_exposure_success_rate", "mean_recovery_steps_observed"]
                if cell[-1] != "demo":
                    metrics.append("paired_full_exposure_delta")
            for metric in metrics:
                vals = {s: per_seed.get((cell, mode, s), {}).get(metric) for s in planned_seeds}
                vals = {s: float(v) for s, v in vals.items() if fig.finite(v)}
                n = len(vals)
                estimate = mean(vals.values()) if n else None
                se = float(np.std(list(vals.values()), ddof=1) / np.sqrt(n)) if n >= 2 else None
                half = float(student_t.ppf(0.975, n - 1)) * se if se is not None else None
                output.append(
                    {
                        **dict(zip(keys, cell, strict=True)),
                        "mode": mode,
                        "metric": metric,
                        "n_planned": len(planned_seeds),
                        "n_trained": len(completed[cell]),
                        "n_observed": n,
                        "planned_seeds": list(planned_seeds),
                        "observed_seeds": list(vals),
                        "seed_estimates": vals,
                        "mean": estimate,
                        "se": se,
                        "ci95_low": estimate - half if half is not None else None,
                        "ci95_high": estimate + half if half is not None else None,
                    }
                )
    return output


def _collect(run, out, plan, selected_b):
    numbers = out / "numbers"
    numbers.mkdir()
    config = plan["config"]
    rows, panels, conditions, rollouts, physical, audit_rows, forecasts = [], [], [], [], [], [], {}
    examples = {}
    cases = defaultdict(list)
    audit_sources = {}
    traces = {}
    write_json(numbers / "protocol.json", config)
    for seed in config["seeds"]:
        base = run / "seeds" / str(seed)
        fit = base / "fit/index.json"
        if fit.exists():
            for record in read(fit).get("models", []):
                path = run / record["diagnostics"]
                diagnostics = read(path)
                forecasts[(record["model_kind"], seed)] = diagnostics["forecasts"]
                write_json(
                    numbers / f"model-{seed}-{record['model_kind']}.json",
                    {
                        "diagnostics": diagnostics,
                        "fit": read((run / record["path"]).parent / "manifest.json"),
                    },
                )
        for stage, where in (
            ("screen", base / "screen"),
            ("labels", base / "labels"),
            ("heldout_teachers", base / "evaluate/heldout_teachers"),
        ):
            idx = where / "index.json"
            if not idx.exists():
                continue
            index = read(idx)
            panels.extend({**r, "stage": stage, "seed": seed} for r in index.get("panels", []))
            for path in index.get("attempt_files", []):
                a = read(run / path)
                sol = a.get("solver") or {}
                w = sol.get("work", {})
                row = dict(
                    seed=seed,
                    stage=stage,
                    kind=a["model_kind"],
                    family=a["family"],
                    method=a["method"],
                    B=a["B"],
                    radius=a["edit_radius"],
                    sigma=a.get("ccil_sigma"),
                    id=a["id"],
                    source_window_id=a["source_window_id"],
                    episode_id=a["episode_id"],
                    t=a["t"],
                    accepted=a["accepted"],
                    reason=a["primary_reason"],
                    flags=a["reasons"],
                    reliable=a.get("native_reliable"),
                    deviation=a.get("query_deviation"),
                    accepted_set_endpoint_rms=a.get("predicted_recorded_endpoint_rms"),
                    follow_rms=a.get("predicted_recorded_follow_rms"),
                    expert_replay_rms=(a.get("expert_replay") or {}).get("endpoint_rms"),
                    solver_status=sol.get("status"),
                    solver_residual=sol.get("residual_inf"),
                    attempt_seconds=a.get("attempt_wall_seconds"),
                    attempt_transitions=a.get("attempt_model_transitions"),
                    solver_seconds=w.get("wall_seconds"),
                    solver_transitions=w.get("model_transitions"),
                    seconds=(
                        a["attempt_wall_seconds"]
                        + (sol.get("initialization_work") or {}).get("wall_seconds", 0)
                        if "attempt_wall_seconds" in a
                        else w.get("wall_seconds")
                    ),
                    transitions=(
                        a["attempt_model_transitions"]
                        + (sol.get("initialization_work") or {}).get("model_transitions", 0)
                        if "attempt_model_transitions" in a
                        else w.get("model_transitions")
                    ),
                    jacobians=w.get("endpoint_jacobians"),
                    source_jvps=w.get("source_jvps"),
                    endpoint_jvps=w.get("endpoint_jvps"),
                    corrector_iterations=w.get("corrections"),
                    jvps=(w.get("source_jvps", 0) + w.get("endpoint_jvps", 0)) if w else None,
                )
                rows.append(row)
                if (
                    stage == ("heldout_teachers" if config["scope"] == "final" else "screen")
                    and a["family"] == "fm"
                    and a["method"] in ("continuation", "geodesic")
                    and a["edit_radius"] == config["edit_radius"]
                    and a["B"] == selected_b
                ):
                    # A usable trace may be chosen as a numerical diagnostic separately
                    # from the outcome-blind physical video selection.
                    for role in (
                        a["method"] + "-" + ("accepted" if a["accepted"] else "rejected"),
                        a["method"],
                    ):
                        key = (
                            not bool(
                                sol.get("meshes") if a["method"] == "geodesic" else sol.get("trace")
                            ),
                            not a["accepted"],
                            digest([seed, a["source_window_id"], a["model_kind"]]),
                        )
                        if role not in examples or key < examples[role][0]:
                            examples[role] = (key, a)
        p = base / "students/index.json"
        if p.exists():
            for c in read(p).get("conditions", []):
                item = {k: v for k, v in c.items() if k not in ("path", "checkpoint")}
                ckpt = c.get("checkpoint")
                if ckpt:
                    receipt = (run / ckpt).parent / "manifest.json"
                    if receipt.exists():
                        m = read(receipt)
                        item.update(
                            {
                                k: v
                                for k, v in m.items()
                                if k
                                in (
                                    "updates",
                                    "original_presentations",
                                    "synthetic_presentations",
                                    "unique_labels",
                                    "unique_source_episodes",
                                    "original_targets",
                                    "synthetic_targets",
                                    "completed_updates",
                                    "inference_evaluations",
                                    "unique_labels_seen",
                                    "unique_source_episodes_seen",
                                    "training_seconds",
                                )
                            }
                        )
                conditions.append({"seed": seed, **item})
        evaluation = base / "evaluate/evaluation.json"
        if not evaluation.exists():
            continue
        ev = read(evaluation)
        epoch = evaluation.parent
        for r in ev.get("rollouts", []):
            item = {k: v for k, v in r.items() if k != "trace"}
            rollouts.append({**item, "seed": seed})
        for a in ev.get("audits", []):
            baseline = (a.get("branches") or {}).get("unchanged", {})
            info = {k: v for k, v in a.items() if k not in ("trace", "branches")}
            if config["task"] == "pendulum_recovery":
                tr = read(epoch / a["trace"])
                branch = (tr.get("branches") or {}).get("unchanged") or {}
                if branch.get("poses") and branch.get("velocities"):
                    info["query_theta_rad"] = branch["poses"][0][0]
                    info["query_omega_rad_s"] = branch["velocities"][0][0]
                if tr.get("expert") and len(tr["expert"]) > 1:
                    recorded = np.asarray(tr["expert"])[:, 0]
                    info["demonstration_phase_path"] = np.column_stack(
                        (recorded[1:], np.diff(recorded) / 0.1)
                    ).tolist()
                    info["demonstrated_theta"] = tr["expert"][1][0]
                    info["demonstrated_omega"] = (tr["expert"][1][0] - tr["expert"][0][0]) / 0.1
            if config["task"] == "pusht":
                measured = read(epoch / a["trace"])
                branch = (measured.get("branches") or {}).get("unchanged") or {}
                poses = np.asarray(branch.get("poses", []))[: a["B"] + 1]
                contacts = [
                    None if c is None else bool(c) for c in branch.get("contacts", [])[: a["B"] + 1]
                ]
                complete = len(contacts) == a["B"] + 1 and all(v is not None for v in contacts)
                state = (
                    "unavailable"
                    if not complete
                    else "transition"
                    if len(set(contacts)) > 1
                    else "sustained_contact"
                    if contacts[0]
                    else "free"
                )
                rotation = (
                    float(np.rad2deg(np.ptp(np.unwrap(poses[:, 4])))) if len(poses) > 1 else None
                )
                info.update(
                    measured_contact_phase=state,
                    measured_angle_range_deg=rotation,
                    rotated_5deg=rotation >= 5.0 if rotation is not None else None,
                    contact_observations=len(contacts),
                    complete_contact_window=complete,
                    phase_source="measured unchanged branch from q through q+B; rotation threshold 5 degrees",
                )

            audit_rows.append({**info, "seed": seed})
            for name, b in (a.get("branches") or {}).items():
                if b is None:
                    continue
                physical.append(
                    {
                        **info,
                        "seed": seed,
                        "branch": name,
                        "predicted_rms": b.get("predicted_endpoint_rms"),
                        "endpoint_rms": b.get("endpoint_rms"),
                        "follow_rms": b.get("follow_rms"),
                        "unchanged_endpoint_rms": baseline.get("endpoint_rms"),
                        "unchanged_follow_rms": baseline.get("follow_rms"),
                        "native_endpoint": b.get("endpoint_native"),
                        "native_follow": b.get("follow_native"),
                        "absolute_velocity_error": b.get("endpoint_absolute_velocity_error"),
                        "endpoint_coverage": b.get("endpoint_coverage"),
                        "completed_endpoint": b.get("completed_endpoint"),
                        "completed_follow": b.get("completed_follow"),
                    }
                )
            cohort = (seed, a["family"], a["source_window_id"], a["model_kind"])
            audit_sources.setdefault(cohort, []).append((a, epoch / a["trace"]))
            if a.get("showcase"):
                cases[cohort].append((a, epoch / a["trace"]))
    # Keep one prespecified query per family/seed, with all model conditions in
    # separate movies, plus explicitly labeled outcome-selected diagnostics.
    groups = [("preselected", k, v) for k, v in sorted(cases.items())]
    diagnostic_ids = set()
    for status in ("accepted", "rejected"):
        candidates = [
            (k, v)
            for k, v in audit_sources.items()
            if any(
                bool(r.get("accepted")) == (status == "accepted")
                and bool((r.get("branches") or {}).get("teacher"))
                for r, _ in v
            )
        ]
        if candidates:
            distinct = [(k, v) for k, v in candidates if k[2] not in diagnostic_ids]
            k, v = min(distinct or candidates, key=lambda kv: digest(kv[0]))
            diagnostic_ids.add(k[2])
            groups.append(("diagnostic-" + status, k, v))
    media = []
    for role, cohort, src in groups:
        seed, family, sid, kind = cohort
        key = f"{role}-{seed}-{family}-{kind}-{sid}"
        label = role
        if role.startswith("diagnostic-"):
            accepted = role == "diagnostic-accepted"
            methods = sorted(
                {
                    a["method"]
                    for a, _ in src
                    if bool(a.get("accepted")) == accepted
                    and bool((a.get("branches") or {}).get("teacher"))
                }
            )
            label = role + " (" + ", ".join(methods) + ")"
        title = f"{family.upper()} · {kind} · {label} · episode {src[0][0]['episode_id']}"
        trace_rows = []
        for a, path in src:
            tr = read(path)
            tr["solver_status"] = "accepted" if a["accepted"] else ", ".join(a["reasons"])
            trace_rows.append((a["method"], tr))
        case = dict(
            role=role,
            key=key,
            seed=seed,
            family=family,
            model_kind=kind,
            source_window_id=sid,
            traces=trace_rows,
            attempts=[
                {k: v for k, v in a.items() if k not in ("trace", "branches")} for a, _ in src
            ],
        )
        write_json(numbers / (key + ".json"), case)
        movie = case_movie(config["task"], trace_rows, out / "media" / key, title)
        missing = {
            a["method"]: ", ".join(a["reasons"]) or "unavailable branch"
            for a, _ in src
            if not (a.get("branches") or {}).get("teacher")
        }
        media.append(
            dict(
                key=key,
                title=title,
                role=role,
                unexecuted_teachers=missing,
                **(movie or {"frames": 0}),
            )
        )
        if (
            trace_rows
            and movie
            and (not traces or role == "preselected" and "preselected" not in traces)
        ):
            traces["preselected"] = case
    examples = {k: v[1] for k, v in examples.items()}
    for key, case in examples.items():
        write_json(numbers / f"solver-example-{key}.json", case)
    for name, records in (
        ("attempts", rows),
        ("coverage", panels),
        ("student-conditions", conditions),
        ("rollouts", rollouts),
        ("audits", audit_rows),
        ("physical-errors", physical),
    ):
        _csv(numbers / (name + ".csv"), records)
    quality = []
    groups = defaultdict(list)
    for r in audit_rows:
        groups[(r["seed"], r["family"], r["model_kind"], r["B"], r["method"])].append(r)
    accepted_ids = {
        k: {r["source_window_id"] for r in v if r["accepted"]} for k, v in groups.items()
    }
    for k, rr in groups.items():
        comparators = [None] + (
            [m for m in ("direct", "geodesic") if (*k[:-1], m) in groups]
            if k[-1] == "continuation"
            else ["continuation"]
            if k[-1] in ("direct", "geodesic")
            else []
        )
        for comparator in comparators:
            ids = (
                accepted_ids[k]
                if comparator is None
                else accepted_ids[k] & accepted_ids.get((*k[:-1], comparator), set())
            )
            measured = [
                r
                for r in physical
                if r["branch"] == "teacher"
                and (r["seed"], r["family"], r["model_kind"], r["B"], r["method"]) == k
                and r["source_window_id"] in ids
            ]
            quality.append(
                dict(
                    seed=k[0],
                    family=k[1],
                    model_kind=k[2],
                    B=k[3],
                    method=k[4],
                    cohort=comparator or "natural",
                    attempted=len(rr),
                    accepted=len(ids),
                    available=sum(r.get("physical_available", False) for r in rr),
                    endpoint_measured=sum(fig.finite(r["endpoint_rms"]) for r in measured),
                    coverage=len(ids) / len(rr),
                    mean_endpoint_rms=_mean(r["endpoint_rms"] for r in measured),
                    mean_follow_rms=_mean(r["follow_rms"] for r in measured),
                )
            )
    work = []
    pools = defaultdict(list)
    for r in rows:
        pools[
            (
                r["stage"],
                r["seed"],
                r["family"],
                r["kind"],
                r["B"],
                r["radius"],
                r["sigma"],
                r["method"],
            )
        ].append(r)
    for k, rr in pools.items():
        n = sum(r["accepted"] for r in rr)
        total = sum(r["seconds"] or 0 for r in rr)
        work.append(
            {
                **dict(
                    zip(
                        (
                            "stage",
                            "seed",
                            "family",
                            "model_kind",
                            "B",
                            "radius",
                            "ccil_sigma",
                            "method",
                        ),
                        k,
                        strict=True,
                    )
                ),
                "attempts": len(rr),
                "accepted": n,
                "measured_timings": sum(r["seconds"] is not None for r in rr),
                "wall_seconds": total,
                "seconds_per_attempt": total / len(rr),
                "seconds_per_accepted": total / n if n else None,
                **{
                    f + "_total": sum(r[f] or 0 for r in rr)
                    for f in (
                        "transitions",
                        "jacobians",
                        "source_jvps",
                        "endpoint_jvps",
                        "corrector_iterations",
                    )
                },
            }
        )
    _csv(numbers / "coverage-quality-cohorts.csv", quality)
    _csv(numbers / "teacher-compute.csv", work)
    performances, strata = _rollout_tables(rollouts)
    uncertainty = _seed_uncertainty(performances, conditions, config["seeds"])
    _csv(numbers / "across-training-seed-estimates.csv", uncertainty)
    _csv(numbers / "success-by-training-seed.csv", performances)
    _csv(numbers / "disturbance-phase-effects.csv", strata)
    return dict(
        rows=rows,
        panels=panels,
        conditions=conditions,
        rollouts=rollouts,
        physical=physical,
        audits=audit_rows,
        forecasts=forecasts,
        examples=examples,
        media=media,
        phase=traces.get("preselected"),
        performances=performances,
        uncertainty=uncertainty,
        strata=strata,
        quality=quality,
        work=work,
    )


def _table(rows, cols):
    def val(v):
        return "—" if v is None else format(v, ".4g") if isinstance(v, float) else str(v)

    return (
        '<div class="scroll"><table><thead><tr>'
        + "".join("<th>" + html.escape(label) + "</th>" for _, label in cols)
        + (
            "</tr></thead><tbody>"
            + "".join(
                "<tr>"
                + "".join("<td>" + html.escape(val(r.get(k))) + "</td>" for k, _ in cols)
                + "</tr>"
                for r in rows
            )
            + "</tbody></table></div>"
        )
    )


def _document(out, base, plan, selection, values, figures):
    config = plan["config"]
    title = "Pendulum recovery" if config["task"] == "pendulum_recovery" else "Push-T"

    def link(path, label):
        return (
            '<a href="' + html.escape(base + path, quote=True) + '">' + html.escape(label) + "</a>"
        )

    def picture(key, heading, caption):
        return (
            "<article><h3>"
            + html.escape(heading)
            + '</h3><a href="'
            + base
            + "figures/"
            + key
            + '.pdf"><img src="'
            + base
            + "figures/"
            + key
            + '.png" alt="'
            + html.escape(heading, quote=True)
            + '"></a><p>'
            + html.escape(caption)
            + " "
            + link("figures/" + key + ".pdf", "Vector PDF")
            + "</p></article>"
        )

    status = selection.get("status", "pending selection")
    notes = (
        ("The validation gate selected B=" + str(selection["B"]) + ".")
        if selection.get("B")
        else (
            "No horizon passed the declared validation gate."
            if status == "no_eligible_horizon"
            else "Protocol selection is pending."
        )
    )
    d = [
        '<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>'
        + title
        + ' · Corrective target study</title><style>body{margin:0;color:#172e3b;font:16px/1.53 system-ui;background:#f8faf8}main{max-width:1180px;margin:auto;padding:2rem clamp(1rem,4vw,4rem) 4rem}header{border-bottom:3px solid #197a78}header p{max-width:90ch}.kicker{color:#426967;font-weight:650}h1{font-size:clamp(2rem,4vw,3.8rem);line-height:1.04;margin:.4em 0}h2{font-size:1.9rem;margin-top:2rem}h3{margin:.5rem 0}a{color:#116a74}article{background:white;border:1px solid #d5dddb;border-radius:.4rem;padding:1rem;margin:1rem 0}img,video{display:block;width:auto;max-width:100%;height:auto}.scroll{overflow:auto;max-height:34rem}table{border-collapse:collapse;font-size:.86rem}th,td{text-align:left;padding:.4rem .55rem;border-bottom:1px solid #d8dfdf}th{position:sticky;top:0;background:#e8f0ed}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));gap:1rem}nav{display:flex;flex-wrap:wrap;gap:1rem}small{color:#4d626d}</style><main><header><p class="kicker">'
        + html.escape(
            config["scope"].title()
            + " · "
            + config["study"]
            + " · training seeds "
            + ", ".join(map(str, config["seeds"]))
        )
        + "</p><h1>"
        + title
        + "<br>Geometric corrective targets</h1><p>"
        + html.escape(notes)
        + " "
        + "Training uses original episodes and accepted synthetic targets. Physical outcome records are evaluation evidence. Proposal draw counts, repeated source episodes and independent training seeds are reported separately.</p></header>",
        '<nav><a href="#teacher">Teachers</a><a href="#solver">Solvers</a><a href="#physical">Physical audit</a><a href="#student">Students</a><a href="#media">Case videos</a><a href="#data">Numerical records</a></nav>',
    ]
    d.append(
        '<section id="teacher"><h2>Teacher screen</h2>'
        + picture(
            "teacher-screen",
            "Coverage, rejection and computation",
            "Points show primary-radius validation conditions. CCIL uses its independently disturbed action bank. Detailed rows include every edit radius and noise scale.",
        )
    )
    d.append(
        _table(
            values["panels"],
            [
                ("stage", "Stage"),
                ("seed", "Seed"),
                ("family", "Family"),
                ("model_kind", "Model"),
                ("method", "Teacher"),
                ("B", "B"),
                ("radius", "Edit radius"),
                ("ccil_sigma", "CCIL σ"),
                ("count", "Attempts"),
                ("accepted", "Accepted"),
                ("reliable_fraction", "Replay reliable"),
                ("coverage", "Coverage"),
            ],
        )
    )
    d.append(
        picture(
            "world-models",
            "Forecast error against recorded observations",
            "World models and normalizers use original training transitions. Validation one- and four-step losses use separately bounded pools. Oracle and fitted structured models are identified explicitly.",
        )
        + "</section>"
    )
    d.append(
        picture(
            "cost-curves",
            "Coverage and residual quality against computation",
            "Each threshold counts recorded solves that finished by that cost. Quality uses their available residuals; the output count is shown separately. These retrospective curves include failed work and cached continuation initialization. A fixed-budget comparison would require new capped runs.",
        )
    )
    d.append(
        '<section id="solver"><h2>Numerical paths</h2><p>'
        + html.escape(
            config["scope"].title()
            + " scope · numerical examples use B="
            + str(selection.get("B") or 4)
            + (
                " (initial diagnostic horizon; no horizon passed)."
                if status == "no_eligible_horizon"
                else "."
            )
        )
        + "</p>"
        + picture(
            "continuation",
            "Continuation and action deformation",
            "Numerical diagnostic selected to show an available trace. Coordinates are normalized. The source parameter describes deformation across solutions; horizontal heatmap cells index physical commands.",
        )
    )
    d.append(
        picture(
            "solver-feasibility",
            "Joint paths, equality and corrector work",
            "Displacements describe the intermediate history and action variables in normalized coordinates. Reported stationarity and path status are available in the numerical trace.",
        )
    )
    d.append(
        picture(
            "geodesic",
            "Joint geodesic refinement",
            "Only a feasible target with a resolved constrained path is eligible for geodesic training. The numerical source files retain upstream failures, working iterates and unresolved meshes.",
        )
        + "</section>"
    )
    d.append(
        '<section id="physical"><h2>Physical rejoining</h2>'
        + picture(
            "physical-rejoining",
            "Prediction and measured rejoining",
            "The diagonal denotes agreement. Both endpoint coordinates refer to the recorded terminal history. The physical denominator includes unavailable sources and incomplete branches.",
        )
    )
    if config["task"] == "pendulum_recovery":
        d.append(
            picture(
                "pendulum-dynamics",
                "Pendulum recovery trajectory",
                "The dot marks the shared query. Vertical dotted lines mark the B-step endpoint. Angular velocity is a diagnostic reconstructed from angle or measured from the simulator.",
            )
        )
    if config["task"] == "pendulum_recovery":
        d.append(
            picture(
                "pendulum-query-phase",
                "Accepted and rejected common query states",
                "Each axis compares one model and teacher. The grey curves are recorded demonstration segments in the same audited windows. Points mark independently restored physical queries, colored by each teacher’s acceptance decision.",
            )
        )
    if config["task"] == "pusht":
        strata = defaultdict(list)
        for r in values["physical"]:
            if r["branch"] == "teacher":
                strata[(r["measured_contact_phase"], r.get("rotated_5deg"), r["method"])].append(r)
        phase_table = [
            dict(
                phase=k[0],
                rotated=k[1],
                method=k[2],
                measured=len(rr),
                overlap=_mean(r.get("endpoint_coverage") for r in rr),
                endpoint=_mean(r.get("endpoint_rms") for r in rr),
            )
            for k, rr in strata.items()
        ]
        d.append(
            "<h3>Measured Push-T contact during unchanged recovery</h3><p>Strata use physical contacts from the query through the B-step endpoint. Rotation denotes at least five degrees of block rotation in that window. Incomplete contact windows remain unavailable in the audit records.</p>"
            + _table(
                phase_table,
                [
                    ("phase", "Measured phase"),
                    ("rotated", "Rotated"),
                    ("method", "Teacher"),
                    ("measured", "Available branches"),
                    ("overlap", "Mean endpoint overlap"),
                    ("endpoint", "Mean endpoint RMS"),
                ],
            )
        )
    d.append(
        picture(
            "cohort-quality",
            "Physical quality across accepted cohorts",
            "Coverage uses all audited proposals. Empty intersections and missing endpoint measurements remain in the downloadable cohort table.",
        )
    )
    d.append(
        '</section><section id="student"><h2>Student recovery</h2>'
        + picture(
            "student-performance",
            "Nominal, common-history and disturbed closed-loop performance",
            "Each point summarizes a trained seed in one condition. Matched queries share their physical state. Closed-loop policies reach their own states. Full, partial and unexposed disturbance counts accompany the phase and bias records.",
        )
    )
    d.append(
        picture(
            "policy-strata",
            "Disturbance and paired method effects",
            "Bias and scheduled phase are separate coordinates. Individual points show paired method differences within one training seed; uncertainty across seeds requires independently trained seeds.",
        )
    )
    d.append(
        _table(
            values["conditions"],
            [
                ("seed", "Seed"),
                ("original_targets", "Original presentations"),
                ("synthetic_targets", "Synthetic presentations"),
                ("inference_evaluations", "Sampler evaluations"),
                ("completed_updates", "Updates"),
                ("family", "Family"),
                ("model_kind", "Teacher model"),
                ("condition", "Training condition"),
                ("status", "Status"),
                ("labels", "Distinct labels"),
            ],
        )
    )
    primary = [
        r
        for r in values["uncertainty"]
        if r["metric"]
        in (
            ("full_exposure_success_rate", "paired_full_exposure_delta")
            if r["mode"] == "closed_loop"
            else ("success_rate", "paired_success_delta")
        )
    ]
    d.append(
        "<h3>Across independent training seeds</h3><p>Each seed has equal weight after summarizing its repeated trials. Student–demo differences pair case IDs within each shared seed. SE is the sample standard deviation of seed estimates divided by the square root of the measured seed count. Two-sided 95% Student t intervals use n−1 degrees of freedom. An em dash marks insufficient observations; SE and interval require at least two measured seeds. Intervals retain their calculated limits. The CSV includes all-case and fully exposed analyses.</p>"
        + _table(
            primary,
            [
                ("family", "Family"),
                ("model_kind", "Teacher model"),
                ("condition", "Condition"),
                ("mode", "Setting"),
                ("metric", "Measure"),
                ("n_planned", "Planned"),
                ("n_trained", "Trained"),
                ("n_observed", "Measured"),
                ("mean", "Seed mean"),
                ("se", "SE"),
                ("ci95_low", "95% lower"),
                ("ci95_high", "95% upper"),
            ],
        )
    )
    d.append(
        _table(
            values["performances"],
            [
                ("seed", "Seed"),
                ("family", "Family"),
                ("condition", "Condition"),
                ("model_kind", "Model"),
                ("mode", "Evaluation"),
                ("successes", "Successes"),
                ("available", "Available"),
                ("cases", "Planned"),
                ("exposed", "Full exposure"),
                ("paired_success_delta", "Paired Δ vs demo"),
            ],
        )
        + "</section>"
    )
    d.append(
        '<section id="media"><h2>Synchronized physical cases</h2><p>Preselected cases follow the stored source-ID rule. Outcome-selected diagnostics are labeled separately. Physical time is shared across branches; sampling and solver iterations have no role in the video clock.</p>'
    )
    for item in values["media"]:
        key = item["key"]
        d.append("<article><h3>" + html.escape(item["title"]) + "</h3>")
        if item["frames"]:
            d.append(
                '<video controls preload="metadata" src="'
                + base
                + "media/"
                + key
                + '.mp4"></video><p>'
                + link("media/" + key + ".gif", "Animated GIF")
                + " · "
                + link("numbers/" + key + ".json", "Pose, action and timing records")
                + "</p>"
            )
        else:
            d.append(
                "<p>Verified physical execution unavailable. "
                + link("numbers/" + key + ".json", "Case records")
                + "</p>"
            )
        missing = item.get("unexecuted_teachers", {})
        if missing:
            d.append(
                "<p>Corrective commands unavailable for "
                + html.escape(" · ".join(f"{m} ({status})" for m, status in missing.items()))
                + ".</p>"
            )
        d.append("</article>")
    if not values["media"]:
        d.append("<p>No physical case record available at this stage.</p>")
    d.append('</section><section id="data"><h2>Numerical records</h2><ul>')
    for p in sorted((out / "numbers").glob("*")):
        d.append("<li>" + link("numbers/" + p.name, p.name) + "</li>")
    return "".join(d) + "</ul></section></main></html>"


def build_report(run_dir):
    run = Path(run_dir).resolve()
    plan = read(run / "plan.json")
    config = plan["config"]
    selection = (
        read(run / "selection.json")
        if (run / "selection.json").exists()
        else (plan.get("selection") or {}).get("record", {})
    )
    report = run / "report"
    versions = report / "editions"
    versions.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=report) as tmp:
        out = Path(tmp) / "edition"
        out.mkdir()
        charts = out / "figures"
        charts.mkdir()
        selected_b = selection.get("B") or 4
        config = {**config, "report_B": selected_b}
        values = _collect(run, out, plan, selected_b)
        write_json(out / "numbers" / "selection.json", selection)
        costs, points = fig.cost_curves(charts, values["rows"], config)
        _csv(out / "numbers" / "retrospective-completion-curves.csv", points)
        figures = [
            costs,
            fig.teacher_figures(charts, values["rows"], config),
            fig.dynamics_figure(charts, values["forecasts"], config["task"]),
            fig.solver_figure(charts, values["examples"]),
            fig.geodesic_figure(charts, values["examples"]),
            fig.physical_figure(charts, values["physical"]),
            fig.performance_figure(charts, values["uncertainty"], config["seeds"]),
            fig.path_figure(charts, values["examples"]),
            fig.quality_figure(charts, values["quality"]),
            fig.strata_figure(charts, values["strata"], values["performances"]),
        ]
        if config["task"] == "pendulum_recovery":
            figures.extend(
                [
                    fig.pendulum_figure(charts, values["phase"], values["audits"]),
                    fig.query_phase_figure(charts, values["audits"]),
                ]
            )
        files = {
            str(f.relative_to(out)): file_hash(f) for f in sorted(out.rglob("*")) if f.is_file()
        }
        source = {
            name: file_hash(Path(__file__).with_name(name))
            for name in ("report.py", "report_figures.py", "report_media.py")
        }
        edition = digest([files, source])[:16]
        info = dict(
            schema=1,
            edition=edition,
            report_source_sha256=source,
            files=files,
            figures=figures,
            media=values["media"],
        )
        write_json(out / "manifest.json", info)
        doc = _document(out, "editions/" + edition + "/", plan, selection, values, figures)
        dest = versions / edition
        if not dest.exists():
            try:
                out.rename(dest)
            except OSError:
                if not dest.is_dir():
                    raise
        if out.exists():
            for asset in [*files, "manifest.json"]:
                path = dest / asset
                if not path.exists() or file_hash(path) != file_hash(out / asset):
                    path.parent.mkdir(parents=True, exist_ok=True)
                    os.replace(out / asset, path)
        # Existing published pages and all their referenced assets remain coherent
        # through interruption. The validated entry page is replaced last.
        tmp_index = Path(tmp) / "index.html"
        tmp_index.write_text(doc, encoding="utf-8")
        _check_links(report, doc)
        os.replace(tmp_index, report / "index.html")
    return report / "index.html"


class _Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links = []
        self.ids = set()

    def handle_starttag(self, tag, attributes):
        values = dict(attributes)
        if "id" in values:
            self.ids.add(values["id"])
        for attr in ("href", "src", "poster"):
            if attr in values:
                self.links.append(values[attr])


def _check_links(directory, doc):
    parser = _Links()
    parser.feed(doc)
    for link in parser.links:
        if link.startswith("#"):
            if link[1:] not in parser.ids:
                raise ValueError(f"unresolved gallery fragment {link}")
        else:
            p = (directory / link).resolve()
            if "://" in link or not p.is_relative_to(directory.resolve()) or not p.is_file():
                raise ValueError(f"unresolved or nonportable gallery link {link}")
    return parser.links


def validate_report(directory):
    directory = Path(directory).resolve()
    links = _check_links(directory, (directory / "index.html").read_text())
    editions = {Path(p).parts[1] for p in links if p.startswith("editions/")}
    if len(editions) != 1:
        raise ValueError("published gallery does not have one complete edition")
    edition = directory / "editions" / editions.pop()
    manifest = read(edition / "manifest.json")
    if edition.name != digest([manifest["files"], manifest["report_source_sha256"]])[:16]:
        raise ValueError("published gallery manifest identity mismatch")
    for p, expected in manifest["files"].items():
        if file_hash(edition / p) != expected:
            raise ValueError(f"changed published asset {p}")
    for name in manifest["figures"]:
        with Image.open(edition / "figures" / (name + ".png")) as im:
            if min(im.size) < 80 or not np.asarray(im.convert("L")).std() > 4:
                raise ValueError("empty figure")
    for item in manifest["media"]:
        if not item["frames"]:
            continue
        stem = edition / "media" / item["key"]
        with Image.open(stem.with_suffix(".gif")) as im:
            if im.n_frames < 1:
                raise ValueError("empty GIF")
            im.seek(im.n_frames - 1)
            if np.asarray(im.convert("L")).std() < 4:
                raise ValueError("empty terminal GIF frame")
        frames = imageio_ffmpeg.read_frames(str(stem.with_suffix(".mp4")), pix_fmt="rgb24")
        try:
            meta = next(frames)
            count = 0
            for b in frames:
                if not count and np.frombuffer(b, dtype=np.uint8).std() < 4:
                    raise ValueError("empty initial movie frame")
                count += 1
            if count != item["frames"] or not np.isclose(meta["fps"], 10):
                raise ValueError("wrong physical video clock")
        finally:
            frames.close()
    return dict(
        edition=edition.name,
        links=len(links),
        figures=len(manifest["figures"]),
        movies=sum(bool(r["frames"]) for r in manifest["media"]),
        files=len(manifest["files"]),
    )
