"""Versioned, horizon-specific physical validity decisions backed by immutable evidence."""

from collections import Counter
from pathlib import Path

import numpy as np

from rechunk.artifacts import file_hash
from rechunk.geometric.protocol import checked

from . import wm_evaluation
from .model import CONTRACT, load_teacher, wm_settings
from .protocol import immutable
from .wm_evaluation import evaluate_models, required_horizons

DEFAULTS = {
    "version": 2,
    "one_step_caps": [1.0, 1.0, 0.5],
    "endpoint_caps": [2.0, 3.0, 2.0],
    "follow_caps": [3.0, 5.0, 3.0],
    "success_fraction": 0.95,
    "difficult_fraction": 0.9,
    "min_origins": 20,
    "min_groups": 3,
    "sensitivity_epsilons": [1.0, 5.0, 10.0, 25.0],
    "median_cosine": 0.9,
    "median_relative_error": 0.25,
    "tail_cosine": 0.75,
    "tail_relative_error": 0.5,
    "sensitivity_fraction": 0.9,
    "response_floor": 0.03,
    "rotation_radius_px": 60.0,
    "catastrophic_multiplier": 5.0,
}


def gate_settings(config):
    g = {**DEFAULTS, **config.get("gate", {})}
    if set(g) != set(DEFAULTS):
        raise ValueError(f"Unknown readiness settings {set(g) - set(DEFAULTS)}")
    if (
        g["version"] != 2
        or min(g["min_origins"], g["min_groups"]) < 1
        or any(
            len(g[k]) != 3 or not all(np.isfinite(v) and v > 0 for v in g[k])
            for k in ("one_step_caps", "endpoint_caps", "follow_caps")
        )
        or any(
            not 0 < x <= 1
            for x in (
                g["success_fraction"],
                g["difficult_fraction"],
                g["sensitivity_fraction"],
            )
        )
        or min(
            g["response_floor"], g["rotation_radius_px"], g["catastrophic_multiplier"]
        )
        <= 0
        or not g["sensitivity_epsilons"]
        or any(not np.isfinite(v) or v <= 0 for v in g["sensitivity_epsilons"])
        or not -1 <= g["tail_cosine"] <= g["median_cosine"] <= 1
        or not 0 <= g["median_relative_error"] <= g["tail_relative_error"]
        or config["domain"]["edit_radius_px"] not in g["sensitivity_epsilons"]
    ):
        raise ValueError(
            "Invalid physical readiness protocol or missing finite edit scale"
        )
    return g


def weights(rows):
    """Equal family mass, then equal originating windows, then equal within-origin replicas."""
    groups = Counter()
    origins = Counter(
        (r["group"], r.get("episode", r.get("episode_id")), r.get("source_t", r["t"]))
        for r in rows
    )
    for g, *_ in origins:
        groups[g] += 1
    w = np.array(
        [
            1
            / (
                len(groups)
                * groups[r["group"]]
                * origins[
                    (
                        r["group"],
                        r.get("episode", r.get("episode_id")),
                        r.get("source_t", r["t"]),
                    )
                ]
            )
            for r in rows
        ]
    )
    return w, len(origins), len(groups)


def quantile(x, w, q):
    if not len(w):
        return None
    x = np.asarray(x)
    order = np.argsort(x)
    return float(
        x[order[min(len(x) - 1, np.searchsorted(np.cumsum(w[order]), q * w.sum()))]]
    )


def _verdict(rows, ok, g):
    _, n, ng = weights(rows)
    status = (
        "insufficient_evidence"
        if n < g["min_origins"] or ng < g["min_groups"]
        else "passed"
        if ok
        else "failed"
    )
    return {"status": status, "rows": len(rows), "origins": n, "groups": ng}


def _interval(rows, success):
    """95% percentile bootstrap of equally weighted independent validation families."""
    if not len(rows):
        return None
    groups = sorted({r["group"] for r in rows})
    if len(groups) < 2:
        return None
    w = weights(rows)[0]
    totals = {g: 0.0 for g in groups}
    for r, wi, value in zip(rows, w, success, strict=True):
        totals[r["group"]] += wi * value * len(groups)
    draws = (
        np.random.default_rng(9749)
        .choice(list(totals.values()), size=(512, len(groups)))
        .mean(axis=1)
    )
    return np.quantile(draws, [0.025, 0.975]).tolist()


def _forecast(rows, caps, fraction, g, *, one_step=False, errors=None):
    vals = np.asarray(
        [r["end"] for r in rows] if errors is None else errors, float
    ).reshape(-1, 3)
    vals = np.where(np.isfinite(vals), vals, np.inf)
    success = (vals <= caps).all(axis=1)
    w = weights(rows)[0]
    rate = float(w @ success) if len(w) else None
    p95 = [quantile(vals[:, i], w, 0.95) for i in range(3)]
    passed = bool(
        len(w)
        and rate + 1e-12 >= fraction
        and (not one_step or np.all(np.array(p95) <= caps))
    )
    return dict(
        **_verdict(rows, passed, g),
        caps=caps,
        p95=p95,
        joint_rate=rate,
        family_bootstrap_95=_interval(rows, success),
        required_joint_rate=fraction,
    )


def caps_for(config, b, h):
    gate = gate_settings(config)
    return (
        gate["one_step_caps"]
        if h == 1
        else gate["endpoint_caps"]
        if h <= config["K"] + config["H"]
        else gate["follow_caps"]
    )


def _sensitivity(rows, component, g):
    active = [r for r in rows if not r["metrics"][component]["near_zero"]]
    zeros = [r for r in rows if r["metrics"][component]["near_zero"]]
    w = weights(active)[0]
    values = [r["metrics"][component] for r in active]
    cos = np.asarray([v["cosine"] for v in values], float)
    err = np.asarray([v["relative_error"] for v in values], float)
    cos = np.where(np.isfinite(cos), cos, -np.inf)
    err = np.where(np.isfinite(err), err, np.inf)
    med_cos, med_err = quantile(cos, w, 0.5), quantile(err, w, 0.5)
    success = (cos >= g["tail_cosine"]) & (err <= g["tail_relative_error"])
    joint = float(w @ success) if len(w) else None
    ok = bool(
        len(w)
        and med_cos >= g["median_cosine"]
        and med_err <= g["median_relative_error"]
        and joint + 1e-12 >= g["sensitivity_fraction"]
    )
    return dict(
        **_verdict(active, ok, g),
        near_zero_count=len(zeros),
        median_cosine=med_cos,
        median_relative=med_err,
        p10_cosine=quantile(cos, w, 0.1),
        p95_relative=quantile(err, w, 0.95),
        joint_rate=joint,
        near_zero_predicted_p95=quantile(
            [r["metrics"][component]["predicted"] for r in zeros],
            weights(zeros)[0],
            0.95,
        ),
        family_bootstrap_95=_interval(active, success),
    )


def grade_variant(evaluation, config, model, b):
    g = gate_settings(config)
    k, h, lf = config["K"], config["H"], config["L_f"]
    scores = [
        r
        for r in evaluation["scores"]
        if r["model"] == model and r["distribution"] != "full_episode"
    ]
    checks = {}
    broad_and_local = (
        "recorded",
        "perturbed",
        "interpolation",
        "contact_balanced",
        "query",
    )
    for d in broad_and_local:
        for m in sorted({1, b, h}) if d == "query" else required_horizons(config, b):
            cases = [r for r in scores if r["distribution"] == d and r["horizon"] == m]
            cap = caps_for(config, b, m)
            checks[f"{d}/h{m}"] = _forecast(
                cases, cap, g["success_fraction"], g, one_step=m == 1
            )
            if d == "contact_balanced" and m in {k + b, k + h, k + b + lf}:
                for cohort in (
                    "free",
                    "sustained",
                    "rotation",
                    "onset",
                    "separation",
                    "recontact",
                ):
                    cohort_cases = [r for r in cases if cohort in r["cohorts"]]
                    checks[f"cohort/{cohort}/h{m}"] = _forecast(
                        cohort_cases, cap, g["difficult_fraction"], g
                    )
            if d in ("perturbed", "interpolation") and m == k + h:
                key, levels = (
                    ("magnitude", config["domain"]["prefix_magnitudes_px"])
                    if d == "perturbed"
                    else ("prefix_scale", config["domain"]["interpolation_fractions"])
                )
                for level in levels:
                    part = [r for r in cases if r[key] == level]
                    checks[f"domain/{d}/{level:g}/h{m}"] = _forecast(
                        part, cap, g["success_fraction"], g
                    )
    responses = [r for r in evaluation["responses"][model] if r["B"] == b]
    for kind in ("action", "prefix", "query_action"):
        m = k + b if kind == "prefix" else b
        for eps in g["sensitivity_epsilons"]:
            cases = [
                r
                for r in responses
                if r["kind"] == ("action" if kind == "query_action" else kind)
                and r["epsilon"] == eps
                and (r["origin_kind"] == "perturbed_query") == (kind == "query_action")
            ]
            stable = [r for r in cases if r["regime"] == "sustained"]
            for comp in ("block", "translation", "rotation"):
                checks[f"stable/{kind}/eps{eps:g}/{comp}"] = _sensitivity(
                    stable, comp, g
                )
            switch = [r for r in cases if r["regime"] == "switch"]
            errors = [
                np.maximum(
                    np.asarray(r["finite_errors_plus"], float),
                    np.asarray(r["finite_errors_minus"], float),
                )
                for r in switch
            ]
            checks[f"switch/{kind}/eps{eps:g}"] = _forecast(
                switch,
                caps_for(config, b, m),
                g["success_fraction"],
                g,
                errors=errors,
            )
    checks["implementation"] = {
        "status": "passed"
        if evaluation["implementation"][model]["passed"]
        else "failed"
    }
    counts = Counter(c["status"] for c in checks.values())
    status = (
        "failed"
        if counts["failed"]
        else "insufficient_evidence"
        if counts["insufficient_evidence"]
        else "passed"
    )
    return {
        "status": status,
        "B": b,
        "required_horizons": required_horizons(config, b),
        "checks": checks,
        "supported_contact_cohorts": [
            s
            for s in (
                "free",
                "sustained",
                "rotation",
                "onset",
                "separation",
                "recontact",
            )
            if all(
                checks[f"cohort/{s}/h{m}"]["status"] == "passed"
                for m in {k + b, k + h, k + b + lf}
            )
        ],
        "check_counts": dict(counts),
    }


def _protocol(config):
    return dict(
        **{k: config[k] for k in ("H", "K", "L", "L_f", "B_panel", "domain")},
        gate=gate_settings(config),
        wm=wm_settings(config),
        validation_sampling=config["bank"],
        **(
            {"contact_sensor": config["contact_sensor"]}
            if "contact_sensor" in config
            else {}
        ),
    )


def freeze_world(data, out, config, bank_path):
    out = Path(out)
    ev = evaluate_models(data, out, config, bank_path)
    panel = config["B_panel"]
    graded = {
        v: {str(b): grade_variant(ev, config, v, b) for b in panel}
        for v in ev["variants"]
    }

    def rank(v):
        # Repeated sparse strata retain their denominator. Scores in [0,1] penalize absent evidence.
        rec = graded[v].values()
        count = sum(r["status"] == "passed" for r in rec)

        def rate(prefixes):
            return float(
                np.mean(
                    [
                        (check.get("joint_rate") or 0.0)
                        for r in rec
                        for k, check in r["checks"].items()
                        if k.split("/")[0] in prefixes
                    ]
                )
            )

        # A failed implementation-gradient check disqualifies a map for scientific selection.
        return (
            int(ev["implementation"][v]["passed"]),
            count,
            0.5
            * rate(
                {"recorded", "perturbed", "query", "interpolation", "contact_balanced"}
            )
            + 0.5 * rate({"stable", "switch"}),
        )

    model = min(graded, key=lambda v: (*[-x for x in rank(v)], v))
    return immutable(
        out / "world_model_readiness.json",
        {
            "version": 2,
            "contract": CONTRACT,
            "data_ids": data.ids,
            "selected_model": model,
            "checkpoint": f"{model}/selected.pt",
            "checkpoint_hash": ev["selection_checkpoints"][model],
            "evaluation": ev["checksum"],
            "bank": ev["bank"],
            "contact_audit": ev["contact_audit"],
            "source_bank": ev["source_bank"],
            "bank_path": ev["bank_path"],
            "protocol": _protocol(config),
            "domain": config["domain"],
            "by_B": graded[model],
            "models": graded,
            "ranking": {v: rank(v) for v in graded},
            "selection_rule": "Order by autodiff pass, number of admitted horizons, equal-weight forecast/physical-response compliance, then model name.",
            "calibration": "Native engineering targets, equal family then origin weights; all strata required; sparse evidence cannot admit.",
            "grader_hash": file_hash(__file__),
            "evaluator_hash": file_hash(wm_evaluation.__file__),
        },
    )


def authorize(data, out, config, B, *, diagnostic=False):
    out = Path(out)
    record = checked(out / "world_model_readiness.json")
    ev = checked(out / "development_evaluation.json")
    bank = wm_evaluation.verified_bank(data, record["bank_path"], config)
    audited = config.get("contact_sensor") == "pusher_T"
    if not audited and not diagnostic:
        raise PermissionError(
            "Production teacher requires a verified pusher–T contact bank"
        )
    # Keep the previously frozen aggregate-contact development results interpretable for
    # diagnostics. Pair both exact pre-audit implementation digests. They cannot admit a teacher.
    legacy = (
        not audited
        and diagnostic
        and record.get("grader_hash")
        == "a191b4e3d9120ac161da084e52a7f322e736ae09e5aa1b0a44d98f7b8b025b7c"
        and record.get("evaluator_hash")
        == "7fd91534d27ba524f42c4bd983550f19a13f8b0bd3c9eb7e061b6fe750152186"
    )
    if audited and (
        ev.get("contact_sensor") != "pusher_T"
        or ev.get("contact_audit") != bank["contact_audit_checksum"]
        or record.get("contact_audit") != bank["contact_audit_checksum"]
        or ev.get("source_bank") != bank["source_bank_checksum"]
        or record.get("source_bank") != bank["source_bank_checksum"]
    ):
        raise ValueError("Missing or incompatible physical contact audit provenance")
    if (
        record["data_ids"] != data.ids
        or record["protocol"] != _protocol(config)
        or (not legacy and record["grader_hash"] != file_hash(__file__))
        or (
            not legacy and record["evaluator_hash"] != file_hash(wm_evaluation.__file__)
        )
        or bank["sampling"] != config["bank"]
        or record["contract"] != CONTRACT
        or record["evaluation"] != ev["checksum"]
        or record["bank"] != bank["checksum"]
        or ev["arrays_sha256"] != file_hash(out / "forecasts.npz")
        or ev["data_ids"] != data.ids
        or bank["data_ids"] != data.ids
        or str(B) not in record["by_B"]
        or ev["selection_checkpoints"][record["selected_model"]]
        != record["checkpoint_hash"]
    ):
        raise ValueError(
            "Frozen experiment coordinates, model version, observations, or readiness evidence changed"
        )
    path = out / record["checkpoint"]
    if file_hash(path) != record["checkpoint_hash"]:
        raise ValueError("Frozen checkpoint changed")
    load_teacher(data, path)
    status = record["by_B"][str(B)]["status"]
    if status != "passed" and not diagnostic:
        raise PermissionError(f"Production teacher is blocked: B={B} status={status}")
    return path, record
