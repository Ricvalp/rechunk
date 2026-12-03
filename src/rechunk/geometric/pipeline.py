"""Offline stages. Scientific rejection is stored as data and leaves independent branches runnable."""

from collections import Counter
import fcntl
import os
from pathlib import Path
import time

import torch

from rechunk.accounting import physical_budget
from rechunk.artifacts import digest, file_hash, read, write_json
from .banks import Case, Support, calibrate, ccil_draw, make_bank, unchanged
from .data import Data
from .models import fit_model, load_model
from .policies import fit_policy, load_policy
from .protocol import (
    STAGES,
    checked,
    code_identity,
    footprint,
    freeze,
    once,
    receipt,
    signed,
    stagepath,
    verify_plan,
)

CCIL = "ccil_block_disturbed_action"


def relative(run, path):
    return os.path.relpath(path, run)


def verified_entry(run, entry):
    path = run / entry["path"]
    if file_hash(path) != entry["hash"]:
        raise ValueError(f"Changed parent {path}")
    return path


def ref(run, path, **details):
    return dict(path=relative(run, path), hash=file_hash(path), **details)


def fit(run, out, data, p, seed):
    c = p["config"]
    models, proposers = [], []
    if p["parent"]:
        parent = Path(p["parent"]["path"])
        idx = read(stagepath(parent, seed, "fit") / "index.json")
        for group, key, values in (
            (models, "models", c["models"]),
            (proposers, "proposers", c["families"]),
        ):
            for item in idx[key]:
                if item.get("model_kind", item.get("family")) in values:
                    original = verified_entry(parent, item)
                    group.append({**item, "path": relative(run, original)})
                    if "diagnostics" in item:
                        group[-1]["diagnostics"] = relative(run, parent / item["diagnostics"])
    else:
        for kind in c["models"]:
            path = fit_model(data, kind, c, seed, out / kind, p["device"])
            models.append(
                ref(
                    run,
                    path,
                    model_kind=kind,
                    diagnostics=relative(run, path.parent / "diagnostics.json"),
                )
            )
        for fam in c["families"]:
            path = fit_policy(data, fam, c, seed, out / fam, p["device"])
            proposers.append(ref(run, path, family=fam))
    return dict(models=models, proposers=proposers)


def panel(rows, family, kind, B, radius, method, split, sigma):
    n = len(rows)
    accepted = sum(r["accepted"] for r in rows)
    reliable = sum(r["native_reliable"] for r in rows)
    return dict(
        family=family,
        model_kind=kind,
        B=B,
        radius=radius,
        method=method,
        split=split,
        count=n,
        accepted=accepted,
        reliable=reliable,
        coverage=accepted / n if n else 0,
        reliable_fraction=reliable / n if n else 0,
        ccil_sigma=sigma,
        primary_counts=dict(Counter(r["primary_reason"] for r in rows)),
        overlapping_reasons=dict(Counter(v for r in rows for v in r["reasons"])),
    )


def suite(run, out, data, p, seed, split, *, selection=None, count=None, evaluation=False):
    with _panel_tracker(run, out, p, data, seed, split) as logger:
        idx = _suite(run, out, data, p, seed, split, logger, selection, count, evaluation)
        _panel_summary(logger, idx)
        return idx


def _suite(run, out, data, p, seed, split, logger, selection, count, evaluation):
    """Per-attempt atomic records. Identical accepted IDs feed the paired subsets."""
    c = p["config"]
    fit_idx = read(stagepath(run, seed, "fit") / "index.json")
    screening = selection is None
    blocked = not screening and selection["B"] is None
    Bs = (
        c["B_panel"]
        if screening and c["scope"] == "development"
        else [((selection or p["selection"]["record"])["B"] or 4)]
    )
    support = Support(data, c)
    files, banks, calibs, panels, conditions = [], [], [], [], []
    ccil_banks = {}
    for prop in fit_idx["proposers"]:
        fam = prop["family"]
        policy_path = verified_entry(run, prop)
        bp = out / "banks" / f"{fam}.json"
        if not bp.exists():
            if p["parent"] and split == "train":
                parent = Path(p["parent"]["path"])
                prev = read(stagepath(parent, seed, "labels") / "index.json")
                entry = next(x for x in prev["banks"] if x["family"] == fam)
                bank = read(verified_entry(parent, entry))
            else:
                policy = load_policy(data, policy_path, c["eval_device"])
                bank = make_bank(
                    data,
                    policy,
                    fam,
                    seed,
                    split,
                    count or (c["screen_cases"] if screening else c["train_proposals"]),
                    c,
                    prop["hash"],
                )
            write_json(
                bp,
                signed(dict(split=split, data_ids=data.ids, proposer_hash=prop["hash"], rows=bank))
                if isinstance(bank, list)
                else bank,
            )
        saved = checked(bp)
        bank = saved["rows"]
        if (
            saved["proposer_hash"] != prop["hash"]
            or saved["data_ids"] != data.ids
            or saved["split"] != split
        ):
            raise ValueError("Invalid bank lineage")
        banks.append(ref(run, bp, family=fam))
        ordered = sorted(bank, key=lambda r: digest(["geodesic-cohort", r["id"]]))
        geo_ids = {r["id"] for r in ordered[: c["geodesic_cases"]]}
        once(
            out / "banks" / f"{fam}-geodesic-cohort.json",
            dict(rule="pre-solve ID hash", ids=sorted(geo_ids)),
        )
        if blocked and not evaluation:
            blocked_names = (
                [
                    "continuation",
                    "unchanged_at_continuation",
                    "direct",
                    CCIL,
                    "one_shot",
                    "continuation_common_direct",
                    "direct_common_continuation",
                ]
                if fam == "fm"
                else ["continuation", "unchanged_at_continuation"]
            )
            if c["study"] == "geodesic":
                blocked_names = []
            for name in blocked_names:
                conditions.append(
                    dict(
                        family=fam,
                        condition=name,
                        model_kind="neural",
                        status="blocked_no_horizon",
                        labels=0,
                    )
                )
            if fam == "fm" and c["study"] in ("geodesic", "pilot", "smoke"):
                for name in (
                    "geodesic_common",
                    "continuation_common_geodesic",
                    "unchanged_common_geodesic",
                ):
                    conditions.append(
                        dict(
                            family=fam,
                            condition=name,
                            model_kind="neural",
                            status="blocked_no_horizon",
                            labels=0,
                        )
                    )
            continue
        for mod in fit_idx["models"]:
            kind = mod["model_kind"]
            if fam == "dp" and kind != "neural":
                continue
            mp = verified_entry(run, mod)
            model = load_model(data, mp, c["teacher_device"])
            for B in Bs:
                cp = out / "calibration" / f"{kind}-b{B}.json"
                if not cp.exists():
                    ss = stagepath(run, seed, "screen") / "calibration" / cp.name
                    payload = (
                        checked(ss)
                        if not screening and ss.exists()
                        else signed(
                            dict(**calibrate(data, model, c, B, support), model_hash=mod["hash"])
                        )
                    )
                    write_json(cp, payload)
                cal = checked(cp)
                if cal["model_hash"] != mod["hash"] or cal["data_ids"] != data.ids:
                    raise ValueError("Calibration parents differ")
                if relative(run, cp) not in calibs:
                    calibs.append(relative(run, cp))

                def batch(method, radius, rows, sigma=None, init=None):
                    title = f"{seed} {split} {fam}/{kind} {method} B={B} radius={radius}"
                    if sigma is not None:
                        title += f" sigma={sigma}"
                    accepted = 0
                    started = last_message = time.monotonic()
                    print(f"{title} 0/{len(rows)} attempts", flush=True)
                    logger.summary(
                        {
                            "current/panel": title,
                            "current/processed": 0,
                            "current/total": len(rows),
                            "current/accepted": 0,
                        }
                    )
                    counts = []
                    cohort = {}
                    bank_ref = banks[-1]
                    draws = {}
                    if method == CCIL:
                        dp = out / "banks" / f"ccil-{fam}-b{B}-s{sigma}.json"
                        payload = signed(
                            dict(
                                data_ids=data.ids,
                                split=split,
                                source_bank=bank_ref,
                                rows=[ccil_draw(data, r, B, sigma) for r in rows],
                            )
                        )
                        once(dp, payload)
                        bank_ref = ref(run, dp, family=fam, B=B, sigma=sigma)
                        ccil_banks[bank_ref["path"]] = bank_ref
                        draws = {x["source_window_id"]: x for x in payload["rows"]}
                    for br in rows:
                        path = (
                            out
                            / "attempts"
                            / fam
                            / kind
                            / f"b{B}-r{radius}-{method}"
                            / (
                                f"s{sigma}-{br['id']}.json"
                                if sigma is not None
                                else f"{br['id']}.json"
                            )
                        )
                        if path.exists():
                            result = checked(path)
                        else:
                            start = time.monotonic()
                            case = Case(
                                data,
                                model,
                                br,
                                B,
                                c,
                                kind,
                                cal,
                                support,
                                mod["hash"],
                                radius,
                                prescribed=method != CCIL,
                            )
                            previous = read(init[br["id"]]) if init is not None else None
                            if method == "unchanged_at_continuation":
                                result = unchanged(case, previous)
                            else:
                                result = case.attempt(
                                    method,
                                    initial=previous["solver"] if previous else None,
                                    draw=draws.get(br["id"]),
                                )
                            result.update(
                                attempt_model_transitions=case.model_transitions,
                                attempt_wall_seconds=time.monotonic() - start,
                                bank_hash=bank_ref["hash"],
                                source_window_id=br["id"],
                                solver_config_hash=digest(c["solver"]),
                                code_hash=p["code_hash"],
                                bank_path=bank_ref["path"],
                            )
                            write_json(path, signed(result))
                        if (
                            result["bank_hash"] != bank_ref["hash"]
                            or result["calibration_hash"] != digest(cal)
                            or result["source_window_id"] != br["id"]
                            or result["code_hash"] != p["code_hash"]
                        ):
                            raise ValueError(f"Changed attempt parents {path}")
                        files.append(relative(run, path))
                        cohort[br["id"]] = path
                        counts.append(
                            {
                                k: result[k]
                                for k in (
                                    "accepted",
                                    "native_reliable",
                                    "primary_reason",
                                    "reasons",
                                )
                            }
                        )
                        accepted += int(result["accepted"])
                        elapsed = time.monotonic() - started
                        if len(counts) == len(rows) or time.monotonic() - last_message >= 15:
                            eta = elapsed * (len(rows) - len(counts)) / len(counts)
                            print(
                                f"{title} {len(counts)}/{len(rows)} attempts, "
                                f"{accepted} accepted, elapsed {elapsed:.0f}s, ETA {eta:.0f}s",
                                flush=True,
                            )
                            logger.summary(
                                {"current/processed": len(counts), "current/accepted": accepted}
                            )
                            last_message = time.monotonic()
                    result = panel(counts, fam, kind, B, radius, method, split, sigma)
                    panels.append(result)
                    _log_panel(logger, len(panels), result)
                    return cohort, result

                radius = c["edit_radius"]
                focus = c["study"] == "geodesic"
                main_rows = [r for r in bank if r["id"] in geo_ids] if focus else bank
                cont, stats = batch("continuation", radius, main_rows)
                runs = {"continuation": cont}
                if (
                    screening
                    and data.task == "pusht"
                    and fam == "fm"
                    and stats["coverage"] < c["min_coverage"]
                ):
                    for rad in c["pusht_radius_panel"]:
                        if rad != radius:
                            batch("continuation", rad, main_rows)
                if fam == "fm" and not focus:
                    for m in ("direct", "one_shot"):
                        runs[m], _ = batch(m, radius, main_rows)
                    sigmas = c["ccil_sigma_panel"] if screening else [c["ccil_sigma"]]
                    for sig in sigmas:
                        mset, _ = batch(CCIL, radius, main_rows, sig)
                        if sig == c["ccil_sigma"]:
                            runs[CCIL] = mset
                if fam == "fm" and (screening or c["study"] in ("geodesic", "smoke", "pilot")):
                    subset = [r for r in main_rows if r["id"] in geo_ids]
                    runs["geodesic"], _ = batch("geodesic", radius, subset, init=cont)
                cont_ids = {key for key, v in cont.items() if read(v)["accepted"]}
                paired_rows = [r for r in main_rows if r["id"] in cont_ids]
                runs["unchanged_at_continuation"], _ = batch(
                    "unchanged_at_continuation", radius, paired_rows, init=cont
                )
                if screening or evaluation:
                    continue
                if kind != "neural" and not c["diagnostic_students"]:
                    continue

                def dataset(name, paths, keys=None):
                    chosen = []
                    for key, path in paths.items():
                        if keys is not None and key not in keys:
                            continue
                        attempt = read(path)
                        if attempt["accepted"]:
                            chosen.append(attempt["label"])
                    chosen.sort(key=lambda r: r["id"])
                    path = out / "datasets" / fam / kind / (name + ".json")
                    write_json(
                        path,
                        signed(
                            dict(
                                condition=name,
                                model_kind=kind,
                                family=fam,
                                source_split="train",
                                data_ids=data.ids,
                                rows=chosen,
                            )
                        ),
                    )
                    conditions.append(
                        dict(
                            condition=name,
                            model_kind=kind,
                            family=fam,
                            status="available" if chosen else "unavailable_no_labels",
                            labels=len(chosen),
                            **ref(run, path),
                        )
                    )

                if not focus:
                    for method, paths in runs.items():
                        if method == "geodesic" or (
                            kind != "neural"
                            and method not in ("continuation", "unchanged_at_continuation")
                        ):
                            continue
                        dataset(method, paths)
                    if fam == "fm" and kind == "neural":
                        common = {
                            k
                            for k, v in runs["direct"].items()
                            if k in cont_ids and read(v)["accepted"]
                        }
                        dataset("direct_common_continuation", runs["direct"], common)
                        dataset("continuation_common_direct", cont, common)
                if fam == "fm" and kind == "neural" and "geodesic" in runs:
                    common = {
                        k
                        for k, v in runs["geodesic"].items()
                        if k in cont_ids and read(v)["accepted"]
                    }
                    dataset("geodesic_common", runs["geodesic"], common)
                    dataset("continuation_common_geodesic", cont, common)
                    dataset("unchanged_common_geodesic", runs["unchanged_at_continuation"], common)
    return dict(
        split=split,
        banks=banks,
        ccil_banks=list(ccil_banks.values()),
        attempt_files=files,
        calibrations=calibs,
        panels=panels,
        conditions=conditions,
    )


def students(run, out, data, p, seed):
    c = p["config"]
    fit_idx = read(stagepath(run, seed, "fit") / "index.json")
    rows = [
        dict(
            family=a["family"],
            condition="demo",
            model_kind="none",
            status="completed",
            checkpoint=str(verified_entry(run, a)),
            checkpoint_hash=a["hash"],
            labels=0,
            reused_proposer=True,
        )
        for a in fit_idx["proposers"]
    ]
    for entry in read(stagepath(run, seed, "labels") / "index.json")["conditions"]:
        if entry["status"] != "available":
            rows.append(entry)
            continue
        fam, name, kind = (entry[k] for k in ("family", "condition", "model_kind"))
        payload = checked(verified_entry(run, entry))
        if (
            payload["source_split"] != "train"
            or payload["data_ids"] != data.ids
            or payload["family"] != fam
            or payload["condition"] != name
            or payload["model_kind"] != kind
        ):
            raise ValueError("Invalid training dataset parent")
        expected_model = next(m["hash"] for m in fit_idx["models"] if m["model_kind"] == kind)
        expected_proposer = next(m["hash"] for m in fit_idx["proposers"] if m["family"] == fam)
        # Paired-subset dataset names retain the underlying teacher's original labels.
        teacher = {
            "direct_common_continuation": "direct",
            "continuation_common_direct": "continuation",
            "geodesic_common": "geodesic",
            "continuation_common_geodesic": "continuation",
            "unchanged_common_geodesic": "unchanged_at_continuation",
        }.get(name, name)
        for label in payload["rows"]:
            if (
                label["proposer_family"] != fam
                or label["proposer_hash"] != expected_proposer
                or label["model_kind"] != kind
                or label["model_hash"] != expected_model
                or label["augmentation"] != teacher
                or label["source_kind"] != "model_generated_training_target"
            ):
                raise ValueError("Individual label disagrees with frozen comparison parents")
        path = fit_policy(
            data, fam, c, seed, out / fam / kind / name, p["device"], labels=payload["rows"]
        )
        rows.append(
            dict(
                **{k: v for k, v in entry.items() if k != "status"},
                status="completed",
                checkpoint=str(path),
                checkpoint_hash=file_hash(path),
            )
        )
    return dict(conditions=rows)


def evaluate(run, out, data, p, seed):
    from .evaluation import evaluate_seed

    c = p["config"]
    fit_idx = read(stagepath(run, seed, "fit") / "index.json")
    screen = read(stagepath(run, seed, "screen") / "index.json")
    stage = read(stagepath(run, seed, "students") / "index.json")
    selection = freeze(run)
    B = selection["B"] or 4
    if c["scope"] == "final":
        # Fresh fixed test cases after selection; no held-out outcomes enter label generation.
        screen = suite(
            run,
            out / "heldout_teachers",
            data,
            p,
            seed,
            "test",
            selection=selection,
            count=c["audit_cases"],
            evaluation=True,
        )
        write_json(out / "heldout_teachers/index.json", screen)
    sets = {}
    for entry in screen["banks"]:
        bank = checked(verified_entry(run, entry))["rows"]
        sets[entry["family"]] = {
            r["id"]
            for r in sorted(bank, key=lambda r: digest(["audit", r["id"]]))[: c["audit_cases"]]
        }
    selected = []
    for f in screen["attempt_files"]:
        r = read(run / f)
        if (
            r["B"] == B
            and r["edit_radius"] == c["edit_radius"]
            and r["source_window_id"] in sets[r["family"]]
            and r["method"] not in (CCIL, "unchanged_at_continuation")
        ):
            selected.append(r)
    write_json(
        out / "audit_cohort.json",
        dict(
            ids={k: sorted(v) for k, v in sets.items()},
            selection_hash=selection["checksum"],
            chosen_before_label_acceptance=True,
            split=screen["split"],
        ),
    )
    base = {a["family"]: verified_entry(run, a) for a in fit_idx["proposers"]}
    policies = [r for r in stage["conditions"] if r["status"] == "completed"]
    evaluate_seed(data, c, seed, base, policies, selected, out, c["eval_device"])
    return dict(
        evaluation=relative(run, out / "evaluation.json"),
        teachers=len(selected),
        policies=len(policies),
    )


def _log_stage_result(run, out, p, data, stage, seed, *, backfill):
    """Report only measurements belonging to this plan and completed stage."""
    from .models import log_saved_model
    from .policy_logging import log_saved_evaluation, log_saved_policy

    idx = read(out / "index.json")
    if stage == "fit" and backfill and not p["parent"]:
        for entry in idx["models"]:
            log_saved_model(data, verified_entry(run, entry))
        for entry in idx["proposers"]:
            log_saved_policy(verified_entry(run, entry).parent, data=data)
    if stage == "students" and backfill:
        for entry in idx["conditions"]:
            if entry["status"] == "completed" and not entry.get("reused_proposer"):
                checkpoint = Path(entry["checkpoint"])
                if file_hash(checkpoint) != entry["checkpoint_hash"]:
                    raise ValueError(f"Changed student checkpoint {checkpoint}")
                log_saved_policy(checkpoint.parent, data=data)
    if stage == "evaluate":
        log_saved_evaluation(out)
    if backfill:
        if stage in ("screen", "labels"):
            _replay_panels(run, out, p, data, seed, idx)
        heldout = out / "heldout_teachers"
        if stage == "evaluate" and (heldout / "index.json").exists():
            _replay_panels(run, heldout, p, data, seed, read(heldout / "index.json"))


def _panel_tracker(run, out, p, data, seed, split):
    from .tracking import track_fit

    stage = out.name
    fit = checked(stagepath(run, seed, "fit") / "receipt.json")["checksum"]
    return track_fit(
        out,
        job_type=f"teacher-{stage}",
        name=f"{data.task}-{stage}-s{seed}",
        config=dict(task=data.task, seed=seed, split=split, data_ids=data.ids),
        total=None,
        signature=digest([p["checksum"], fit, stage, split]),
        step_metric="panel_index",
    )


def _log_panel(logger, index, row):
    keys = (
        "family",
        "method",
        "model_kind",
        "B",
        "radius",
        "ccil_sigma",
        "count",
        "accepted",
        "reliable",
        "coverage",
        "reliable_fraction",
    )
    metrics = {f"panel/{k}": row[k] for k in keys if row.get(k) is not None}
    for key in ("primary_counts", "overlapping_reasons"):
        metrics.update({f"{key}/{k}": v for k, v in row[key].items()})
    logger.log(index, metrics)


def _panel_summary(logger, idx):
    logger.summary(
        {
            "panels": len(idx["panels"]),
            "attempts": len(idx["attempt_files"]),
            **{
                f"conditions/{k}": v
                for k, v in Counter(r["status"] for r in idx["conditions"]).items()
            },
        }
    )


def _replay_panels(run, out, p, data, seed, idx):
    with _panel_tracker(run, out, p, data, seed, idx["split"]) as logger:
        for i, row in enumerate(idx["panels"], 1):
            _log_panel(logger, i, row)
        _panel_summary(logger, idx)


def log_results(run, through):
    """Publish recorded measurements without running an incomplete scientific stage."""
    p = verify_plan(run)
    c = p["config"]
    torch.set_num_threads(c["cpu_threads"])
    data = Data.open(c["task"], p["root"])
    if data.ids != p["data_ids"]:
        raise ValueError("Data differ from the planned inputs")
    with (run / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
        for seed in c["seeds"]:
            parents = {"plan": p["checksum"]}
            for stage in STAGES[: STAGES.index(through) + 1]:
                out = stagepath(run, seed, stage)
                if not (out / "receipt.json").is_file():
                    print(f"{seed} {stage} pending; recorded results end here", flush=True)
                    break
                if stage == "labels":
                    sel = (
                        checked(run / "selection.json")
                        if c["scope"] == "development"
                        else p["selection"]["record"]
                    )
                    parents["selection"] = sel["checksum"]
                record = receipt(out, parents)
                _log_stage_result(run, out, p, data, stage, seed, backfill=True)
                parents[stage] = record["checksum"]


def run_graph(run, through, resume):
    p = verify_plan(run)
    c = p["config"]
    torch.set_num_threads(c["cpu_threads"])
    data = Data.open(c["task"], p["root"])
    if data.ids != p["data_ids"]:
        raise ValueError("Changed original data")
    implementation = code_identity()
    with (run / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for stage in STAGES[: STAGES.index(through) + 1]:
            if stage == "report":
                from .report import build_report

                parents = {
                    str(seed): checked(stagepath(run, seed, "evaluate") / "receipt.json")[
                        "checksum"
                    ]
                    for seed in c["seeds"]
                }
                path = run / "report_receipt.json"
                if resume and path.exists() and checked(path)["parents"] == parents:
                    from .report import validate_report

                    validate_report(run / "report")
                    print(f"report verified {run / 'report/index.html'}", flush=True)
                    continue
                print(build_report(run), flush=True)
                write_json(path, signed(dict(parents=parents)))
                continue
            selection = freeze(run) if stage in ("labels", "students", "evaluate") else None
            for seed in c["seeds"]:
                out = stagepath(run, seed, stage)
                out.mkdir(parents=True, exist_ok=True)
                parents = {"plan": p["checksum"]}
                for prev in STAGES[: STAGES.index(stage)]:
                    parents[prev] = checked(stagepath(run, seed, prev) / "receipt.json")["checksum"]
                if selection:
                    parents["selection"] = selection["checksum"]
                if receipt(out, parents):
                    if not resume:
                        raise ValueError("Existing stage. Use --resume to verify and reuse.")
                    print(f"{seed} {stage} verified", flush=True)
                    continue
                print(f"{seed} {stage} running", flush=True)
                start = time.monotonic()
                event = run / "progress" / str(seed) / (stage + ".json")
                write_json(event, dict(status="running", pid=os.getpid(), start_unix=time.time()))
                try:
                    if stage == "evaluate":
                        result = evaluate(run, out, data, p, seed)
                    else:
                        with physical_budget(0):
                            if stage == "fit":
                                result = fit(run, out, data, p, seed)
                            elif stage == "screen":
                                result = suite(run, out, data, p, seed, "validation")
                            elif stage == "labels":
                                result = suite(
                                    run, out, data, p, seed, "train", selection=selection
                                )
                            elif stage == "students":
                                result = students(run, out, data, p, seed)
                    write_json(out / "index.json", result)
                    write_json(
                        out / "receipt.json",
                        signed(
                            dict(
                                parents=parents,
                                implementation_hash=implementation,
                                files=footprint(out),
                                wall_seconds=time.monotonic() - start,
                                stage=stage,
                                seed=seed,
                                status="completed",
                            )
                        ),
                    )
                    print(f"{seed} {stage} completed", flush=True)
                except BaseException as exc:
                    write_json(
                        event,
                        dict(
                            status="interrupted"
                            if isinstance(exc, KeyboardInterrupt)
                            else "failed",
                            error=type(exc).__name__ + ": " + str(exc),
                        ),
                    )
                    raise
                write_json(event, dict(status="completed"))
                _log_stage_result(run, out, p, data, stage, seed, backfill=False)
        if through == "screen" and c["scope"] == "development":
            print("Selection available via select", flush=True)
