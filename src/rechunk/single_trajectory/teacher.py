"""Immutable one-demo queries, endpoint-preserving geometric labels and controls."""

from collections import Counter
from pathlib import Path
import numpy as np
import torch

from rechunk.artifacts import digest, file_hash, serial
from rechunk.geometric.banks import Case, Support, array, native_errors, vector
from rechunk.geometric.protocol import checked
from rechunk.geometric.solvers import solve
from .policy import demo_identity, fit_proposer, load_student, student_dir
from .protocol import immutable, stream
from .teacher_audit import audit_case, caps, within


def _cache(path, signature, body):
    if path.exists():
        r = checked(path)
        if r["signature"] != signature:
            raise ValueError(f"Scientific inputs changed at {path}")
        return r
    return immutable(path, serial(dict(signature=signature, **body())))


def _paths(run, pilot, diagnostic):
    return student_dir(run, diagnostic) / ("pilot" if pilot else "augmentation")


def candidate_bank(run_dir, pool, demo, config, device="cpu", *, pilot, diagnostic=False):
    c = config
    ep = demo.episode(pool.demo_id)
    H, K, Lf, B = c["H"], c["K"], c["L_f"], max(c["B_panel"])
    times = np.arange(1, min(len(ep.actions), len(ep.obs) - 1) - K - max(H, B + Lf) + 1, dtype=int)
    n = c["pilot_candidates" if pilot else "train_candidates"]
    if not len(times) or n < 1:
        raise ValueError("No complete single-demo candidate or invalid candidate count")
    path = _paths(run_dir, pilot, diagnostic) / "candidates.json"
    ckpt = fit_proposer(run_dir, pool, demo, c, device)
    proposer = load_student(pool, demo, ckpt, device)
    parent = demo_identity(pool, demo)
    signature = digest(
        [
            "natural_prefix_v1",
            file_hash(__file__),
            parent,
            c,
            proposer.checkpoint_hash,
            pilot,
            diagnostic,
        ]
    )

    def make():
        rng = np.random.default_rng(stream(c["seed"], "candidate_times", pilot))
        starts = np.concatenate(
            [rng.permutation(times) for _ in range((n + len(times) - 1) // len(times))]
        )[:n]
        rows = []
        for idx, t in enumerate(starts):
            e = pool.demo_id
            t = int(t)
            q = t + K
            seed = stream(c["seed"], "policy_chunk_noise", pilot, idx)
            noise = np.random.default_rng(seed).standard_normal((1, H, 2), dtype=np.float32)[0]
            h = demo.history(e, t)
            try:
                raw, issued = proposer.sample(h, seed)
            except FloatingPointError:
                raw = issued = None
            rows.append(
                dict(
                    id=digest([parent, proposer.checkpoint_hash, pilot, idx, t, seed])[:24],
                    episode_id=e,
                    t=t,
                    q=q,
                    sample_index=idx,
                    noise_seed=seed,
                    noise=noise,
                    history=h,
                    intended_chunk=raw,
                    issued_chunk=issued,
                    applied_prefix=None if issued is None else issued[:K],
                    expert_prefix=ep.actions[t:q],
                    recorded_query=demo.history(e, q),
                    prefix_deviation_px=None
                    if issued is None
                    else np.linalg.norm(issued[:K] - ep.actions[t:q], axis=1),
                )
            )
        selected = sorted([r["id"] for r in rows], key=lambda i: digest(["audit", i]))[
            : c["teacher_audit_cases"]
        ]
        return dict(
            diagnostic=diagnostic,
            pilot=pilot,
            policy_hash=proposer.checkpoint_hash,
            identity=parent,
            H=H,
            K=K,
            L_f=Lf,
            screen_B=B,
            audit_ids=selected,
            rows=rows,
        )

    _cache(path, signature, make)
    return path


def _attempt(pool, model, row, B, c, method, support):
    if c.get("action_metric", "identity") != "identity":
        raise ValueError("Primary single-demo teacher requires R=I")
    ep = pool.episode(row["episode_id"])
    H, K, Lf = c["H"], c["K"], c["L_f"]
    q = row["q"]
    horizon = max(H, B + Lf)
    if (
        row["episode_id"] != pool.demo_id
        or q != row["t"] + K
        or row["t"] < 1
        or q + horizon > min(len(ep.actions), len(ep.obs) - 1)
        or not np.array_equal(ep.actions[row["t"] : q], row["expert_prefix"])
    ):
        raise ValueError("Incorrect teacher demonstration or native clock")
    out = dict(
        id=row["id"],
        episode_id=pool.demo_id,
        q=q,
        B=B,
        K=K,
        H=H,
        L_f=Lf,
        method=method,
        model_hash=model.checkpoint_hash,
        accepted=False,
        candidate_actions=None,
        label=None,
        solver=None,
        outside_prefix_domain=True,
    )
    if row["applied_prefix"] is None:
        return {**out, "reasons": ["invalid_proposal"]}
    if not np.array_equal(row["applied_prefix"], np.asarray(row["issued_chunk"])[:K]):
        raise ValueError("Stored prefix differs from actually issued commands")
    outside = np.max(row["prefix_deviation_px"]) > max(c["domain"]["prefix_magnitudes_px"])
    case = Case(pool, model, row, B, c, "expanded_dynamics", {}, support, model.checkpoint_hash)
    if not np.array_equal(array(case.R), np.eye(2 * B)):
        raise ValueError("Only identity R is supported")
    p = case.p
    flags = []

    def check(ok, name):
        if not ok:
            flags.append(name)

    check(not outside, "prefix_outside_validated_domain")
    if any(not torch.isfinite(x).all() for x in (p.he, p.hq, p.y)):
        return {**out, "reasons": [*flags, "nonfinite_model"]}
    # Keep model and recorded anchors separate. Roll the entire demonstration
    # continuation and diagnostic tail from their respective predicted queries.
    u = vector(pool.norm.action(ep.actions[q : q + horizon]))
    with torch.no_grad():
        pe, em = case.path(p.h0, case.pe)
        _, lm = case.path(p.h0, case.ppi)
        path, rm = case.path(p.he, u)
        base, bm = case.path(p.hq, u)
    refs = np.stack([pool.history(pool.demo_id, q + j) for j in range(horizon + 1)])
    out.update(
        outside_prefix_domain=bool(outside),
        predicted_query=array(p.hq),
        expert_query=array(p.he),
        expert_target=array(p.y),
        recorded_query=refs[0],
        recorded_target=refs[B],
        unchanged_path=array(base),
        expert_path=array(path),
        metrics=case.metrics,
    )
    margins = dict(expert_prefix=em, learner_prefix=lm, expert_replay=rm)
    check(
        all(v >= -1e-12 for m in margins.values() for v in m.values()),
        "prefix_or_expert_support_domain",
    )
    reasons = sorted({0, B, H, B + Lf})
    replay = {str(j): native_errors(pool, array(path[j]), refs[j]) for j in reasons}
    prefix_ref = np.stack([pool.history(pool.demo_id, row["t"] + j) for j in range(K + 1)])
    prefix_err = native_errors(pool, array(pe), prefix_ref)
    expert_e = native_errors(pool, array(path), refs)

    def reliable_tail(err, first, final):
        return all(
            within({k: v[j] for k, v in err.items()}, caps(c, j > H))
            for j in range(first, final + 1)
        )

    check(
        within({k: np.max(v) for k, v in prefix_err.items()}, caps(c))
        and reliable_tail(expert_e, 0, horizon),
        "expert_replay_native_caps",
    )
    # Screen each candidate without contacting the simulator. Still measure both
    # solver outcomes on finite legal draws, including out-of-domain diagnostics.
    sol = solve(p, method, settings=c.get("solver", {}))
    if method == "continuation":
        # A supported query at each end of the prescribed path does not imply
        # that the K-step intermediate source rollouts are supported.
        levels = sorted(
            {float(r["s"]) for r in sol["trace"] if r.get("accepted")}
            | set(c["domain"].get("interpolation_fractions", []))
        )
        source_margins = {}
        for level in levels:
            _, mid = case.path(p.h0, case.pe + level * (case.ppi - case.pe))
            source_margins[str(level)] = mid
        check(
            all(v >= -1e-12 for m in source_margins.values() for v in m.values()),
            "interpolated_prefix_support_domain",
        )
        out["interpolated_prefix_margins"] = source_margins
    tol = sol["endpoint_tolerance"]
    base_err = array(base[B]) - array(p.y)
    original = np.linalg.norm(base_err)
    check(np.max(np.abs(base_err)) > tol, "already_adequate")
    check(sol["success"], sol["status"])
    out.update(
        solver=sol,
        baseline_endpoint_l2=original,
        replay_native=replay,
        expert_prefix_native=prefix_err,
        expert_path_native=expert_e,
        unchanged_margins=bm,
        tolerance=tol,
    )
    raw = sol["U"] if sol["success"] else sol.get("trial_U")
    if raw is not None:
        native = array(pool.norm.decode_action(vector(raw)))
        legal = (
            np.isfinite(native).all()
            and native.shape == (B, 2)
            and np.array_equal(native, np.clip(native, 0, 512))
        )
        check(legal, "illegal_candidate_actions")
        if legal:
            v = vector(pool.norm.action(native))
            tr, m = case.path(p.hq, torch.cat([v, u[B:]]))
            edit, _ = case.margins(p.hq, v)
            margins.update(corrected_recovery=edit, corrected_full=m)
            check(
                all(x >= -1e-12 for x in (*edit.values(), *m.values())),
                "correction_or_suffix_bounds_support",
            )
            delta = array(tr) - array(path)
            error = delta[B]
            check(np.max(np.abs(error)) <= tol, "post_native_endpoint")
            check(
                original > 0 and np.linalg.norm(error) <= (1 - c["min_improvement"]) * original,
                "insufficient_improvement",
            )
            err = native_errors(pool, array(tr), refs)
            check(reliable_tail(err, B, horizon), "recorded_full_or_follow_native_caps")
            check(np.abs(delta[B:]).max() <= tol, "full_or_follow_model_residual")
            out.update(
                candidate_actions=native,
                predicted_path=array(tr),
                endpoint_l2=np.linalg.norm(error),
                endpoint_inf=np.abs(error).max(),
                corrected_recorded_native=err,
                follow_residual_inf=np.abs(delta[B:]).max(),
            )
            if not flags:
                target = np.concatenate([native, ep.actions[q + B : q + H]])
                if target.shape != (H, 2):
                    raise ValueError("Wrong length H label")
                out.update(
                    accepted=True,
                    label=dict(
                        id=row["id"],
                        episode_id=pool.demo_id,
                        q=q,
                        history=array(p.hq),
                        target=target,
                    ),
                )
    out.update(margins=margins, model_transitions=case.model_transitions, reasons=flags)
    return out


def _evaluate(run, pool, demo, c, B, pilot, diagnostic, candidates, path, gate):
    from .model import load_teacher

    support = Support(pool, c)
    model = load_teacher(pool, path)
    base = _paths(run, pilot, diagnostic) / f"B{B}"
    key = digest(
        [
            candidates["checksum"],
            scope_identity(pool, demo, c),
            gate["checksum"],
            B,
            diagnostic,
            model.checkpoint_hash,
            support.record,
        ]
    )
    provenance = dict(
        world_model_hash=model.checkpoint_hash,
        readiness_hash=gate["checksum"],
        candidates_hash=candidates["checksum"],
        B=B,
        diagnostic=diagnostic,
        dynamics_support=support.record,
    )
    by_method = {}
    for method in ["continuation", "direct"]:
        items = []
        audits = []
        cids = []
        labels = []
        for row in candidates["rows"]:
            rid = row["id"]
            r = _cache(
                base / method / (rid + ".json"),
                digest([key, method, rid]),
                lambda: _attempt(pool, model, row, B, c, method, support),
            )
            # Keep full solver traces on disk; a full bank can contain hundreds
            # of large Jacobian/corrector histories.
            items.append(
                dict(
                    id=rid,
                    reasons=r["reasons"],
                    checksum=r["checksum"],
                    model_transitions=r.get("model_transitions", 0),
                    solver=(
                        {k: r["solver"][k] for k in ("status", "work")}
                        if r["solver"] is not None
                        else None
                    ),
                )
            )
            if r["accepted"]:
                cids.append(rid)
                labels.append(r["label"])
            if rid in candidates["audit_ids"]:
                a = _cache(
                    base / "audit" / method / (rid + ".json"),
                    digest([r["checksum"], key, "physical_audit"]),
                    lambda: audit_case(pool, row, r, c),
                )
                audits.append(
                    {
                        k: a[k]
                        for k in (
                            "id",
                            "checksum",
                            "status",
                            "physical_useful",
                            "deployment_relevant",
                            "native_steps",
                        )
                    }
                )
        rejected = Counter(reason for item in items for reason in item["reasons"])
        severity = {
            row["id"]: max(row["prefix_deviation_px"]) if row["prefix_deviation_px"] else None
            for row in candidates["rows"]
        }
        diagnostic_keys = ("physical_useful", "deployment_relevant")
        audit_counts = {k: sum(a[k] for a in audits) for k in diagnostic_keys}
        work = Counter()
        for r in items:
            if r["solver"]:
                work.update(
                    {k: v for k, v in r["solver"]["work"].items() if isinstance(v, (float, int))}
                )
        by_method[method] = dict(
            labels=labels,
            accepted_ids=cids,
            attempts=len(items),
            accepted=len(cids),
            coverage=len(cids) / len(items),
            rejection_reasons=dict(rejected),
            solver_statuses=dict(
                Counter(r["solver"]["status"] if r["solver"] else "not_run" for r in items)
            ),
            accepted_severity_px=[severity[k] for k in cids],
            all_severity_px=list(severity.values()),
            solver_work=dict(work),
            total_model_transitions=sum(a.get("model_transitions", 0) for a in items),
            audited=len(audits),
            audit_statuses=dict(Counter(a["status"] for a in audits)),
            audit_counts=audit_counts,
            physical_native_steps=sum(a["native_steps"] for a in audits),
            attempt_hashes={r["id"]: r["checksum"] for r in items},
            audit_hashes={a["id"]: a["checksum"] for a in audits},
        )
    return immutable(base / "index.json", serial(dict(**provenance, methods=by_method)))


def scope_identity(pool, demo, c):
    shared = Path(__file__).parents[1] / "geometric"
    return digest(
        [
            demo_identity(pool, demo),
            c,
            file_hash(__file__),
            file_hash(Path(__file__).with_name("teacher_audit.py")),
            file_hash(shared / "solvers.py"),
            file_hash(shared / "banks.py"),
        ]
    )


def _check_candidates(run, pool, demo, c, pilot, diagnostic):
    path = _paths(run, pilot, diagnostic) / "candidates.json"
    r = checked(path)
    source = checked(Path(run) / "proposer/manifest.json")
    if (
        r["identity"] != demo_identity(pool, demo)
        or r["diagnostic"] != diagnostic
        or r["pilot"] != pilot
        or source["checkpoint_hash"] != r["policy_hash"]
        or file_hash(Path(run) / "proposer/policy.pt") != r["policy_hash"]
        or r["signature"]
        != digest(
            [
                "natural_prefix_v1",
                file_hash(__file__),
                r["identity"],
                c,
                r["policy_hash"],
                pilot,
                diagnostic,
            ]
        )
    ):
        raise ValueError("Wrong candidate pool, proposer, configuration or diagnostic scope")
    return r


def _gate(run, pool, c, B, diagnostic):
    from .readiness import authorize

    return authorize(pool, Path(run) / "world", c, B, diagnostic=diagnostic)


def teacher_pilot(run_dir, pool, demo, config, *, diagnostic=False):
    c = config
    candidates = _check_candidates(run_dir, pool, demo, c, True, diagnostic)
    eligible = []
    panel = {}
    for B in c["B_panel"]:
        # Verify the full frozen receipt in both modes. Only an explicit gate
        # rejection can be recorded as non-admission; corruption must raise.
        diagnostic_path, gate = _gate(run_dir, pool, c, B, True)
        try:
            path, _ = _gate(run_dir, pool, c, B, False)
            ready = True
        except PermissionError:
            ready = False
            if not diagnostic:
                panel[str(B)] = dict(
                    status="blocked_unready", readiness_hash=gate["checksum"], eligible=False
                )
                continue
            path = diagnostic_path
        index = _evaluate(run_dir, pool, demo, c, B, True, diagnostic, candidates, path, gate)
        s = index["methods"]["continuation"]
        n = s["audited"]
        counts = s["audit_counts"]
        ok = bool(
            ready
            and n >= c.get("pilot_min_audits", 8)
            and s["coverage"] >= c["pilot_min_coverage"]
            and counts["deployment_relevant"] >= c.get("pilot_min_relevance", 0.95) * n
            and counts["physical_useful"] >= c["pilot_min_physical_win_rate"] * n
            and s["accepted"] > 0
        )
        if ok:
            eligible.append(B)
        panel[str(B)] = dict(
            status="evaluated",
            world_ready=ready,
            eligible=ok,
            index_hash=index["checksum"],
            readiness_hash=gate["checksum"],
            coverage=s["coverage"],
            audited=n,
            **counts,
        )
    selected = min(eligible) if eligible else None
    status = "eligible" if eligible else "no_eligible_horizon"
    if diagnostic and selected is None:
        selected = min(c["B_panel"])
        status = "diagnostic_fallback_unvalidated"
    path = _paths(run_dir, True, diagnostic) / "selection.json"
    immutable(
        path,
        dict(
            scope=scope_identity(pool, demo, c),
            candidate_hash=candidates["checksum"],
            diagnostic=diagnostic,
            selected_B=selected,
            status=status,
            by_B=panel,
            rule="smallest eligible B",
        ),
    )
    return path


def _paired_datasets(ep, methods, H):
    a, d = ({r["id"]: r for r in methods[k]["labels"]} for k in ("continuation", "direct"))
    for i in a.keys() & d.keys():
        if a[i]["history"] != d[i]["history"] or a[i]["q"] != d[i]["q"]:
            raise ValueError("Successful methods disagree on their common query")

    def unchanged(r):
        return {**r, "target": ep.actions[r["q"] : r["q"] + H].tolist()}

    ids = sorted(a)
    common = sorted(a.keys() & d.keys())
    datasets = {
        "unchanged": [unchanged(a[i]) for i in ids],
        "continuation": [a[i] for i in ids],
        "direct": [d[i] for i in sorted(d)],
        "unchanged_common": [unchanged(a[i]) for i in common],
        "continuation_common": [a[i] for i in common],
        "direct_common": [d[i] for i in common],
    }
    return {"fm_single_demo_" + k: v for k, v in datasets.items()}


def _frozen(run, pool, demo, c, diagnostic):
    s = checked(_paths(run, True, diagnostic) / "selection.json")
    pilot = _check_candidates(run, pool, demo, c, True, diagnostic)
    if (
        s["scope"] != scope_identity(pool, demo, c)
        or s["diagnostic"] != diagnostic
        or s["candidate_hash"] != pilot["checksum"]
    ):
        raise ValueError("Wrong teacher pilot lineage")
    B = s["selected_B"]
    if B is None:
        raise PermissionError(
            "Pilot found no ready, physically useful horizon; see pilot/selection.json"
        )
    path, gate = _gate(run, pool, c, B, diagnostic)
    row = s["by_B"][str(B)]
    if not diagnostic and (s["status"] != "eligible" or not row["eligible"]):
        raise PermissionError("No production-authorized horizon")
    if (
        gate["checksum"] != row["readiness_hash"]
        or checked(_paths(run, True, diagnostic) / f"B{B}" / "index.json")["checksum"]
        != row["index_hash"]
    ):
        raise ValueError("Frozen pilot or world-model readiness changed")
    return s, path, gate


def generate_labels(run_dir, pool, demo, config, *, diagnostic=False):
    s, path, gate = _frozen(run_dir, pool, demo, config, diagnostic)
    candidates = _check_candidates(run_dir, pool, demo, config, False, diagnostic)
    B = s["selected_B"]
    index = _evaluate(run_dir, pool, demo, config, B, False, diagnostic, candidates, path, gate)
    ep = demo.episode(pool.demo_id)
    bank = _paths(run_dir, False, diagnostic) / "labels.json"
    immutable(
        bank,
        dict(
            diagnostic=diagnostic,
            scope=s["scope"],
            selection_hash=s["checksum"],
            candidates_hash=candidates["checksum"],
            model_hash=index["world_model_hash"],
            gate_hash=gate["checksum"],
            index_hash=index["checksum"],
            datasets=_paired_datasets(ep, index["methods"], config["H"]),
        ),
    )
    validate_label_bank(run_dir, pool, demo, config, diagnostic)
    return bank


def validate_label_bank(run, pool, demo, c, diagnostic):
    s, _, gate = _frozen(run, pool, demo, c, diagnostic)
    candidates = _check_candidates(run, pool, demo, c, False, diagnostic)
    B = s["selected_B"]
    base = _paths(run, False, diagnostic)
    bank = checked(base / "labels.json")
    ix = checked(base / f"B{B}" / "index.json")
    if any(
        [
            bank["scope"] != s["scope"],
            bank["selection_hash"] != s["checksum"],
            bank["diagnostic"] != diagnostic,
            bank["candidates_hash"] != candidates["checksum"],
            bank["gate_hash"] != gate["checksum"],
            ix["checksum"] != bank["index_hash"],
            ix["readiness_hash"] != gate["checksum"],
            ix["candidates_hash"] != candidates["checksum"],
            ix["diagnostic"] != diagnostic,
            ix["world_model_hash"] != bank["model_hash"],
        ]
    ):
        raise ValueError("Wrong label bank, audit scope, or frozen world-model parents")
    ep = demo.episode(pool.demo_id)
    H = c["H"]
    rows = {r["id"]: r for r in candidates["rows"]}
    for m, method in ix["methods"].items():
        accepted = []
        for rid, row in rows.items():
            attempt = checked(base / f"B{B}" / m / (rid + ".json"))
            if (
                attempt["checksum"] != method["attempt_hashes"][rid]
                or attempt["model_hash"] != bank["model_hash"]
            ):
                raise ValueError("Teacher attempt and frozen model differ")
            if not attempt["accepted"]:
                continue
            r = attempt["label"]
            q = row["q"]
            if (
                r["id"] != rid
                or r["episode_id"] != pool.demo_id
                or r["q"] != q
                or not attempt["solver"]["success"]
                or attempt["reasons"]
                or r["history"] != attempt["predicted_query"]
                or not np.allclose(
                    r["history"][-2:],
                    pool.norm.action(np.array(row["applied_prefix"][-1])),
                    atol=1e-12,
                    rtol=0,
                )
                or not np.array_equal(r["target"][:B], attempt["candidate_actions"])
                or not np.array_equal(np.asarray(r["target"])[B:], ep.actions[q + B : q + H])
            ):
                raise ValueError("Wrong learner query, native endpoint, correction or suffix")
            accepted.append(r)
        if accepted != method["labels"]:
            raise ValueError("Label index differs from accepted attempts")
    if bank["datasets"] != _paired_datasets(ep, ix["methods"], H):
        raise ValueError("Wrong pairwise control or accepted cohort")
    return bank
