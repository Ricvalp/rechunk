"""Frozen physical evaluation, separate from learned target generation and student fitting."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
import time

import numpy as np

from rechunk.artifacts import digest, file_hash, read, serial, write_json
from rechunk.environments import make_env, verify_branch, verified_demo_env
from rechunk.evaluation.common import phase as archive_phase
from .banks import native_errors, rms, stream, windows
from .data import pendulum_step
from .policies import load_policy


class Branch:
    """Independent physical state with the actual applied commands on the episode clock."""

    def __init__(self, data, eid, t, *, seed=None, verification=None):
        self.data = data
        self.env = None
        self.pend = data.task == "pendulum_recovery"
        self.t0 = t
        self.done = False
        self.termination = "running"
        self.last_contact = False
        if eid is None:
            if self.pend or t != 0:
                raise ValueError("invalid native reset")
            self.env = make_env(data.task, int(seed))
            obs = np.asarray(self.env.reset(int(seed))).copy()
            self.h_obs = [obs]
            self.h_act = []
        else:
            ep = data.episode(eid)
            if self.pend:
                self.state = data.ep_state(eid, t)
            else:
                self.env = verified_demo_env(data.original, eid, t, verification)
                self.last_contact = bool(self.env.sim.n_contact_points)
            self.h_obs = list(ep.obs[: t + 1])
            self.h_act = list(ep.actions[:t])
            if not self.pend:
                self.h_obs[-1] = self.env.state.copy()
        self.poses = [np.asarray(self.h_obs[-1]).copy()]
        self.velocities = [self.velocity()]
        self.contacts = [self.last_contact]
        self.coverage = [None]
        self.intended = []
        self.nominal = []
        self.applied = []
        self.flags = []
        self.calls = []

    @property
    def t(self):
        return self.t0 + len(self.applied)

    def history(self, policy=False):
        return self.data.history_from(self.h_obs, self.h_act, policy=policy)

    def velocity(self):
        return np.array([self.state[1]]) if self.pend else self.env.diagnostic_velocity().copy()

    def issue(self, raw, nominal, bias, active):
        if self.done:
            raise RuntimeError("step after terminal branch")
        actual = self.data.project(nominal + (bias if active else 0.0))
        if self.pend:
            self.state = pendulum_step(self.state, actual)
            obs = self.state[:1].copy()
            contact = False
            coverage = None
            fallen = abs(self.state[0]) >= np.pi / 2
            self.done = fallen or self.t + 1 >= self.data.spec.max_steps
            self.termination = (
                "left_upright_region" if fallen else ("horizon" if self.done else "running")
            )
        else:
            obs, _, self.done, info = self.env.step(actual)
            actual = info["issued_action"]
            contact = bool(info["n_contacts"])
            coverage = float(info["coverage"])
            self.termination = info["termination"] if self.done else "running"
        self.h_obs.append(np.asarray(obs).copy())
        self.h_act.append(np.asarray(actual).copy())
        self.poses.append(self.h_obs[-1])
        self.velocities.append(self.velocity())
        self.contacts.append(contact)
        self.coverage.append(coverage)
        self.intended.append(np.asarray(raw).copy())
        self.nominal.append(np.asarray(nominal).copy())
        self.applied.append(np.asarray(actual).copy())
        self.flags.append(bool(active))
        onset = contact and not self.last_contact
        self.last_contact = contact
        return onset

    def trace(self, begin=None):
        first = self.t0 if begin is None else begin
        j = first - self.t0
        return dict(
            start_step=first,
            steps=list(range(first, self.t + 1)),
            poses=self.poses[j:],
            velocities=self.velocities[j:],
            coverage=self.coverage[j:],
            contacts=self.contacts[j:],
            intended=self.intended[j:],
            nominal_projected=self.nominal[j:],
            applied=self.applied[j:],
            pulse_flags=self.flags[j:],
            calls=[x for x in self.calls if x["t"] >= first],
            termination=self.termination,
        )

    def close(self):
        if self.env is not None:
            self.env.close()


def _draw(policy, branch, seed):
    start = time.perf_counter()
    raw, legal = policy.sample(branch.history(policy=True), seed)
    branch.calls.append(
        dict(
            t=branch.t,
            noise_seed=int(seed),
            latency_ms=(time.perf_counter() - start) * 1000,
            network_evaluations=policy.cfg["M"],
        )
    )
    return raw, legal


def _hold(poses, vel, steps, start, fallen):
    if start is None:
        return dict(
            success=False,
            first_entry=None,
            confirmed_hold_step=None,
            recovery_steps=None,
        )
    count = 0
    entry = None
    confirmation = None
    for p, v, t in zip(poses, vel, steps):
        if t < start:
            continue
        if abs(p[0]) <= 0.02 and abs(v[0]) <= 0.05:
            entry = t if entry is None else entry
            count += 1
            if count == 10 and confirmation is None:
                confirmation = t
        else:
            count = 0
    success = confirmation is not None and not fallen
    return dict(
        success=success,
        first_entry=entry,
        confirmed_hold_step=confirmation,
        recovery_steps=confirmation - start if success else None,
    )


def _outcome(branch, query, pulse, bias, pulse_len, nominal, post_query):
    tr = branch.trace()
    first = tr["start_step"]
    stop = branch.t
    scheduled = int(sum(tr["pulse_flags"]))
    changed = sum(
        np.linalg.norm(np.asarray(x) - u) > 1e-8
        for x, u in zip(tr["applied"], tr["nominal_projected"])
    )
    end = pulse + pulse_len if pulse is not None and stop >= pulse + pulse_len else None
    # Separate nominal whole-episode success from recovery on a scheduled pulse clock.
    start = end if pulse is not None else (query if nominal else None)
    if branch.pend:
        result = _hold(
            tr["poses"],
            tr["velocities"],
            tr["steps"],
            start,
            branch.termination == "left_upright_region",
        )
        nominal_hold = (
            _hold(
                tr["poses"],
                tr["velocities"],
                tr["steps"],
                query,
                branch.termination == "left_upright_region",
            )
            if nominal
            else None
        )
        nominal_success = nominal_hold["success"] if nominal_hold else None
        nominal_points = [i for i, t in enumerate(tr["steps"]) if t >= query]
        nominal_score = (
            float(
                np.mean(
                    [
                        abs(tr["poses"][i][0]) <= 0.02 and abs(tr["velocities"][i][0]) <= 0.05
                        for i in nominal_points
                    ]
                )
            )
            if nominal and nominal_points
            else None
        )
        relevant = [i for i, t in enumerate(tr["steps"]) if start is not None and t >= start]
        fraction = sum(
            abs(tr["poses"][i][0]) <= 0.02 and abs(tr["velocities"][i][0]) <= 0.05 for i in relevant
        )
        score = float(fraction / len(relevant)) if relevant else None
        deviation = float(np.max(np.abs(np.asarray(tr["poses"])[max(0, query - first) :, 0])))
    else:
        vals = [x for x in tr["coverage"][max(0, query - first) :] if x is not None]
        success = branch.termination == "success"
        score = float(max(vals)) if vals else None
        deviation = float(max(1 - x for x in vals)) if vals else None
        nominal_success = success if nominal else None
        nominal_score = score if nominal else None
        nominal_hold = None
        result = dict(
            success=success,
            first_entry=stop if success else None,
            confirmed_hold_step=None,
            recovery_steps=stop - start
            if success and start is not None and stop >= start
            else None,
        )
    if post_query:
        query_native = tr["poses"][query - first]
    else:
        query_native = tr["poses"][0]
    return dict(
        **result,
        nominal_success=nominal_success,
        nominal_score=nominal_score,
        nominal_hold=nominal_hold,
        score=score,
        max_deviation=deviation,
        exposed_commands=scheduled if bias != 0 else 0,
        scheduled_pulse_commands=scheduled,
        nonzero_applied_differences=int(changed),
        pulse_start=pulse,
        pulse_end=end,
        exposure="nominal"
        if bias == 0
        else ("full" if scheduled == pulse_len else ("partial" if scheduled else "unexposed")),
        termination=branch.termination,
        remaining_budget=max(0, branch.data.spec.max_steps - end) if end is not None else None,
        remaining_at_query=max(0, branch.data.spec.max_steps - query),
        censored=result["recovery_steps"] is None,
        query_step=query,
        query_pose=query_native,
        phase=pulse,
        physical_available=True,
    )


def _advance(
    branch,
    policy,
    noise_key,
    *,
    pulse,
    bias_vec,
    pulse_len,
    until=None,
    contact_window=None,
):
    """Advance with task cadence; a Push-T contact trigger takes effect on the next issued command."""
    limit = branch.data.spec.max_steps if until is None else until
    while not branch.done and branch.t < limit:
        t = branch.t
        try:
            raw, projected = _draw(policy, branch, stream(*noise_key, t))
        except FloatingPointError:
            branch.done = True
            branch.termination = "invalid_policy_sample"
            break
        count = policy.cfg["K"] - 1 if branch.pend and t == 1 else policy.cfg["K"]
        for u, base in zip(raw[:count], projected[:count]):
            if branch.done or branch.t >= limit:
                break
            active = pulse is not None and pulse <= branch.t < pulse + pulse_len
            onset = branch.issue(u, base, bias_vec, active)
            if (
                not branch.pend
                and pulse is None
                and onset
                and branch.t >= policy.cfg["K"]
                and not branch.done
                and (contact_window is None or branch.t <= contact_window)
            ):
                pulse = branch.t
                if until is not None:
                    limit = max(limit, pulse + pulse_len)
    return pulse


def _verification(data, e, t, cache):
    if data.task != "pusht":
        return None
    key = (e, t)
    if key not in cache:
        cache[key] = verify_branch(data.original, int(e), int(t))
    return cache[key]


def _prefix(data, e, t, base, noise_key, bias_vec, pulse_len, verification):
    b = Branch(data, e, t, verification=verification)
    try:
        until = t + base.cfg["K"]
        pulse = t if b.pend else None
        pulse = _advance(
            b,
            base,
            noise_key,
            pulse=pulse,
            bias_vec=bias_vec,
            pulse_len=pulse_len,
            until=until,
            contact_window=until,
        )
        return dict(
            **b.trace(),
            exposure_receipt={
                k: v
                for k, v in _outcome(
                    b,
                    t,
                    pulse,
                    float(np.linalg.norm(bias_vec)),
                    pulse_len,
                    not np.any(bias_vec),
                    False,
                ).items()
                if k
                in (
                    "exposure",
                    "exposed_commands",
                    "scheduled_pulse_commands",
                    "nonzero_applied_differences",
                    "remaining_budget",
                    "pulse_start",
                    "pulse_end",
                )
            },
            query_step=b.t,
            query_history=b.history().tolist(),
            pulse_start=pulse,
            complete=not b.done and b.t >= until,
            verified_source=verification,
        )
    finally:
        b.close()


def _replay_prefix(branch, tr):
    for raw, nom, actual, flag in zip(
        tr["intended"], tr["nominal_projected"], tr["applied"], tr["pulse_flags"]
    ):
        bias = np.asarray(actual) - nom
        branch.issue(np.asarray(raw), np.asarray(nom), bias, flag)
    if (
        branch.t != tr["query_step"]
        or not np.allclose(branch.poses, tr["poses"], rtol=0, atol=1e-9)
        or not np.allclose(branch.velocities, tr["velocities"], rtol=0, atol=1e-9)
        or branch.contacts != tr["contacts"]
        or not np.allclose(branch.history(), tr["query_history"], rtol=0, atol=1e-9)
    ):
        raise ValueError("fresh physical replay differs from saved frozen-prefix query")
    branch.calls = list(tr["calls"])


def _cached(out, group, identity, fn):
    key = digest(identity)
    receipt = out / group / (key + ".json")
    if receipt.is_file():
        row = read(receipt)
        if row["parent_signature"] != key or file_hash(out / row["trace"]) != row["trace_hash"]:
            raise ValueError("stale physical evaluation receipt")
        return row
    summary, tr = fn()
    trace = Path("traces") / group / (key + ".json")
    write_json(out / trace, tr)
    row = serial(
        {
            **summary,
            "parent_signature": key,
            "trace": str(trace),
            "trace_hash": file_hash(out / trace),
        }
    )
    write_json(receipt, row)
    return row


def _push_windows(data, split, c, seed):
    # Recorded contact proxy is used for stratification only, then measured contact
    # onset in a verified engine defines pulse exposure and the physical query.
    buckets = defaultdict(lambda: defaultdict(list))
    for e, ts in windows(data, split, c, max(c["B_panel"])).items():
        ep = data.episode(e)
        for t in ts:
            buckets[e][archive_phase("pusht", ep, t)].append(t)
    rng = np.random.default_rng(stream("physical-window-order", split, seed))
    for phases in buckets.values():
        for ts in phases.values():
            rng.shuffle(ts)
    eids = rng.permutation(list(buckets)).tolist()
    count = defaultdict(int)
    out = []
    while len(out) < c["matched_cases"] and any(buckets.values()):
        for e in eids:
            phases = buckets[e]
            if not phases:
                continue
            name = min(phases, key=lambda p: (count[p], p))
            t = phases[name].pop()
            out.append((int(e), int(t), name))
            count[name] += 1
            if not phases[name]:
                del phases[name]
            if len(out) == c["matched_cases"]:
                break
    return out


def _pendulum_eids(data, split, c):
    ids = list(data.split[split])
    limit = c["eval_episode_limit"]
    if split == "test" and c.get("study") != "smoke" and limit < len(ids):
        raise ValueError("final pendulum evaluation must include every held-out group")
    by_group = defaultdict(list)
    for e in ids:
        by_group[data.metadata(e)["group_id"]].append(e)
    groups = sorted(by_group)
    if limit < 2:
        raise ValueError("a pendulum evaluation requires both controllers of each selected group")
    return [int(e) for g in groups[: max(1, limit // 2)] for e in sorted(by_group[g])]


def _rollout_cases(data, c, seed, family):
    split = "test" if c["scope"] == "final" else "validation"
    cases = []
    if data.task == "pendulum_recovery":
        for e in _pendulum_eids(data, split, c):
            for phase in c["eval_phases"]:
                for beta in c["eval_biases"]:
                    for mode in ("matched", "closed_loop"):
                        cases.append(
                            dict(
                                mode=mode,
                                episode_id=e,
                                group_id=data.metadata(e)["group_id"],
                                t=int(phase) if mode == "matched" else 1,
                                scheduled_phase=int(phase),
                                bias=float(beta),
                                reset_seed=None,
                                source_phase=int(phase),
                                nominal_primary=beta == 0
                                and (mode == "matched" or phase == c["eval_phases"][0]),
                            )
                        )
    else:
        for i in range(c["eval_resets"]):
            s = c["eval_seed_final" if split == "test" else "eval_seed_development"] + i
            for mag in (0.0, float(c["pusht_magnitude"])):
                cases.append(
                    dict(
                        mode="closed_loop",
                        episode_id=None,
                        group_id=s,
                        t=0,
                        scheduled_phase=None,
                        bias=mag,
                        reset_seed=s,
                        source_phase=None,
                        nominal_primary=mag == 0,
                    )
                )
        for e, t, ph in _push_windows(data, split, c, seed):
            for mag in (0.0, float(c["pusht_magnitude"])):
                cases.append(
                    dict(
                        mode="matched",
                        episode_id=e,
                        group_id=e,
                        t=t,
                        scheduled_phase=None,
                        bias=mag,
                        reset_seed=None,
                        source_phase=ph,
                        nominal_primary=mag == 0,
                    )
                )
    for d in cases:
        d["case_id"] = digest([data.task, split, family, seed, d])[:20]
    # One case per mode and magnitude, chosen before model outputs or trajectories.
    chosen = {}
    for d in cases:
        k = d["mode"], d["bias"]
        if k not in chosen or d["case_id"] < chosen[k]:
            chosen[k] = d["case_id"]
    for d in cases:
        d["showcase"] = d["case_id"] in chosen.values()
    return cases


def _missing(reason, **values):
    return dict(
        physical_available=False,
        reason=reason,
        success=None,
        score=None,
        exposure="unavailable",
        exposed_commands=None,
        scheduled_pulse_commands=None,
        recovery_steps=None,
        censored=True,
        termination=reason,
        max_deviation=None,
        remaining_budget=None,
        phase=None,
        **values,
    )


def _policy_outcomes(data, c, seed, family, base, policies, out, signature, verifications):
    rows = []
    prefix_rows = []
    for case in _rollout_cases(data, c, seed, family):
        eid, t, bias = case["episode_id"], case["t"], case["bias"]
        matched = case["mode"] == "matched"
        common = (data.task, family, seed, eid, case["reset_seed"])
        angle = np.random.default_rng(stream("pulse-direction", *common, t)).uniform(0, 2 * np.pi)
        direction = (
            np.array([1.0]) if data.action_dim == 1 else np.array([np.cos(angle), np.sin(angle)])
        )
        delta = bias * direction
        verify = _verification(data, eid, t, verifications) if matched else None
        available = not verify or verify["source_a_verified"]
        query = None
        if matched and available:

            def generate_query():
                tr = _prefix(
                    data,
                    eid,
                    t,
                    base,
                    ("matched-frozen-base", *common, t),
                    delta,
                    c["pulse_length"],
                    verify,
                )
                return {
                    **case,
                    "family": family,
                    "physical_available": tr["complete"],
                    "query_step": tr["query_step"],
                    **tr["exposure_receipt"],
                }, tr

            saved = _cached(
                out,
                "matched_prefixes",
                [signature, case, base.checkpoint_hash],
                generate_query,
            )
            query = read(out / saved["trace"])
            prefix_rows.append(saved)
        elif matched:
            prefix_rows.append(
                {
                    **case,
                    "family": family,
                    "physical_available": False,
                    "reason": "source_verification_failed",
                    "verified_source": verify,
                }
            )
        for student, policy in policies:

            def rollout_case():
                reason = None
                if not available:
                    reason = "source_verification_failed"
                elif matched and not query["complete"]:
                    reason = "terminated_before_shared_query"
                if reason:
                    tr = query or dict(verified_source=verify)
                    return {
                        **case,
                        **student,
                        **_missing(reason, verified_source=verify),
                        **(query["exposure_receipt"] if query else {}),
                    }, tr
                b = Branch(data, eid, t, seed=case["reset_seed"], verification=verify)
                try:
                    if matched:
                        _replay_prefix(b, query)
                        q = b.t
                        pulse = query["pulse_start"]
                    else:
                        q = b.t
                        pulse = case["scheduled_phase"]
                    pulse = _advance(
                        b,
                        policy,
                        ("student-decisions", *common, case["mode"], t),
                        pulse=pulse,
                        bias_vec=delta,
                        pulse_len=c["pulse_length"],
                        contact_window=-1 if matched else None,
                    )
                    result = _outcome(b, q, pulse, bias, c["pulse_length"], bias == 0, matched)
                    tr = b.trace()
                    tr.update(
                        query_step=q,
                        pulse_start=pulse,
                        pulse_end=result["pulse_end"],
                        direction=direction,
                        k=c["K"],
                        verified_source=verify,
                    )
                    if matched:
                        tr["prefix_trace"] = saved["trace"]
                    return {
                        **case,
                        **student,
                        **result,
                        "direction": direction,
                        "rollout_steps": b.t - q,
                        "first_step": t,
                        "end_step": b.t,
                        "inference_evaluations": sum(d["network_evaluations"] for d in tr["calls"]),
                        "latency_ms": float(np.mean([d["latency_ms"] for d in tr["calls"]]))
                        if tr["calls"]
                        else None,
                    }, tr
                finally:
                    b.close()

            identity = [
                signature,
                case,
                policy.checkpoint_hash,
                student["condition"],
                student["model_kind"],
            ]
            rows.append(_cached(out, "rollouts", identity, rollout_case))
    return rows, prefix_rows


def _audit_one(data, r, verification, showcase, policies, c, seed):
    e, t, q, b, lf = [int(r[k]) for k in ("episode_id", "t", "q", "B", "L_f")]
    ep = data.episode(e)
    meta = {
        k: r.get(k)
        for k in (
            "id",
            "candidate_id",
            "source_window_id",
            "family",
            "method",
            "model_kind",
            "episode_id",
            "t",
            "q",
            "K",
            "B",
            "H",
            "L_f",
            "accepted",
            "reasons",
            "split",
            "privilege",
        )
    }
    meta.update(
        showcase=showcase,
        group_id=data.metadata(e)["group_id"],
        seed=seed,
        source_phase=archive_phase("pusht", ep, t) if data.task == "pusht" else t,
    )
    tr = dict(
        start_step=q,
        target_step=q + b,
        steps=list(range(q, q + b + lf + 1)),
        expert=ep.obs[q : q + b + lf + 1],
        expert_commands=ep.actions[q : q + b + lf],
        predicted={},
        branches={},
        verification=verification,
        proposed_prefix=r.get("applied_prefix"),
    )
    base_ref = np.asarray([data.history(e, j) for j in tr["steps"]])
    for name, key in (("unchanged", "unchanged_path"), ("teacher", "predicted_path")):
        if r.get(key) is not None:
            h = np.array(r[key])
            d = data.obs_dim
            tr["predicted"][name] = data.norm.decode_obs(h[:, d : 2 * d])

    def unavailable(reason):
        return {
            **meta,
            "physical_available": False,
            "reason": reason,
            "branches": {},
        }, tr

    if r["method"] == "ccil_block_disturbed_action":
        return unavailable("optimized_model_history_has_no_verified_physical_source")
    if verification and not verification["source_a_verified"]:
        return unavailable("source_verification_failed")
    if r.get("applied_prefix") is None:
        return unavailable("no_valid_saved_policy_prefix")
    tr["expert_rejoin_pose"] = ep.obs[q + b]
    tr["replan_steps"] = list(range(q, q + b + lf, c["K"]))
    results = {}
    query_history = None
    query_velocity = None

    def branch(name, block, policy=None):
        nonlocal query_history, query_velocity
        run = Branch(data, e, t, verification=verification)
        try:
            original = name == "recorded_expert"
            prefix = ep.actions[t:q] if original else r["applied_prefix"]
            for a in np.asarray(prefix):
                if run.done:
                    break
                run.issue(a, a, np.zeros_like(a), False)
            if run.done or run.t != q:
                return None, None
            if original:
                pass
            elif query_history is None:
                query_history = run.history()
                query_velocity = run.velocity()
            elif not (
                np.allclose(run.history(), query_history, rtol=0, atol=1e-9)
                and np.allclose(run.velocity(), query_velocity, rtol=0, atol=1e-9)
            ):
                raise ValueError("physical audit query mismatch between methods")
            pred_key = "unchanged_path" if name == "unchanged" else "predicted_path"
            predicted = (
                None
                if original or policy is not None or r.get(pred_key) is None
                else np.asarray(r[pred_key])
            )
            hist = [run.history()]
            schedules = (
                []
                if policy is not None
                else list(np.concatenate((block, ep.actions[q + b : q + b + lf])))
            )
            for j in range(b + lf):
                if run.done:
                    break
                if policy is None:
                    u = nominal = schedules[j]
                else:
                    if j % c["K"] == 0:
                        try:
                            raw, projected = _draw(
                                policy,
                                run,
                                stream(
                                    "same-audit-student-noise",
                                    r["candidate_id"],
                                    j,
                                    seed,
                                ),
                            )
                        except FloatingPointError:
                            run.done = True
                            run.termination = "invalid_policy_sample"
                            break
                    u, nominal = raw[j % c["K"]], projected[j % c["K"]]
                run.issue(u, nominal, np.zeros_like(nominal), False)
                hist.append(run.history())
            n = len(hist) - 1
            trajectory = run.trace(q)
            physical_err = rms(np.asarray(hist) - base_ref[: len(hist)])
            metrics = dict(
                completed_endpoint=n >= b,
                completed_follow=n >= b + lf,
                endpoint_rms=float(physical_err[b]) if n >= b else None,
                endpoint_native=native_errors(data, hist[b], base_ref[b]) if n >= b else {},
                follow_rms=float(np.max(physical_err[b + 1 : b + lf + 1]))
                if lf and n >= b + lf
                else None,
                predicted_endpoint_rms=float(rms(predicted[b] - base_ref[b]))
                if predicted is not None
                else None,
                predicted_follow_rms=float(np.max(rms(predicted[b + 1 :] - base_ref[b + 1 :])))
                if predicted is not None and lf
                else None,
                follow_native={
                    key: float(np.max(x))
                    for key, x in native_errors(
                        data,
                        np.asarray(hist[b + 1 : b + lf + 1]),
                        base_ref[b + 1 : b + lf + 1],
                    ).items()
                }
                if lf and n >= b + lf
                else {},
                endpoint_velocity=trajectory["velocities"][b] if n >= b else None,
                endpoint_coverage=trajectory["coverage"][b] if n >= b else None,
                termination=run.termination,
                end_step=run.t,
            )
            return metrics, trajectory
        finally:
            run.close()

    er, trace = branch("unchanged", np.asarray(r["expert_block"]))
    if er is None:
        return unavailable("terminated_before_shared_query")
    ref_metrics, ref_trace = branch("recorded_expert", np.asarray(r["expert_block"]))
    if ref_trace is not None:
        tr["physical_recorded_expert"] = ref_trace
        tr["physical_recorded_expert_endpoint"] = ref_metrics
    results["unchanged"] = er
    tr["branches"]["unchanged"] = trace
    if r.get("candidate_actions") is not None:
        candidate = np.asarray(r["candidate_actions"])
        if (
            candidate.shape != (b, data.action_dim)
            or not np.isfinite(candidate).all()
            or not np.allclose(data.project(candidate), candidate, rtol=0, atol=1e-8)
        ):
            tr["teacher_reason"] = "invalid_native_candidate"
        else:
            results["teacher"], tr["branches"]["teacher"] = branch("teacher", candidate)
    elif not r["accepted"]:
        tr["teacher_reason"] = "no_candidate_from_solver"
    if showcase:
        for meta_s, p in policies:
            name = "student:" + meta_s["model_kind"] + ":" + meta_s["condition"]
            results[name], tr["branches"][name] = branch(name, None, p)
    if ref_trace is not None and ref_metrics["completed_endpoint"]:
        for metrics in results.values():
            if metrics is not None and metrics["completed_endpoint"]:
                metrics["endpoint_absolute_velocity_error"] = np.abs(
                    np.asarray(metrics["endpoint_velocity"]) - ref_metrics["endpoint_velocity"]
                )
                if data.task == "pusht":
                    metrics["endpoint_absolute_coverage_error"] = abs(
                        metrics["endpoint_coverage"] - ref_metrics["endpoint_coverage"]
                    )
    tr.update(query_history=query_history, query_velocity=query_velocity)
    if data.task == "pusht":
        contact = np.asarray(trace["contacts"][: b + 1], dtype=bool)
        angles = np.asarray(trace["poses"])[: b + 1, 4]
        complete = len(contact) == b + 1
        changes = int(np.count_nonzero(contact[:-1] != contact[1:]))
        angle_range = float(np.rad2deg(np.ptp(np.unwrap(angles))))
        meta.update(
            measured_contact_phase=(
                "unavailable"
                if not complete
                else "transition"
                if changes
                else "sustained_contact"
                if contact.all()
                else "free"
            ),
            contact_observations=len(contact),
            complete_contact_window=complete,
            measured_contact_transitions=changes,
            measured_contact_onsets=int(np.count_nonzero(~contact[:-1] & contact[1:])),
            measured_contact_offsets=int(np.count_nonzero(contact[:-1] & ~contact[1:])),
            measured_angle_range_deg=angle_range,
            rotated_5deg=bool(angle_range >= 5) if complete else None,
            phase_source="independent unchanged physical branch at q through q+B",
        )
        tr["measured_contact_phase_at_query"] = "contact" if contact[0] else "free"
        tr["contact_transition_during_unchanged"] = bool(changes)
    return {**meta, "physical_available": True, "branches": results}, tr


def evaluate_seed(data, config, seed, base_policies, students, attempts, out, device):
    """Write all predeclared physical branches, including unavailable cases and early stops."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    split = "test" if config["scope"] == "final" else "validation"
    if any(
        r["split"] != split or r["episode_id"] not in data.split[split] or r["data_ids"] != data.ids
        for r in attempts
    ):
        raise ValueError("teacher physical audit cohort differs from declared held-out source")
    base = {f: load_policy(data, p, device) for f, p in base_policies.items()}
    active = defaultdict(list)
    for r in students:
        p = load_policy(data, r["checkpoint"], device)
        if p.cfg["family"] != r["family"]:
            raise ValueError("policy family and evaluation row disagree")
        active[r["family"]].append(
            (
                dict(
                    condition=r["condition"],
                    family=r["family"],
                    model_kind=r["model_kind"],
                    checkpoint_hash=p.checkpoint_hash,
                    training_updates=p.manifest["steps"],
                    original_draws=p.manifest["original_targets"],
                    synthetic_draws=p.manifest["synthetic_targets"],
                    unique_labels=p.manifest["unique_labels_seen"],
                    M=p.cfg["M"],
                ),
                p,
            )
        )
    for f, p in base.items():
        if p.cfg["family"] != f or p.manifest["training_data"] != "original_only":
            raise ValueError(
                "physical queries require a frozen demonstration-only proposer of the specified family"
            )
    signature = digest(
        [
            "physical-evaluation-v1",
            file_hash(__file__),
            seed,
            data.ids,
            config,
            {k: p.checkpoint_hash for k, p in base.items()},
            [(m, p.checkpoint_hash) for ps in active.values() for m, p in ps],
        ]
    )
    verifications = {}
    rollouts = []
    matched_prefixes = []
    for f, p in base.items():
        rows, prefixes = _policy_outcomes(
            data, config, seed, f, p, active[f], out, signature, verifications
        )
        rollouts.extend(rows)
        matched_prefixes.extend(prefixes)
    showcases = {}
    for r in attempts:
        k = r["family"]
        w = r["source_window_id"]
        key = digest(["audit-showcase", seed, w])
        if k not in showcases or key < showcases[k][0]:
            showcases[k] = (key, w)
    audits = []
    for r in attempts:
        verify = (
            None
            if r["method"] == "ccil_block_disturbed_action"
            else _verification(data, r["episode_id"], r["t"], verifications)
        )
        show = r["source_window_id"] == showcases[r["family"]][1]

        def audit():
            return _audit_one(data, r, verify, show, active[r["family"]], config, seed)

        audits.append(_cached(out, "audits", [signature, digest(r), show], audit))
    return write_json(
        out / "evaluation.json",
        dict(
            task=data.task,
            seed=seed,
            scope=config["scope"],
            split=split,
            data_ids=data.ids,
            source_kind="physical_evaluation_only",
            parent_signature=signature,
            rollouts=rollouts,
            audits=audits,
            matched_prefixes=matched_prefixes,
            command_protocol="Reverse normalization gives raw intended action. Project into the native legal set to obtain the nominal policy command, add the scheduled physical bias and project the issued command again. Histories use actual applied commands.",
            matched_rule="Push-T: balanced recorded proxy phase and source episode; trigger on measured onset within the first frozen K commands and continue the frozen policy until the four-command pulse ends. Retain unexposed cases. Pendulum: every selected source group, signed bias and fixed pulse phase.",
            score_metric="post-pulse goal-region occupancy fraction"
            if data.task == "pendulum_recovery"
            else "peak native overlap",
            deviation_metric="maximum absolute angle (rad)"
            if data.task == "pendulum_recovery"
            else "maximum overlap deficit",
            showcase_rule="smallest stable case ID by mode/magnitude for students; smallest independently hashed source window per proposer family for teacher comparisons",
        ),
    )
