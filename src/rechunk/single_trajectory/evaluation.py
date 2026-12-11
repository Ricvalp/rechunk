"""One-demo physical policy evaluation. Targets, model states and solver are absent at inference."""

from collections import defaultdict

import numpy as np

from rechunk.accounting import physical_budget
from rechunk.artifacts import digest, file_hash
from rechunk.geometric.protocol import checked

from .protocol import immutable, stream


def wrapped(x):
    return np.arctan2(np.sin(x), np.cos(x))


def phase_times(episode, settings, split):
    """Choose by measured phase metadata before policy results; alternate clocks across splits."""
    length = len(episode.actions)
    if episode.contacts is None or np.any(np.asarray(episode.contacts) < 0):
        raise ValueError("Phase selection requires verified contact observations")
    contact = np.asarray(episode.contacts).reshape(-1).astype(bool)
    rotation = np.abs(wrapped(np.diff(episode.obs[:, 4]))) * 180 / np.pi
    by = defaultdict(list)
    for t in range(1, length - settings["pulse_len"] - settings["dwell"]):
        cs = contact[t : t + settings["pulse_len"] + 1]
        earlier = contact[:t]
        if earlier.any() and not cs[0] and cs[1:].any():
            by["recontact"].append(t)
        elif rotation[t : t + settings["pulse_len"]].sum() >= 3:
            by["rotation"].append(t)
        elif cs.all():
            by["sustained_contact"].append(t)
        elif not earlier.any() and not cs.any():
            by["pre_contact"].append(t)
    phases = {}
    for phase, ts in by.items():
        # Alternate a stable hash ordering so even a sparse phase has an explicit missing split.
        ranked = sorted(ts, key=lambda t: stream("one-demo-phase", phase, t))
        candidates = ranked[0 if split == "development" else 1 :: 2]
        if candidates:
            phases[phase] = candidates[: settings["clocks_per_phase"]]
    return phases


def eval_manifest(pool, cfg, directory, split, *, contact_audit=None):
    if split not in ("development", "final"):
        raise ValueError("Invalid evaluation split")
    e = cfg["evaluation"]
    ep = pool.episode(pool.demo_id)
    if cfg.get("contact_sensor") == "pusher_T":
        if contact_audit is None:
            raise ValueError(
                "Phase selection requires the independent pusher–T contact audit"
            )
        from types import SimpleNamespace

        verified = contact_audit["demo"]
        flags = verified["object_contacts"][: len(ep.obs)]
        if len(flags) != len(ep.obs):
            raise ValueError("Incomplete object-contact demonstration clock")
        clocks = phase_times(
            SimpleNamespace(obs=ep.obs, actions=ep.actions, contacts=flags), e, split
        )
        if clocks != verified["phase_clocks"][split]:
            raise ValueError("Independent object-contact phase assignment disagrees")
    else:
        clocks = phase_times(ep, e, split)
    # Reserve disjoint directions per phase and a separate extrapolation panel for final.
    mags = list(e["magnitudes"])
    if split == "final":
        mags += list(e["extrapolation_magnitudes"])
    cases = []
    for phase, times in sorted(clocks.items()):
        for t in times:
            for j in range(e["directions"]):
                seed = stream(e["seed"], split, phase, t, j)
                rng = np.random.default_rng(seed)
                phi = (2 * np.pi * (j + float(rng.uniform(0.05, 0.95)))) / e[
                    "directions"
                ]
                for mag in mags:
                    if mag == 0 and j:
                        continue
                    for mode in ("matched", "closed_loop"):
                        values = {
                            "split": split,
                            "phase": phase,
                            "t": t,
                            "direction_index": j,
                            "direction": [np.cos(phi), np.sin(phi)],
                            "seed": seed,
                            "mode": mode,
                            "magnitude": mag,
                            "domain": "extrapolation"
                            if mag not in e["magnitudes"]
                            else "nominal"
                            if mag == 0
                            else "interpolation",
                        }
                        cases.append(
                            dict(
                                **values,
                                id=digest([pool.ids, pool.demo_id, values])[:24],
                            )
                        )
    return immutable(
        directory / "perturbations.json",
        {
            "version": 1,
            "split": split,
            "data_ids": pool.ids,
            "demo_id": pool.demo_id,
            "reference_observations": ep.obs,
            "phase_evidence": contact_audit["checksum"] if contact_audit else None,
            "settings": e,
            "clocks": clocks,
            "cases": cases,
            "unavailable_phases": sorted(
                {"pre_contact", "sustained_contact", "rotation", "recontact"}
                - clocks.keys()
            ),
        },
    )


def recovery(poses, steps, absolute_reference, after, spec):
    """A dwell follows one contiguous reference segment and cannot return to a past phase."""
    poses = np.asarray(poses)
    steps = np.asarray(steps)
    ref = np.asarray(absolute_reference)
    caps = spec["caps"]
    dwell = spec["dwell"]
    lag = spec["phase_window"]
    for end in range(dwell, len(poses)):
        begin = end - dwell + 1
        if steps[begin] < after:
            continue
        candidates = range(
            max(after, int(steps[begin]) - lag, 1),
            min(len(ref) - dwell, int(steps[begin]) + lag) + 1,
        )
        for anchor in candidates:
            a = poses[begin - 1 : end + 1]
            b = ref[anchor - 1 : anchor + dwell]
            pos = a[1:, :2] - b[1:, :2]
            block = a[1:, 2:4] - b[1:, 2:4]
            angle = wrapped(a[1:, 4] - b[1:, 4])
            motion = np.diff(a[:, :4], axis=0) - np.diff(b[:, :4], axis=0)
            spin = wrapped(wrapped(np.diff(a[:, 4])) - wrapped(np.diff(b[:, 4])))
            if (
                np.max(np.linalg.norm(pos, axis=1)) <= caps["pusher_px"]
                and np.max(np.linalg.norm(block, axis=1)) <= caps["block_px"]
                and np.max(np.abs(np.rad2deg(angle))) <= caps["angle_deg"]
                and np.max(np.linalg.norm(motion.reshape(-1, 2), axis=1))
                <= caps["motion_px_per_tick"]
                and np.max(np.abs(np.rad2deg(spin))) <= caps["spin_deg_per_tick"]
            ):
                return {
                    "recovered": True,
                    "entry_step": int(steps[begin]),
                    "confirmed_step": int(steps[end]),
                    "recovery_steps": int(steps[end]) - after,
                    "matched_reference_start": anchor,
                    "censored": False,
                }
    return {
        "recovered": False,
        "entry_step": None,
        "confirmed_step": None,
        "recovery_steps": None,
        "matched_reference_start": None,
        "censored": True,
    }


def rollout(pool, policy, case, cfg, student_seed):
    e = cfg["evaluation"]
    eid = pool.demo_id
    ep = pool.episode(eid)
    try:
        env = pool.restore(eid, 0)
    except (ValueError, RuntimeError) as exc:
        return {
            "unreplayable": True,
            "error": str(exc),
            "exposure": "unreplayable",
            "success": None,
            "recovered": None,
            "poses": [],
            "steps": [],
            "issued": [],
        }
    try:
        if env.steps != 0:
            raise ValueError("initial restoration didn't reproduce the native clock")
        end_pulse = case["t"] + e["pulse_len"]
        matched = case["mode"] == "matched"
        instrument = None
        if cfg.get("contact_sensor") == "pusher_T":
            from .collision_audit import ObjectContacts

            instrument = ObjectContacts(env)
        advance = instrument.step if instrument else env.step
        walls = [False]
        states = [env.state.copy()]
        actual = []
        intended = []
        nominal = []
        offsets = []
        active = []
        contacts = [bool(env.sim.n_contact_points)]
        coverage = []
        calls = []
        prefix_hash = None
        tick = 0
        termination = None
        while not env.done and env.steps < e["timeout"]:
            if matched and tick == end_pulse:
                prefix_hash = digest(
                    [states, actual, env.diagnostic_velocity(), env.steps]
                )
            if tick == 0 or (matched and tick < end_pulse):
                u = raw = ep.actions[tick]
            else:
                start = end_pulse if matched else 1
                j = (tick - start) % cfg["K"]
                if j == 0:
                    h = np.concatenate(
                        [
                            pool.norm.obs(np.asarray(states[-2:])).reshape(-1),
                            pool.norm.action(np.asarray(actual[-1])),
                            np.ones(3),
                        ]
                    )
                    # Common stochastic draws within each seed/phase/direction across all conditions
                    # and magnitudes, including the nominal control.
                    noise = stream(
                        "single-policy",
                        student_seed,
                        case["split"],
                        case["phase"],
                        case["t"],
                        case["mode"],
                        tick,
                    )
                    raw_chunk, chunk = policy.sample(h, noise)
                    calls.append({"t": tick, "noise": noise})
                raw, u = raw_chunk[j], chunk[j]
            pulse = case["t"] <= tick < end_pulse
            offset = (
                np.array(case["direction"]) * case["magnitude"]
                if pulse
                else np.zeros(2)
            )
            o, _, _done, info = advance(np.clip(u + offset, 0, 512))
            actual.append(info["issued_action"])
            nominal.append(u)
            intended.append(raw)
            active.append(pulse)
            offsets.append(offset)
            states.append(o)
            contacts.append(
                instrument.touch if instrument else bool(env.sim.n_contact_points)
            )
            walls.append(instrument.wall if instrument else None)
            coverage.append(info["coverage"])
            termination = info["termination"]
            tick += 1
        if tick != env.steps or tick > e["timeout"]:
            raise ValueError("native clock drift")
        if matched and tick == end_pulse and prefix_hash is None:
            prefix_hash = digest([states, actual, env.diagnostic_velocity(), env.steps])
        exposed = sum(active)
        n_changed = sum(
            p and np.linalg.norm(np.asarray(x) - u) > 1e-8
            for p, x, u in zip(active, actual, nominal, strict=False)
        )
        exposure = (
            "nominal"
            if case["magnitude"] == 0
            else "full"
            if n_changed == e["pulse_len"]
            else "partial"
            if n_changed
            else "unexposed"
        )
        rec = recovery(states, np.arange(tick + 1), ep.obs, end_pulse, e)
        if exposed < e["pulse_len"] or (
            case["magnitude"] > 0 and n_changed < e["pulse_len"]
        ):
            rec = {
                "recovered": None,
                "entry_step": None,
                "confirmed_step": None,
                "recovery_steps": None,
                "matched_reference_start": None,
                "censored": True,
            }
        post = coverage[end_pulse - 1 :] if exposed == e["pulse_len"] else []
        observable_until = min(tick, len(ep.obs) - 1 + e["phase_window"])
        return dict(
            **rec,
            unreplayable=False,
            exposure=exposure,
            scheduled_commands=e["pulse_len"],
            issued_during_window=exposed,
            changed_commands=n_changed,
            success=termination == "success",
            post_disturbance_completion=(
                termination == "success"
                if exposure == "full" and tick >= end_pulse
                else None
            ),
            completion_step=tick if termination == "success" else None,
            completion_steps_after_pulse=tick - end_pulse
            if termination == "success" and exposure == "full"
            else None,
            timeout=termination == "timeout",
            termination=termination,
            post_final_coverage=post[-1] if post else None,
            post_max_coverage=max(post) if post else None,
            post_followup_ticks=tick - end_pulse if post else None,
            observed_rejoin_window_ticks=max(0, observable_until - end_pulse)
            if post
            else None,
            final_coverage=coverage[-1],
            max_coverage=max(coverage),
            end_step=tick,
            steps=list(range(tick + 1)),
            poses=states,
            issued=actual,
            intended=intended,
            nominal=nominal,
            requested_offsets=offsets,
            coverage=coverage,
            contact=contacts,
            wall_contact=walls,
            calls=calls,
            matched_prefix_hash=prefix_hash,
            applied_offsets=np.asarray(actual) - np.asarray(nominal),
        )
    finally:
        env.close()


def evaluate_policies(pool, run, cfg, *, diagnostic=False, split="development"):
    from .policy import load_student

    if split == "final" and diagnostic:
        raise ValueError("Diagnostic checkpoints are restricted to development cases")
    base = run / "diagnostic" if diagnostic else run
    registry = base / "students/index.json"
    students = checked(registry)
    from .teacher import validate_label_bank

    labels = validate_label_bank(run, pool, pool.policy_view(), cfg, diagnostic)
    if (
        students["diagnostic"] != diagnostic
        or students["label_bank_hash"] != labels["checksum"]
    ):
        raise ValueError(
            "Student registry does not belong to this evaluation and label bank"
        )
    out = base / "evaluation" / split
    audit = (
        checked(run / "banks/object_contact_audit.json")
        if cfg.get("contact_sensor") == "pusher_T"
        else None
    )
    protocol = eval_manifest(pool, cfg, out, split, contact_audit=audit)
    results = []
    branches = {}
    for student in students["conditions"]:
        if student["status"] != "completed":
            continue
        path = run / student["checkpoint"]
        if file_hash(path) != student["checkpoint_hash"]:
            raise ValueError("Policy checkpoint differs from student registry")
        policy = load_student(pool, pool.policy_view(), path, cfg["eval_device"])
        for case in protocol["cases"]:
            ident = digest(
                [
                    case["id"],
                    student["seed"],
                    student["condition"],
                    student["checkpoint_hash"],
                    protocol["checksum"],
                    file_hash(__file__),
                ]
            )
            file = out / "cases" / f"{ident}.json"
            if file.exists():
                row = checked(file)
                if row["signature"] != ident:
                    raise ValueError("Changed evaluation case")
            else:
                with physical_budget(cfg["evaluation"]["timeout"]) as cost:
                    outcome = rollout(pool, policy, case, cfg, student["seed"])
                row = immutable(
                    file,
                    dict(
                        signature=ident,
                        case=case,
                        condition=student["condition"],
                        seed=student["seed"],
                        physical_control_ticks=cost["steps"],
                        **outcome,
                    ),
                )
            if case["mode"] == "matched" and row.get("matched_prefix_hash"):
                before = branches.setdefault(case["id"], row["matched_prefix_hash"])
                if before != row["matched_prefix_hash"]:
                    raise ValueError("Unpaired physical branches")
            results.append(
                {"path": str(file.relative_to(out)), "checksum": row["checksum"]}
            )
    if not results:
        raise ValueError("No completed policy available to evaluate")
    return immutable(
        out / "index.json",
        {
            "source": "independent_simulator_evaluation_only",
            "diagnostic": diagnostic,
            "split": split,
            "registry_hash": students["checksum"],
            "protocol": protocol["checksum"],
            "cases": results,
            "unavailable": [
                s for s in students["conditions"] if s["status"] != "completed"
            ],
        },
    )
