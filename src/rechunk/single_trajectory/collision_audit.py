"""Audit pusher–T contact identity on independently replayed, unchanged Pymunk trajectories."""

from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path

import numpy as np

from rechunk.accounting import physical_budget
from rechunk.artifacts import digest, file_hash
from rechunk.environments.pusht import PushT
from rechunk.geometric.protocol import checked, signed
from .banks import contact_cohorts
from .data import ANGLE_TOL, POSE_TOL, pose_error
from .protocol import immutable


class ObjectContacts:
    """Observe each complete command tick. Preserve the environment's original post-solve handler."""

    def __init__(self, env):
        self.env = env
        self.touch = self.wall = False
        self.handler = env.sim.collision_handeler
        self.original = self.handler.post_solve
        self.handler.post_solve = self._after_collision

    def _after_collision(self, arbiter, space, data):
        self.original(arbiter, space, data)
        if not arbiter.contact_point_set.points:
            return
        a, b = (shape.body for shape in arbiter.shapes)
        p, t = self.env.sim.agent, self.env.sim.block
        self.touch |= (a is p and b is t) or (a is t and b is p)
        self.wall |= a is space.static_body or b is space.static_body

    def step(self, command):
        self.touch = self.wall = False
        result = self.env.step(command)
        self._verify()
        return result

    def _verify(self):
        if (self.touch or self.wall) != bool(self.env.sim.n_contact_points):
            raise RuntimeError("unclassified native collision pair")

    def close(self):
        self.handler.post_solve = self.original


class _Replays:
    def __init__(self, pool):
        self.pool = pool
        self.cache = {}

    def run(self, eid, t, commands):
        # Restoration begins at t-1 so the observation at t has a measured
        # preceding-command contact. Do not initialize that flag from a pose.
        commands = np.ascontiguousarray(commands, dtype=float)
        if t < 1 or commands.ndim != 2 or commands.shape[1] != 2:
            raise ValueError("invalid contact-audit branch or command shape")
        key = eid, t, commands.tobytes()
        if key in self.cache:
            return self.cache[key]
        ep = self.pool.episode(eid)
        env = self.pool.restore(eid, t - 1)
        tracker = ObjectContacts(env)
        try:
            states = []
            object_contacts = []
            walls = []
            aggregate = []
            older = env.state.copy()
            applied = []
            for u in np.vstack((ep.actions[t - 1], commands)):
                if env.done:
                    break
                obs, _, _, info = tracker.step(u)
                if not np.allclose(info["issued_action"], u, atol=1e-12, rtol=0):
                    raise ValueError("audit would clip a saved issued command")
                states.append(obs)
                applied.append(info["issued_action"])
                object_contacts.append(tracker.touch)
                walls.append(tracker.wall)
                aggregate.append(bool(env.sim.n_contact_points))
            if len(states) != len(commands) + 1:
                raise ValueError("contact audit hit terminal before the saved endpoint")
            value = dict(
                obs=np.asarray(states),
                previous_obs=older,
                previous_action=applied[0],
                actions=np.asarray(applied[1:]),
                object=np.array(object_contacts),
                wall=np.array(walls),
                aggregate=np.array(aggregate),
            )
            self.cache[key] = value
            return value
        finally:
            tracker.close()
            env.close()


def _verify_curve(replay, start, expected, saved_contacts, *, archive):
    n = len(expected)
    section = slice(start, start + n)
    trace = replay["obs"][section]
    if len(trace) != n:
        raise ValueError("saved trajectory and contact replay length differ")
    xy, angle = pose_error(trace, expected)
    tol_xy, tol_angle = (POSE_TOL, ANGLE_TOL) if archive else (1e-9, 1e-9)
    if xy > tol_xy or angle > tol_angle:
        raise ValueError(
            f"unmatched source trajectory in contact audit ({xy:.5g} px, {angle:.5g} rad)"
        )
    obj, wall, all_contacts = (replay[k][section] for k in ("object", "wall", "aggregate"))
    if saved_contacts is not None:
        saved = np.asarray(saved_contacts)
        if saved.shape != all_contacts.shape or not np.isfinite(saved).all() or np.any(saved < 0):
            raise ValueError("unusable saved collision mask")
        saved = saved.astype(bool)
        saved_mismatch = int(np.sum(all_contacts != saved))
        if not archive and saved_mismatch:
            raise ValueError("independent physics failed to reproduce saved native collision mask")
    else:
        saved_mismatch = None
        saved = None
    return dict(
        object_contacts=obj.tolist(),
        wall_contacts=wall.tolist(),
        all_contacts=all_contacts.tolist(),
        verified_steps=n - 1,
        max_xy_px=xy,
        max_wrapped_angle_rad=angle,
        wall_only_ticks=int(np.sum(wall & ~obj)),
        touch_ticks=int(obj.sum()),
        simultaneous_touch_and_wall_ticks=int(np.sum(wall & obj)),
        saved_vs_all_mismatches=saved_mismatch,
        saved_vs_object_mismatches=None if saved is None else int(np.sum(obj != saved)),
    )


def _check_predecessor(row, replay, start, archive):
    target = replay["obs"][start - 1] if start else replay["previous_obs"]
    xy, angle = pose_error(target, row["previous_obs"])
    tol_xy, tol_angle = (POSE_TOL, ANGLE_TOL) if archive else (1e-9, 1e-9)
    prev = replay["actions"][start - 1] if start else replay["previous_action"]
    if (
        xy > tol_xy
        or angle > tol_angle
        or not np.allclose(prev, row["previous_action"], rtol=0, atol=1e-12)
    ):
        raise ValueError("contact audit starts from a different predecessor history")


def _demo_contacts(pool, cfg):
    from .evaluation import phase_times

    eid = pool.demo_id
    ep = pool.episode(eid)
    env = PushT(pool.metadata(eid)["reset_seed"])
    setup = env.sim._setup
    tracker = None

    # The canonical reset advances one physical substep. Install the same listener
    # immediately after creation of its fresh space so even t=0 is measured.
    def observed_setup():
        nonlocal tracker
        setup()
        tracker = ObjectContacts(env)

    env.sim._setup = observed_setup
    try:
        env.reset(pool.metadata(eid)["reset_seed"])
        tracker._verify()
        obj = [tracker.touch]
        wall = [tracker.wall]
        all_contacts = [bool(env.sim.n_contact_points)]
        states = [env.state.copy()]
        for u in ep.actions:
            o, _, _, _ = tracker.step(u)
            states.append(o)
            obj.append(tracker.touch)
            wall.append(tracker.wall)
            all_contacts.append(bool(env.sim.n_contact_points))
        xy, angle = pose_error(states, ep.obs)
        if xy > POSE_TOL or angle > ANGLE_TOL:
            raise ValueError("selected demonstration did not replay for contact audit")
        if not np.array_equal(np.asarray(ep.contacts).ravel() > 0, all_contacts):
            raise ValueError("selected demonstration aggregate mask mismatches native replay")
        actual = replace(ep, contacts=np.asarray(obj))
        clocks = {
            name: phase_times(actual, cfg["evaluation"], name) for name in ("development", "final")
        }
        proxy = {
            name: phase_times(ep, cfg["evaluation"], name) for name in ("development", "final")
        }
        return dict(
            episode_id=eid,
            checksum=pool.demo_manifest["checksum"],
            object_contacts=obj,
            wall_contacts=wall,
            all_contacts=all_contacts,
            max_xy_px=xy,
            max_wrapped_angle_rad=angle,
            phase_clocks=clocks,
            proxy_phase_clocks=proxy,
            phase_changes={
                split: {
                    phase: dict(
                        proxy=proxy[split].get(phase, []), object=clocks[split].get(phase, [])
                    )
                    for phase in sorted(clocks[split].keys() | proxy[split].keys())
                    if proxy[split].get(phase, []) != clocks[split].get(phase, [])
                }
                for split in clocks
            },
            wall_only_ticks=int(np.sum(np.asarray(wall) & ~np.asarray(obj))),
        )
    finally:
        if tracker is not None:
            tracker.close()
        env.sim._setup = setup
        env.close()


def _regime(masks):
    base = np.array(masks[0], dtype=bool)
    switch = any(
        np.any(np.diff(np.asarray(m, dtype=bool))) or not np.array_equal(m, base) for m in masks
    )
    return "switch" if switch else "sustained" if base.all() else "free"


def _summary(rows):
    groups = defaultdict(Counter)
    for row in rows:
        key = f"{row['source']}/{row['distribution']}"
        g = groups[key]
        g["cases"] += 1
        if row["status"] != "verified":
            g["unverified"] += 1
            continue
        if "object_regime" in row:
            g["regime_" + row["aggregate_regime"] + "_to_" + row["object_regime"]] += 1
        for trace in row["curves"].values():
            g["scored_curves"] += 1
            g["scored_pose_ticks"] += len(trace["object_contacts"])
            for name in (
                "wall_only_ticks",
                "touch_ticks",
                "simultaneous_touch_and_wall_ticks",
                "saved_vs_all_mismatches",
                "saved_vs_object_mismatches",
            ):
                if trace[name] is not None:
                    g[name] += trace[name]
    return dict(groups)


def audit_bank_contacts(pool, run, cfg):
    bank_dir = Path(run) / "banks"
    orig = checked(bank_dir / "development.json")
    if orig["data_ids"] != pool.ids:
        raise ValueError("contact replay has the wrong pool")
    path = bank_dir / "object_contact_audit.json"
    signature = digest(
        [
            orig["checksum"],
            pool.demo_manifest["checksum"],
            cfg["evaluation"],
            cfg["K"],
            file_hash(__file__),
        ]
    )
    if path.exists():
        if checked(path)["signature"] != signature:
            raise ValueError("contact audit identity changed")
        return path
    forecasts = {}
    sensitivities = {}
    replays = _Replays(pool)
    # Store only real pre-action commands from the saved parent of a perturbed query.
    parents = {
        (r["episode_id"], r["t"], r["distribution"]): r
        for r in orig["forecasts"]
        if r["distribution"] in ("perturbed", "interpolation")
    }
    k = cfg["K"]
    with physical_budget(10**12) as spend:
        for row in orig["forecasts"]:
            eid, t, distribution = row["episode_id"], row["t"], row["distribution"]
            archive = distribution == "recorded"
            audit = dict(
                source=pool.metadata(eid)["source"],
                distribution=distribution,
                episode_id=eid,
                t=t,
                status="verified",
                origin="archive_proxy" if archive else "measured_simulation",
                curves={},
            )
            start = 0
            commands = np.asarray(row["actions"], dtype=float)
            if distribution == "query":
                t -= k
                start = k
                commands = np.vstack([parents[eid, t, row["prefix_type"]]["actions"][:k], commands])
            try:
                replay = replays.run(eid, t, commands)
                _check_predecessor(row, replay, start, archive)
                trace = _verify_curve(replay, start, row["obs"], row["contacts"], archive=archive)
                audit["curves"]["nominal"] = trace
            except (ValueError, RuntimeError) as exc:
                if not archive:
                    raise ValueError(f"failed physical contact audit for {row['id']}") from exc
                audit.update(status="unverified_archive_proxy", reason=str(exc))
            forecasts[row["id"]] = audit
        for row in orig["sensitivities"]:
            eid = row["episode_id"]
            t = row.get("source_t", row["t"])
            start = row["t"] - t
            if row.get("origin_kind") == "perturbed_query":
                if start != k:
                    raise ValueError("bad perturbed query clock")
                prefix = np.asarray(parents[eid, t, "perturbed"]["actions"][:start])
            elif start == 0:
                prefix = np.empty((0, 2))
            else:
                raise ValueError("unrecognized sensitivity anchor")
            commands = np.asarray(row["actions"])
            edit = row["epsilon"] * np.asarray(row["direction"])
            curves = {}
            for name, delta, obs_key, mask_key in (
                ("nominal", 0, "obs", "contacts"),
                ("plus", edit, "plus", "contacts_plus"),
                ("minus", -edit, "minus", "contacts_minus"),
            ):
                replay = replays.run(eid, t, np.vstack([prefix, commands + delta]))
                _check_predecessor(row, replay, start, False)
                curves[name] = _verify_curve(
                    replay, start, row[obs_key], row[mask_key], archive=False
                )
            sensitivities[row["id"]] = dict(
                source=pool.metadata(eid)["source"],
                distribution=f"{row['kind']}/{row.get('origin_kind', 'recorded')}/B={row['B']}/eps={row['epsilon']}",
                episode_id=eid,
                t=t,
                status="verified",
                curves=curves,
                aggregate_regime=_regime(
                    [row[k] for k in ("contacts", "contacts_plus", "contacts_minus")]
                ),
                object_regime=_regime(
                    [curves[k]["object_contacts"] for k in ("nominal", "plus", "minus")]
                ),
            )
        demo = _demo_contacts(pool, cfg)
    immutable(
        path,
        dict(
            signature=signature,
            development_bank_checksum=orig["checksum"],
            data_ids=pool.ids,
            contact_clock="any positive post-solve pusher/T contact during preceding native command tick; includes preceding command for the initial history",
            forecasts=forecasts,
            sensitivities=sensitivities,
            demo=demo,
            counts_by_source_and_distribution=_summary(
                list(forecasts.values()) + list(sensitivities.values())
            ),
            physical_commands=spend["steps"],
        ),
    )
    return path


def _corrected_payload(original, audit):
    if (
        audit["development_bank_checksum"] != original["checksum"]
        or audit["data_ids"] != original["data_ids"]
    ):
        raise ValueError("object contact audit does not match the development pool and bank")
    bank = {
        **original,
        "source_bank_checksum": original["checksum"],
        "contact_audit_checksum": audit["checksum"],
        "signature": digest([original["signature"], audit["checksum"]]),
        "contact_definition": "pusher–T post-solve contact during previous command; unverified archive contact labels excluded",
    }
    for kind in ("forecasts", "sensitivities"):
        rows = original[kind]
        if {r["id"] for r in rows} != set(audit[kind]) or len(rows) != len(audit[kind]):
            raise ValueError("incomplete or duplicated contact case ID")
        updated = []
        for r in rows:
            a = audit[kind][r["id"]]
            r = dict(r)
            r["contact_audit_status"] = a["status"]
            physical = kind == "sensitivities" or r["distribution"] != "recorded"
            if physical and a["status"] != "verified":
                raise ValueError("unverified physical contact trace")
            curves = a["curves"]
            names = (
                (("nominal", "contacts"),)
                if kind == "forecasts"
                else (
                    ("nominal", "contacts"),
                    ("plus", "contacts_plus"),
                    ("minus", "contacts_minus"),
                )
            )
            for key, field in names:
                r["aggregate_" + field] = r[field]
                if key not in curves:
                    if physical or a["status"] == "verified":
                        raise ValueError("missing physically verified collision trace")
                    r[field] = None
                    continue
                trace = curves[key]
                flags = [
                    np.asarray(trace[m])
                    for m in ("object_contacts", "wall_contacts", "all_contacts")
                ]
                if any(x.dtype != np.dtype(bool) or x.shape != (len(r["obs"]),) for x in flags):
                    raise ValueError("invalid physical collision mask timeline")
                if not np.array_equal(flags[0] | flags[1], flags[2]):
                    raise ValueError("collision sidecar mask identity failed")
                if physical and not np.array_equal(flags[2], r[field]):
                    raise ValueError("physical mask and aggregate parent disagree")
                r[field] = trace["object_contacts"]
            cs = r["contacts"]

            def cohort_at(n):
                if cs is not None:
                    return contact_cohorts(r["obs"][:n], cs[:n])
                rotation = np.unwrap(np.array(r["obs"][:n])[:, 4])
                return ["rotation"] if np.ptp(rotation) >= np.deg2rad(3) else []

            r["cohorts"] = cohort_at(len(r["obs"]))
            r["cohort"] = next(iter(r["cohorts"]), "unknown")
            if "horizon_cohorts" in r:
                r["horizon_cohorts"] = {h: cohort_at(int(h) + 1) for h in r["horizon_cohorts"]}
            updated.append(r)
        bank[kind] = updated
    return bank


def verify_contact_bank(path, pool=None):
    """Read-only production verification. Authenticate all three receipts and every trace."""
    path = Path(path)
    if path.name != "object_development.json":
        raise ValueError("readiness requires the object-contact-verified development bank")
    bank = checked(path)
    parent = checked(path.with_name("development.json"))
    audit = checked(path.with_name("object_contact_audit.json"))
    if pool is not None and (
        pool.ids != bank["data_ids"] or pool.demo_manifest["checksum"] != audit["demo"]["checksum"]
    ):
        raise ValueError(
            "corrected contact bank belongs to a different dataset or policy demonstration"
        )
    expected = signed(_corrected_payload(parent, audit))
    if bank["checksum"] != expected["checksum"]:
        raise ValueError(
            "corrected contact bank content does not match the independent physical audit"
        )
    return bank


def object_contact_bank(pool, run, cfg):
    audit_path = audit_bank_contacts(pool, run, cfg)
    bank_dir = Path(run) / "banks"
    path = bank_dir / "object_development.json"
    if not path.exists():
        immutable(
            path, _corrected_payload(checked(bank_dir / "development.json"), checked(audit_path))
        )
    verify_contact_bank(path, pool)
    return path
