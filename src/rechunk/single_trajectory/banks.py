"""Measured validation trajectories and centered executable action-response branches."""

from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from rechunk.accounting import physical_budget
from rechunk.artifacts import digest, file_hash
from rechunk.geometric.protocol import checked

from .protocol import direction, immutable, stream


def contact_cohorts(obs, contacts):
    """Contacts at observation i describe the preceding executed tick (i=0 is the anchor)."""
    o = np.asarray(obs)
    counts = np.asarray(contacts).reshape(-1)
    if np.any(~np.isfinite(counts)) or np.any(counts < 0):
        return []
    cs = counts.astype(bool)
    if len(cs) != len(o):
        raise ValueError("Contact observations and pose clock differ")
    starts = np.flatnonzero(~cs[:-1] & cs[1:])
    stops = np.flatnonzero(cs[:-1] & ~cs[1:])
    names = []
    if any((stops < i).any() for i in starts):
        names.append("recontact")
    if len(starts):
        names.append("onset")
    if len(stops):
        names.append("separation")
    if cs.all():
        names.append("sustained")
    if not cs.any():
        names.append("free")
    if len(o) and np.ptp(np.unwrap(o[:, 4])) >= np.deg2rad(3):
        names.append("rotation")
    return names


def measured(pool, eid, t, commands):
    """Restore at t−1, execute the previous command, and retain the actual initial history."""
    ep = pool.episode(eid)
    env = pool.restore(eid, t - 1)
    try:
        if env.steps != t - 1 or env.done:
            raise ValueError("unavailable_predecessor")
        older = env.state.copy()
        o, _, done, info = env.step(ep.actions[t - 1])
        if done or env.steps != t:
            raise ValueError("terminated_before_anchor")
        prev = np.array(info["issued_action"])
        obs, contacts, actions = [o.copy()], [bool(env.sim.n_contact_points)], []
        for u in commands:
            o, _, done, info = env.step(u)
            actions.append(info["issued_action"].tolist())
            contacts.append(bool(env.sim.n_contact_points))
            obs.append(o.copy())
            if done:
                break
        return {
            "previous_obs": older.tolist(),
            "previous_action": prev.tolist(),
            "obs": np.asarray(obs).tolist(),
            "actions": actions,
            "contacts": contacts,
            "terminal": bool(env.done),
            "native_steps": env.steps,
        }
    finally:
        env.close()


def _anchors(pool, n, length, seed):
    # One deterministically shuffled list per group. A group's many noisy descendants
    # never give it more draws than a different group that has eligible windows.
    by = defaultdict(list)
    balanced = defaultdict(list)
    for eid in pool.split["validation"]:
        ep = pool.episode(eid)
        meta = pool.metadata(eid)
        for t in range(1, len(ep.actions) - length + 1, 4):
            group = str(meta["family"])
            by[group].append((eid, t))
            if (
                ep.contacts is not None
                and np.isfinite(ep.contacts[t : t + length + 1]).all()
            ):
                tags = contact_cohorts(
                    ep.obs[t : t + length + 1], ep.contacts[t : t + length + 1]
                )
                for tag in tags:
                    balanced[tag].append((eid, t))
    if not by:
        raise ValueError(
            "No validation trajectories with enough causal history and successors"
        )
    rng = np.random.default_rng(seed)
    for v in [*by.values(), *balanced.values()]:
        rng.shuffle(v)

    def take(buckets, count):
        chosen = []
        keys = sorted(buckets)
        rng.shuffle(keys)
        while len(chosen) < count and keys:
            for key in list(keys):
                while buckets[key] and buckets[key][-1] in chosen:
                    buckets[key].pop()
                if not buckets[key]:
                    keys.remove(key)
                    continue
                chosen.append(buckets[key].pop())
                if len(chosen) == count:
                    break
        return chosen

    return take(by, n), take(balanced, n)


def development_bank(pool, run, cfg):
    path = Path(run) / "banks/development.json"
    k, h, lf, bs = (cfg[key] for key in ("K", "H", "L_f", "B_panel"))
    settings = cfg["bank"]
    domain = cfg["domain"]
    epsilons = cfg["gate"]["sensitivity_epsilons"]
    identity = digest(
        [pool.ids, k, h, lf, bs, settings, domain, epsilons, file_hash(__file__)]
    )
    if path.exists():
        if checked(path)["signature"] != identity:
            raise ValueError("Development bank inputs changed; use a different run")
        return path
    required = k + max(h, max(bs) + lf)
    length = max(required, int(settings["long_horizon"]))
    broad, targeted = _anchors(pool, settings["cases"], required, settings["seed"])
    selected = list(dict.fromkeys([*broad, *targeted]))
    forecasts, sensitivities, unavailable = [], [], []
    horizons = sorted(
        {1, k, h, k + h, *bs, *(k + b for b in bs), *(k + b + lf for b in bs)}
    )
    tested_anchors = set(targeted[: settings["sensitivity_origins"]])
    full_steps = 0

    def execute(e, t, commands):
        nonlocal full_steps
        with physical_budget(10**12) as spend:
            try:
                return measured(pool, e, t, commands)
            finally:
                full_steps += spend["steps"]

    def add(series, distribution, tag, group, e, t, **extra):
        if not len(series["actions"]):
            return
        cohorts = (
            contact_cohorts(series["obs"], series["contacts"])
            if series["contacts"] is not None
            else []
        )
        row = dict(
            **series,
            id=digest([identity, e, t, distribution, tag])[:24],
            group=group,
            episode_id=e,
            t=t,
            distribution=distribution,
            cohort=next(iter(cohorts), "unknown"),
            cohorts=cohorts,
            horizon_cohorts={
                str(m): contact_cohorts(
                    series["obs"][: m + 1], series["contacts"][: m + 1]
                )
                for m in horizons
                if series["contacts"] is not None and m <= len(series["actions"])
            },
            **extra,
        )
        forecasts.append(row)

    for ix, (e, t) in enumerate(selected):
        ep = pool.episode(e)
        group = str(pool.metadata(e)["family"])
        u = np.asarray(ep.actions[t : t + length], dtype=float)
        if (e, t) in broad:
            cs = (
                np.asarray(ep.contacts[t : t + length + 1]).ravel()
                if ep.contacts is not None
                else None
            )
            add(
                {
                    "previous_obs": ep.obs[t - 1],
                    "previous_action": ep.actions[t - 1],
                    "obs": ep.obs[t : t + length + 1],
                    "actions": u,
                    "contacts": None
                    if cs is None or not np.isfinite(cs).all() or (cs < 0).any()
                    else list(map(bool, cs)),
                },
                "recorded",
                "archive",
                group,
                e,
                t,
                origin_sampling="round_robin_family",
            )
        if (e, t) not in targeted:
            continue
        try:
            base = execute(e, t, u)
        except (ValueError, RuntimeError) as exc:
            unavailable.append(
                {"episode": e, "t": t, "reason": str(exc), "kind": "restore"}
            )
            continue
        add(
            base,
            "contact_balanced",
            "unperturbed",
            group,
            e,
            t,
            origin_sampling="contact_stratified",
        )
        d = direction(stream(settings["seed"], "off-demo", e, t), k)
        mag = domain["prefix_magnitudes_px"][ix % len(domain["prefix_magnitudes_px"])]
        shifted = None
        for label, s in (
            ("perturbed", 1.0),
            (
                "interpolation",
                domain["interpolation_fractions"][
                    ix % len(domain["interpolation_fractions"])
                ],
            ),
        ):
            cmd = u.copy()
            cmd[:k] = np.clip(u[:k] + s * mag * d, 0.0, 512.0)
            chain = execute(e, t, cmd)
            if label == "perturbed":
                shifted = (cmd, chain)
            add(
                chain,
                label,
                str(s),
                group,
                e,
                t,
                prefix_scale=s,
                requested_magnitude=mag,
                max_applied_offset=float(np.linalg.norm(cmd[:k] - u[:k], axis=1).max()),
            )
            if len(chain["actions"]) > k:
                suffix = {
                    "obs": chain["obs"][k:],
                    "actions": chain["actions"][k:],
                    "previous_obs": chain["obs"][k - 1],
                    "previous_action": chain["actions"][k - 1],
                    "contacts": chain["contacts"][k:],
                    "terminal": chain["terminal"],
                }
                add(
                    suffix,
                    "query",
                    label,
                    group,
                    e,
                    t + k,
                    prefix_type=label,
                    requested_magnitude=mag,
                )
        if (e, t) not in tested_anchors:
            continue
        for b in bs:
            # Measure direct action derivatives at both recorded and disturbed
            # queries. The prefix derivative uses only executable source changes.
            for kind, origin_kind, start, n, commands, anchor in (
                ("action", "recorded", 0, b, u, base),
                ("action", "perturbed_query", k, b, shifted[0], shifted[1]),
                ("prefix", "recorded", 0, k + b, u, base),
            ):
                nominal = commands[: start + n]
                v = np.zeros_like(nominal)
                active = n if kind == "action" else k
                v[start : start + active] = direction(
                    stream(settings["seed"], "response", e, t, b, kind, origin_kind),
                    active,
                )
                for eps in epsilons:
                    args = {
                        "group": group,
                        "episode_id": e,
                        "t": t + start,
                        "source_t": t,
                        "B": b,
                        "kind": kind,
                        "origin_kind": origin_kind,
                        "epsilon": eps,
                    }
                    hi, lo = nominal + eps * v, nominal - eps * v
                    if min(hi.min(), lo.min()) < 0 or max(hi.max(), lo.max()) > 512:
                        unavailable.append(dict(**args, reason="outside_action_box"))
                        continue
                    plus, minus = execute(e, t, hi), execute(e, t, lo)
                    if (
                        min(len(x["actions"]) for x in (anchor, plus, minus))
                        < start + n
                    ):
                        unavailable.append(dict(**args, reason="early_terminal"))
                        continue
                    sl = slice(start, start + n + 1)
                    cs = anchor["contacts"][sl]
                    cohorts = contact_cohorts(anchor["obs"][sl], cs)
                    sensitivities.append(
                        dict(
                            **args,
                            id=digest([identity, e, t, b, kind, origin_kind, eps])[:24],
                            previous_obs=anchor["obs"][start - 1]
                            if start
                            else anchor["previous_obs"],
                            previous_action=anchor["actions"][start - 1]
                            if start
                            else anchor["previous_action"],
                            obs=anchor["obs"][sl],
                            actions=nominal[start:],
                            direction=v[start:],
                            plus=plus["obs"][sl],
                            minus=minus["obs"][sl],
                            contacts=cs,
                            contacts_plus=plus["contacts"][sl],
                            contacts_minus=minus["contacts"][sl],
                            cohorts=cohorts,
                            cohort=next(iter(cohorts), "unknown"),
                        )
                    )
    immutable(
        path,
        {
            "signature": identity,
            "data_ids": pool.ids,
            "split": "validation",
            "domain": domain,
            "contract": "native px,rad; measured initial history; actions[i] advances obs[i] to obs[i+1]",
            "sampling": settings,
            "origins": {"broad": broad, "targeted": targeted},
            "forecasts": forecasts,
            "sensitivities": sensitivities,
            "unavailable": unavailable,
            "physical_control_ticks": full_steps,
            "distributions": dict(Counter(r["distribution"] for r in forecasts)),
        },
    )
    return path
