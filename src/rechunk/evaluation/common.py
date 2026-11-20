"""Evaluation-only operations in native physical coordinates."""

from types import SimpleNamespace

import numpy as np

from rechunk.data import history


def measured_history(ds, observations, commands, L):
    # The history constructor cannot read commands at or after t.
    ep = SimpleNamespace(obs=np.asarray(observations), actions=np.asarray(commands).reshape(-1, 2))
    return history(ep, len(observations) - 1, L, ds.norm)


def policy_features(ds, observations, commands, L):
    return np.concatenate(measured_history(ds, observations, commands, L)).astype("float32")


def wrapped(x):
    return np.arctan2(np.sin(x), np.cos(x))


def physical_errors(task, actual, forecast):
    a, b = np.asarray(actual), np.asarray(forecast)
    rows = {"position": np.linalg.norm(a[..., :2] - b[..., :2], axis=-1)}
    if task == "pusht":
        rows.update(
            block_position=np.linalg.norm(a[..., 2:4] - b[..., 2:4], axis=-1),
            angle_degrees=np.abs(np.rad2deg(wrapped(a[..., 4] - b[..., 4]))),
        )
    else:
        rows["velocity"] = np.linalg.norm(a[..., 2:4] - b[..., 2:4], axis=-1)
        rows["clearance_error"] = np.abs(
            np.linalg.norm(a[..., :2], axis=-1) - np.linalg.norm(b[..., :2], axis=-1)
        )
    return rows


def phase(task, ep, t):
    if task != "pusht":
        x = ep.obs[t, 0]
        return "approach" if x < -0.4 else ("passing" if x <= 0.4 else "exit")
    last, nxt = ep.obs[t], ep.obs[t + 1]
    contacts = ep.contacts
    if abs(float(wrapped(nxt[4] - last[4]))) > np.deg2rad(3):
        return "rotation"
    if contacts is not None and float(np.asarray(contacts[t + 1]).item()) > 0:
        return "sustained_contact" if float(np.asarray(contacts[t]).item()) > 0 else "contact_onset"
    return "stationary" if np.linalg.norm(nxt[:4] - last[:4]) < 0.5 else "free_motion"


def case_list(ds, split, count, cfg, seed):
    """A fixed randomized episode-first cohort with a rotating phase quota."""
    rng = np.random.default_rng(seed)
    K, H, L, B, Lf = (cfg[k] for k in ("K", "H", "L", "B", "L_f"))
    available = {}
    for eid in ds.split[split]:
        ep = ds.episode(int(eid))
        end = min(len(ep.obs) - K - H, len(ep.obs) - 1 - K - B - Lf)
        anchors = np.arange(K * ((L - 1 + K - 1) // K), end + 1, K)
        groups = {}
        for t in anchors:
            groups.setdefault(phase(ds.task, ep, t), []).append(int(t))
        if groups:
            available[int(eid)] = groups
    rows = []
    phases = sorted({p for groups in available.values() for p in groups})
    while available and len(rows) < count:
        round_order = rng.permutation(list(available))
        for slot, eid in enumerate(round_order):
            groups = available[int(eid)]
            preferred = phases[len(rows) % len(phases)]
            selected = preferred if preferred in groups else str(rng.choice(sorted(groups)))
            phase_probability = 1.0 if preferred in groups else 1.0 / len(groups)
            times = groups[selected]
            within_phase = len(times)
            t = times.pop(int(rng.integers(len(times))))
            rows.append(
                dict(
                    episode_id=int(eid),
                    t=t,
                    phase=selected,
                    preferred_phase=preferred,
                    episode_slot_probability=1.0 / (len(round_order) - slot),
                    phase_draw_probability=phase_probability,
                    anchor_draw_probability_given_episode_and_phase=1.0 / within_phase,
                )
            )
            if not times:
                del groups[selected]
            if not groups:
                del available[int(eid)]
            if len(rows) == count:
                break
    return rows


def execute(env, commands):
    obs, issued, infos = [], [], []
    for u in commands:
        x, _, done, info = env.step(np.asarray(u, dtype="float64"))
        obs.append(np.asarray(x).copy())
        issued.append(np.asarray(info["issued_action"]).copy())
        infos.append(
            {
                k: info.get(k)
                for k in ("success", "termination", "n_contacts", "coverage", "clearance")
            }
        )
        if done:
            break
    return np.asarray(obs), np.asarray(issued), infos
