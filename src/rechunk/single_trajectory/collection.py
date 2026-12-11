"""Bounded measured exploration in the pinned Push-T environment, with intact reset clocks."""

import os
from pathlib import Path
import tempfile

import numpy as np

from rechunk.artifacts import digest, file_hash, read, write_json
from rechunk.data import Dataset
from rechunk.environments.pusht import PushT
from .protocol import locked


def collect(root, *, original_root="artifacts", episodes=12, steps=96, seed=20261210):
    if not 0 < episodes or not 1 <= steps <= 300:
        raise ValueError("collection requires a positive count and 1..300 commands per episode")
    root = Path(root)
    ds = Dataset.open(original_root, "pusht")
    config = dict(
        episodes=episodes,
        steps=steps,
        seed=seed,
        archive=ds.dataset_hash,
        collector=file_hash(__file__),
    )
    directory = root / "collection"
    with locked(directory):
        path = directory / "manifest.json"
        if path.exists():
            out = read(path)
            if out["config"] != config:
                raise ValueError("collection configuration differs; choose a fresh root")
            if any(file_hash(directory / r["file"]) != r["sha256"] for r in out["episodes"]):
                raise ValueError("measured payload checksum mismatch")
            return out
        rows = []
        for i in range(episodes):
            rng = np.random.default_rng(np.random.SeedSequence([seed, i]))
            mode = ("smooth_expert_offset", "branch_recontact", "fresh_exploration")[i % 3]
            parent = (
                None if mode == "fresh_exploration" else int(rng.integers(len(ds.meta["lengths"])))
            )
            reset_seed = 1_000_000 + int(rng.integers(1_000_000_000)) if parent is None else parent
            ep = None if parent is None else ds.episode(parent)
            # Known demonstration prefixes are physically executed and counted, never teleported.
            contact = np.flatnonzero(ep.contacts.ravel() > 0) if ep is not None else []
            branch = min(steps // 2, max(0, int(contact[0]) - 3)) if len(contact) else 0
            phase = rng.uniform(-np.pi, np.pi)
            offset = np.zeros(2)
            env = PushT(reset_seed)
            obs, actions, contacts = [env.state.copy()], [], [env.sim.n_contact_points]
            try:
                for t in range(steps):
                    if ep is not None and t < branch:
                        cmd = ep.actions[t]
                    elif mode == "smooth_expert_offset":
                        offset = 0.85 * offset + rng.normal(0, 7, 2)
                        cmd = ep.actions[min(t, len(ep.actions) - 1)] + offset
                    else:
                        # Alternate approach, push-through and withdrawal, varying the
                        # azimuth after each cycle; use observed geometry, never hidden velocities.
                        elapsed = t - branch
                        angle = phase + 1.4 * (elapsed // 26)
                        d = np.array([np.cos(angle), np.sin(angle)])
                        lateral = np.array([-d[1], d[0]])
                        radius = np.interp(elapsed % 26, [0, 6, 16, 25], [-70, -55, 45, 95])
                        cmd = env.state[2:4] + radius * d + 19 * np.sin(0.18 * elapsed) * lateral
                    o, _, done, info = env.step(cmd)
                    obs.append(o)
                    actions.append(info["issued_action"])
                    contacts.append(env.sim.n_contact_points)
                    if done:
                        break
                if ep is not None:
                    prefix = np.asarray(obs)[: branch + 1] - ep.obs[: min(branch + 1, len(obs))]
                    prefix[:, 4] = np.arctan2(np.sin(prefix[:, 4]), np.cos(prefix[:, 4]))
                    if np.abs(prefix[:, :4]).max() > 1e-4 or np.abs(prefix[:, 4]).max() > 2e-6:
                        raise ValueError(f"unverified collection prefix of episode {parent}")
                fname = f"episode-{i:06d}.npz"
                with tempfile.NamedTemporaryFile(dir=directory, delete=False) as f:
                    np.savez_compressed(f, obs=obs, actions=actions, contacts=contacts)
                os.replace(f.name, directory / fname)
                rows.append(
                    dict(
                        file=fname,
                        sha256=file_hash(directory / fname),
                        original_id=i,
                        parent=parent,
                        family=f"expert-{parent}" if ep is not None else f"reset-{reset_seed}",
                        reset_seed=reset_seed,
                        rng_entropy=[seed, i],
                        mode=mode,
                        prefix_steps=min(branch, len(actions)),
                        commands=len(actions),
                        contact_steps=int(np.count_nonzero(contacts[1:])),
                        termination=info["termination"],
                        final_coverage=info["coverage"],
                        initial_pose=obs[0],
                    )
                )
            finally:
                env.close()
        out = dict(
            config=config,
            episodes=rows,
            simulator_steps=sum(r["commands"] for r in rows),
            contract="native 10 Hz bounded absolute commands; true legacy seed; all warmup included",
        )
        out["checksum"] = digest(out)
        write_json(path, out)
        return out
