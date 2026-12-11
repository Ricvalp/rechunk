"""Isolated upstream physics replays using checksum-pinned class definitions and source domains.

The subprocess keeps the source engine version independent of the experiment environment.
Only RGB rendering and the Gym base/space interface are adapted; all source physics methods
(including reset, physics stepping, scoring and contact callbacks) are executed unchanged.
"""

import ast
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from urllib.request import urlopen

import numpy as np

from rechunk.artifacts import file_hash, read, write_json
from .sources import DINO_CODE, GPC_CODE

FILES = {
    "dino": (
        "https://raw.githubusercontent.com/gaoyuezhou/dino_wm/"
        + DINO_CODE
        + "/env/pusht/pusht_env.py",
        "1aaac87d49b619eed2370297d5393cd3e22e22f08bbfb2870ee1422e86ef4c3a",
    ),
    "gpc": (
        "https://raw.githubusercontent.com/han20192019/gpc_code/"
        + GPC_CODE
        + "/diffusion_policy_training/pusht_env.py",
        "cb063d0763c793ee451f934e26e4e612ccefc64d64da51499443d88992c1aeda",
    ),
    "domains_yaml/push_t.yml": (
        "https://raw.githubusercontent.com/han20192019/gpc_code/"
        + GPC_CODE
        + "/domains_yaml/push_t.yml",
        "dc23d3d6f9a8825f1bee3bf92b3d7f8b15313ad86538e09a8eaa94a6f6bb453d",
    ),
}


def _get(root, name):
    url, sha = FILES[name]
    dest = root / name
    if not dest.is_file():
        dest.parent.mkdir(parents=True, exist_ok=True)
        with (
            urlopen(url, timeout=60) as response,
            tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as f,
        ):
            f.write(response.read())
        os.replace(f.name, dest)
    if file_hash(dest) != sha:
        raise ValueError(f"source environment checksum mismatch: {dest}")
    return dest


def native_probe(root, source, examples):
    """examples = iterable of (key, obs, bounded actions, true source seed or None, contact info)."""
    directory = Path(root).resolve() / "downloads/source_environments"
    _get(directory, source)
    if source == "gpc":
        _get(directory, "domains_yaml/push_t.yml")
    env = dict(os.environ, SDL_VIDEODRIVER="dummy", PYGAME_HIDE_SUPPORT_PROMPT="1")
    if source == "dino":
        site = directory / "pymunk_6_8_0"
        if not (site / "pymunk-6.8.0.dist-info/RECORD").is_file():
            subprocess.run(
                [
                    "uv",
                    "pip",
                    "install",
                    "--python",
                    sys.executable,
                    "--no-deps",
                    "--target",
                    str(site),
                    "pymunk==6.8.0",
                ],
                check=True,
            )
        env["PYTHONPATH"] = str(site) + os.pathsep + env.get("PYTHONPATH", "")
    with tempfile.TemporaryDirectory(dir=directory) as scratch:
        inp = Path(scratch) / "input.json"
        out = Path(scratch) / "output.json"
        write_json(inp, examples)
        subprocess.run(
            [sys.executable, "-m", __name__, source, str(inp), str(out)],
            check=True,
            cwd=directory,
            env=env,
        )
        return read(out)


def _class(source):
    import gymnasium as gym
    import pygame
    import pymunk
    from pymunk.vec2d import Vec2d
    import shapely.geometry as sg
    import yaml

    # Training/vision packages imported by the monolithic scripts do not affect
    # physics. Extract exactly the environment definition and polygon helper.
    path = Path(source)
    if file_hash(path) != FILES[source][1]:
        raise ValueError("unverified third-party environment")
    tree = ast.parse(path.read_text())
    tree.body = [
        node
        for node in tree.body
        if isinstance(node, (ast.ClassDef, ast.FunctionDef))
        and node.name in ("PushTEnv", "pymunk_to_shapely")
    ]
    names = dict(
        np=np,
        gym=gym,
        spaces=gym.spaces,
        pygame=pygame,
        pymunk=pymunk,
        Vec2d=Vec2d,
        sg=sg,
        yaml=yaml,
    )
    exec(compile(tree, str(path), "exec"), names)
    return names["PushTEnv"]


def _worker(source, examples):
    import pymunk
    from .data import pose_error

    cls = _class(source)
    version = pymunk.version
    if source == "dino" and version != "6.8.0":
        raise RuntimeError(f"source physics version mismatch: {version}")

    def replay(case, perturb):
        o = np.array(case["obs"])
        actions = np.array(case["actions"])
        if source == "dino":
            sim = cls(relative=False, legacy=True, render_action=False, with_velocity=False)
            sim.seed(case["seed"])
            sim._render_frame = lambda mode: None
        else:
            sim = cls(
                legacy=False,
                reset_to_state=np.r_[o[0], 256.0, 256.0, np.pi / 4],
                domain_filename="push_t",
            )
        sim.reset()
        states, contacts = [sim._get_obs()], [sim.n_contact_points]
        t = case["anchor"]
        try:
            for i, cmd in enumerate(actions):
                if perturb and t <= i < t + 4:
                    cmd = np.clip(cmd + [5.0, -3.0], 0.0, 512.0)
                sim.step(cmd / 100.0 if source == "dino" else cmd)
                states.append(sim._get_obs())
                contacts.append(sim.n_contact_points)
            return np.array(states), np.array(contacts)
        finally:
            sim.close()

    results = []
    for case in examples:
        base, c = replay(case, False)
        branch, cp = replay(case, True)
        o = np.array(case["obs"])
        t = case["anchor"]
        xy, angle = pose_error(base, o)
        if case["contacts"] is None:
            disagreements = None
        else:
            disagreements = int(np.count_nonzero((c > 0) != (np.array(case["contacts"]) > 0)))
        results.append(
            dict(
                id=case["id"],
                anchor=t,
                commands=len(base) - 1,
                max_source_replay_error_px=xy,
                max_source_wrapped_angle_rad=angle,
                reconstructed_contact_mismatches=disagreements,
                contact_ticks=int(np.count_nonzero(c[1:])),
                native_branch_response=(branch[-1] - base[-1]).tolist(),
                source_baseline=base[-1],
                source_branch=branch[-1],
                source_contacts=c.tolist(),
                source_branch_contacts=cp.tolist(),
            )
        )
    return dict(
        pymunk_version=version,
        physics_code_sha256=FILES[source][1],
        render="disabled; using original source low-dimensional methods",
        source_native_steps=sum(2 * r["commands"] for r in results),
        cases=results,
    )


if __name__ == "__main__":
    name, inp, out = sys.argv[1:]
    write_json(out, _worker(name, read(inp)))
