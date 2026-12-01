"""Original geometric-study observations, applied actions and complete causal histories."""

import fcntl
import os
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from rechunk.artifacts import digest, file_hash, read, write_json
from rechunk.data import Dataset, Episode, Normalizer, prepare_pusht
from rechunk.data.prepare import ARCHIVE_SHA


@dataclass(frozen=True)
class TaskSpec:
    task: str
    native_observations: tuple
    encoded_observations: tuple
    actions: tuple
    low: tuple
    high: tuple
    max_steps: int
    termination: str
    metrics: tuple
    dt: float = 0.1
    L: int = 2
    version: int = 1

    @property
    def action_dim(self):
        return len(self.actions)

    @property
    def obs_dim(self):
        return len(self.encoded_observations)

    @property
    def native_obs_dim(self):
        return len(self.native_observations)

    @property
    def history_dim(self):
        return 2 * self.obs_dim + self.action_dim

    def project(self, u):
        if torch.is_tensor(u):
            return torch.clamp(u, u.new_tensor(self.low), u.new_tensor(self.high))
        return np.clip(u, self.low, self.high)


PENDULUM = TaskSpec(
    "pendulum_recovery",
    ("theta_rad",),
    ("normalized_theta",),
    ("torque",),
    (-8.0,),
    (8.0,),
    80,
    "left upright region abs(theta)>=pi/2 or physical clock 80",
    ("ten_step_hold_after_disturbance", "theta_rad", "omega_rad_s", "torque"),
)
PUSHT = TaskSpec(
    "pusht",
    ("pusher_x", "pusher_y", "block_x", "block_y", "block_angle_rad"),
    (
        "normalized_pusher_x",
        "normalized_pusher_y",
        "normalized_block_x",
        "normalized_block_y",
        "sin_block_angle",
        "cos_block_angle",
    ),
    ("pusher_target_x", "pusher_target_y"),
    (0.0, 0.0),
    (512.0, 512.0),
    300,
    "coverage>0.95 or 300 native commands",
    ("coverage", "success"),
)
SPECS = {s.task: s for s in (PENDULUM, PUSHT)}
DATA_SEED = 20261120


class ScalarNormalizer:
    def __init__(self, record):
        self.record = record

    @staticmethod
    def _like(x, v):
        return x.new_tensor(v) if torch.is_tensor(x) else np.asarray(v)

    def obs(self, x):
        return (x - self._like(x, self.record["obs_mean"])) / self._like(x, self.record["obs_std"])

    def decode_obs(self, x):
        return x * self._like(x, self.record["obs_std"]) + self._like(x, self.record["obs_mean"])

    def action(self, x):
        return (x - self._like(x, self.record["action_mean"])) / self._like(
            x, self.record["action_std"]
        )

    def decode_action(self, x):
        return x * self._like(x, self.record["action_std"]) + self._like(
            x, self.record["action_mean"]
        )


class PushTNormalizer(Normalizer):
    """Keep archived pose precision, evaluating the normalized angle chart in float64."""

    @staticmethod
    def _values(x):
        return x if torch.is_tensor(x) else np.asarray(x, dtype=np.float64)

    def obs(self, x):
        return super().obs(self._values(x))

    def decode_obs(self, x):
        return super().decode_obs(self._values(x))

    def action(self, x):
        return super().action(self._values(x))

    def decode_action(self, x):
        return super().decode_action(self._values(x))


def pendulum_step(state, action):
    """Semi-implicit physical step in rad, rad/s and native torque; no expert call."""
    theta, omega = np.asarray(state, dtype=np.float64)
    torque = float(np.asarray(action).reshape(()))
    if not np.isfinite([theta, omega, torque]).all():
        raise ValueError("nonfinite physical state or command")
    omega_next = omega + 0.1 * (9.81 * np.sin(theta) - 0.15 * omega + np.clip(torque, -8, 8))
    return np.array([theta + 0.1 * omega_next, omega_next])


def _collect_pendulum(directory):
    angles_stream, split_stream = np.random.SeedSequence(DATA_SEED).spawn(2)
    angles = np.random.default_rng(angles_stream).uniform(0.35, 0.45, 45)
    permutation = np.random.default_rng(split_stream).permutation(45)
    groups = {
        k: v.tolist()
        for k, v in zip(
            ("train", "validation", "test"), np.split(permutation, [20, 25]), strict=True
        )
    }
    split = {k: [2 * g + i for g in v for i in range(2)] for k, v in groups.items()}
    obs = np.empty((90, 81, 1))
    actions = np.empty((90, 80, 1))
    records = []
    for group, theta0 in enumerate(angles):
        for gain, (kp, kd) in enumerate(((4, 4), (6, 5))):
            eid = group * 2 + gain
            state = np.array([theta0, 0.0])
            obs[eid, 0] = theta0
            for t in range(80):
                theta, omega = state
                u = np.clip(-9.81 * np.sin(theta) + 0.15 * omega - kp * theta - kd * omega, -8, 8)
                state = pendulum_step(state, u)
                actions[eid, t] = u
                obs[eid, t + 1] = state[0]
            records.append(
                dict(
                    episode_id=eid,
                    group_id=group,
                    kp=kp,
                    kd=kd,
                    theta_initial=theta0,
                    omega_initial=0.0,
                )
            )
    norm = dict(task=PENDULUM.task, source_ids=split["train"])
    for key, array in (("obs", obs), ("action", actions)):
        x = array[split["train"]].reshape(-1, 1)
        norm[key + "_mean"] = x.mean(axis=0).tolist()
        norm[key + "_std"] = x.std(axis=0).clip(min=1e-6).tolist()
    arrays = {}
    for key, value in (("obs", obs), ("actions", actions)):
        path = directory / (key + ".npy")
        np.save(path, value)
        arrays[key] = file_hash(path)
    return dict(
        arrays=arrays,
        groups=groups,
        split=split,
        episodes=records,
        data_seed=DATA_SEED,
        generation="paired clipped PD collection; semi-implicit Euler v1",
        normalizer=norm,
        transition_clock="80 applied commands, 81 measured angles",
    )


def _pusht_parent(root):
    # Prefer the existing original payload even when the experiment root is elsewhere.
    candidates = [root.parent, root, Path(__file__).resolve().parents[3] / "artifacts"]
    override = os.getenv("RECHUNK_ORIGINAL_ROOT")
    if override:
        candidates = [Path(override)]
    for p in candidates:
        if (p / "original_data/pusht/dataset.json").is_file():
            return Dataset.open(p, "pusht")
    return prepare_pusht(candidates[0] if override else root / "benchmark")


def prepare(task, root):
    root = Path(root).resolve()
    spec = SPECS[task]
    parent = root / "data"
    parent.mkdir(parents=True, exist_ok=True)
    path = parent / task
    with (parent / f".{task}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not path.exists():
            with tempfile.TemporaryDirectory(dir=parent) as scratch:
                staging = Path(scratch) / task
                staging.mkdir()
                if task == "pusht":
                    ds = _pusht_parent(root)
                    if ds.meta.get("archive_sha256") != ARCHIVE_SHA:
                        raise ValueError("original Push-T must be the pinned 206-episode release")
                    payload = dict(
                        original_root=os.path.relpath(ds.root.resolve(), path),
                        dataset_hash=ds.dataset_hash,
                        split_hash=ds.split_hash,
                        normalizer_hash=ds.norm_hash,
                        archive_sha256=ARCHIVE_SHA,
                        transition_clock="pre-command rows; final applied action lacks successor",
                    )
                else:
                    payload = _collect_pendulum(staging)
                manifest = dict(
                    task=task,
                    task_spec=asdict(spec),
                    source_kind="original_demonstrations",
                    history_layout=[
                        "encoded_obs[t-1]",
                        "encoded_obs[t]",
                        "encoded_applied_action[t-1]",
                    ],
                    **payload,
                )
                write_json(
                    staging / "manifest.json", {**manifest, "manifest_hash": digest(manifest)}
                )
                staging.rename(path)
    return Data.open(task, root)


class Data:
    @classmethod
    def open(cls, task, root):
        data = cls()
        data.spec = SPECS[task]
        data.task, data.root = task, Path(root).resolve()
        path = data.root / "data" / task
        manifest = read(path / "manifest.json")
        checksum = manifest.pop("manifest_hash")
        if (
            digest(manifest) != checksum
            or manifest.get("task") != task
            or manifest.get("source_kind") != "original_demonstrations"
            or digest(manifest["task_spec"]) != digest(asdict(data.spec))
        ):
            raise ValueError("original demonstration manifest or task definition mismatch")
        data.manifest = manifest
        data.original = None
        if task == "pusht":
            ds = Dataset.open((path / manifest["original_root"]).resolve(), task)
            if ds.meta["archive_sha256"] != ARCHIVE_SHA or (
                ds.dataset_hash,
                ds.split_hash,
                ds.norm_hash,
            ) != tuple(manifest[k] for k in ("dataset_hash", "split_hash", "normalizer_hash")):
                raise ValueError("Push-T original dataset, split or normalization identity changed")
            data.original, data.norm, data.split = ds, PushTNormalizer(ds.norm.record), ds.split
            ids = ds.dataset_hash, ds.split_hash, ds.norm_hash
        else:
            for name in ("obs", "actions"):
                array_path = path / (name + ".npy")
                if file_hash(array_path) != manifest["arrays"][name]:
                    raise ValueError(f"original {name} payload checksum mismatch")
                setattr(data, "_" + name, np.load(array_path, mmap_mode="r"))
            data.split = manifest["split"]
            if (
                [len(data.split[k]) for k in ("train", "validation", "test")] != [40, 10, 40]
                or sorted(e for ids_ in data.split.values() for e in ids_) != list(range(90))
                or any({e ^ 1 for e in ids_} != set(ids_) for ids_ in data.split.values())
                or manifest["normalizer"]["source_ids"] != data.split["train"]
            ):
                raise ValueError("invalid pendulum grouped split or fitting lineage")
            data.norm = ScalarNormalizer(manifest["normalizer"])
            ids = (
                digest(
                    {
                        "arrays": manifest["arrays"],
                        "episodes": manifest["episodes"],
                        "generation": manifest["generation"],
                        "seed": manifest["data_seed"],
                    }
                ),
                digest(data.split),
                digest(manifest["normalizer"]),
            )
        data.ids = dict(zip(("dataset_hash", "split_hash", "normalizer_hash"), ids, strict=True))
        data.ids["task_spec_hash"] = digest(asdict(data.spec))
        data._split_ids = {k: tuple(v) for k, v in data.split.items()}
        data.action_dim, data.obs_dim = data.spec.action_dim, data.spec.obs_dim
        data.project = data.spec.project
        return data

    def check_lineage(self):
        if (
            any(tuple(self.split[k]) != v for k, v in self._split_ids.items())
            or digest(self.norm.record) != self.ids["normalizer_hash"]
        ):
            raise ValueError("original split or normalization changed after verified loading")

    def episode(self, eid):
        if self.original is not None:
            return self.original.episode(eid)
        if not isinstance(eid, (int, np.integer)) or eid < 0 or eid >= len(self._obs):
            raise IndexError("invalid original episode")
        return Episode(self._obs[eid], self._actions[eid], id=int(eid))

    def metadata(self, eid):
        return (
            dict(episode_id=int(eid), group_id=int(eid))
            if self.original is not None
            else self.manifest["episodes"][eid]
        )

    def ep_state(self, eid, t):
        if self.task != PENDULUM.task:
            raise ValueError("Push-T physical state requires verified full-prefix replay")
        obs = self.episode(eid).obs
        if not 0 <= t < len(obs):
            raise IndexError("invalid physical clock")
        return np.array([obs[t, 0], (obs[t, 0] - obs[t - 1, 0]) / self.spec.dt if t else 0.0])

    def history_from(self, observations, applied_actions, *, policy=False):
        if len(observations) < 1 or len(observations) != len(applied_actions) + 1:
            raise ValueError(
                "history needs one current observation after the previously applied commands"
            )
        complete = len(applied_actions) > 0
        if self.task == PENDULUM.task and not complete:
            raise ValueError("pendulum decisions begin at genuine h[1]")
        previous, current = observations[-2 if complete else -1], observations[-1]
        a = (
            self.norm.action(np.asarray(applied_actions[-1]))
            if complete
            else np.zeros(self.action_dim)
        )
        h = np.concatenate(
            (
                self.norm.obs(np.asarray(previous)),
                self.norm.obs(np.asarray(current)),
                np.asarray(a).reshape(self.action_dim),
            )
        ).astype(np.float64, copy=False)
        return np.concatenate((h, [complete, True, complete])) if policy else h

    def history(self, eid, t):
        if t < 1:
            raise ValueError(
                "geometric histories require both measured observations and prior command"
            )
        ep = self.episode(eid)
        if t >= len(ep.obs):
            raise IndexError("history outside measured observation clock")
        return self.history_from(ep.obs[t - 1 : t + 1], ep.actions[t - 1 : t])

    def policy_history(self, eid, t):
        ep = self.episode(eid)
        if not 0 <= t < len(ep.obs):
            raise IndexError("invalid policy clock")
        return self.history_from(
            ep.obs[max(0, t - 1) : t + 1], ep.actions[max(0, t - 1) : t], policy=True
        )

    def correction_times(self, eid, H=16, K=4, B=4, L_f=8):
        if not 1 <= B <= H or K < 1 or L_f < 0:
            raise ValueError("invalid correction horizons")
        ep = self.episode(eid)
        return range(K, len(ep.obs) - K - max(H, B + L_f), K)

    def policy_times(self, eid, H=16):
        ep = self.episode(eid)
        return range(1 if self.task == PENDULUM.task else 0, len(ep.actions) - H + 1)

    def model_times(self, eid, horizon=1):
        ep = self.episode(eid)
        return range(1, len(ep.obs) - horizon)
