"""Only canonical original demonstrations can supply fitting rows."""

from functools import lru_cache
import hashlib
import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np


TASKS = ("single_route", "two_routes", "pusht")
SPLIT_SEED = 20261120


def canonical_hash(value):
    return hashlib.sha256(
        json.dumps(value, separators=(",", ":"), sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def sha256(path):
    with Path(path).open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


@lru_cache(maxsize=64)
def _verified_payload(path, device, inode, size, mtime_ns, ctime_ns, expected):
    # stat fields are part of the cache key. An atomic replacement or an in-place
    # edit invalidates the cached digest in this process.
    if sha256(path) != expected:
        raise ValueError(f"checksum mismatch on original payload {path.name}")


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as file:
        json.dump(value, file, indent=2, allow_nan=False)
        file.write("\n")
        file.flush()
        os.fsync(file.fileno())
    os.replace(file.name, path)


def split_ids(n):
    ids = np.random.Generator(np.random.PCG64(SPLIT_SEED)).permutation(n).tolist()
    a, b = 9 * n // 10, 9 * n // 10 + n // 20
    return {"train": ids[:a], "validation": ids[a:b], "test": ids[b:]}


def _like(x, value):
    if isinstance(x, np.ndarray):
        return np.asarray(value, dtype=x.dtype if x.dtype.kind == "f" else np.float32)
    return x.new_tensor(value)


def project(task, commands):
    if task not in TASKS:
        raise ValueError(f"unknown task {task}")
    if isinstance(commands, (np.ndarray, list, tuple)):
        a = np.asarray(commands)
        if task == "pusht":
            return np.clip(a, 0, 512)
        return a / np.maximum(1.0, np.linalg.norm(a, axis=-1, keepdims=True) / 2.5)
    if task == "pusht":
        return commands.clamp(0, 512)
    return commands / (commands.norm(dim=-1, keepdim=True) / 2.5).clamp(min=1)


class Normalizer:
    def __init__(self, record):
        self.record = record
        self.task = record["task"]
        self.d = 6 if self.task == "pusht" else 4

    def obs(self, x):
        y = (x[..., :4] - _like(x, self.record["obs_mean"])) / _like(x, self.record["obs_std"])
        if self.task != "pusht":
            return y
        a = x[..., 4:5]
        if isinstance(x, np.ndarray):
            return np.concatenate((y, np.sin(a), np.cos(a)), axis=-1)
        import torch

        return torch.cat((y, a.sin(), a.cos()), dim=-1)

    def decode_obs(self, x):
        y = x[..., :4] * _like(x, self.record["obs_std"]) + _like(x, self.record["obs_mean"])
        if self.task != "pusht":
            return y
        if isinstance(x, np.ndarray):
            return np.concatenate((y, np.arctan2(x[..., 4:5], x[..., 5:6])), axis=-1)
        import torch

        return torch.cat((y, torch.atan2(x[..., 4:5], x[..., 5:6])), dim=-1)

    def action(self, x):
        return (x - _like(x, self.record["action_mean"])) / _like(x, self.record["action_std"])

    def decode_action(self, x):
        return x * _like(x, self.record["action_std"]) + _like(x, self.record["action_mean"])


@dataclass(frozen=True)
class Episode:
    obs: np.ndarray
    actions: np.ndarray
    images: np.ndarray | None = None
    contacts: np.ndarray | None = None
    id: int | None = None


class Dataset:
    """Immutable, memory-mapped episode views. Fit consumers must call require_train."""

    @classmethod
    def open(cls, root, task, train_limit=None):
        if task not in TASKS:
            raise ValueError("task must name an original demonstration collection")
        root = Path(root)
        if {
            "development_diagnostics",
            "final_prediction_tests",
            "final_policy_tests",
            "synthetic_training",
        }.intersection(root.resolve().parts):
            raise ValueError(
                "evaluation or synthetic namespaces cannot supply original-data parents"
            )
        directory = root / "original_data" / task
        if directory.resolve() != root.resolve() / "original_data" / task:
            raise ValueError("original data namespace cannot be redirected")
        meta = json.loads((directory / "dataset.json").read_text())
        if meta["source_kind"] != "original_demonstrations" or meta["task"] != task:
            raise ValueError("fitting requires original demonstrations of the requested task")
        self = cls()
        self.root, self.task, self.meta = root, task, meta
        self.dataset_hash = meta["dataset_hash"]
        if (
            canonical_hash({k: v for k, v in meta.items() if k != "dataset_hash"})
            != self.dataset_hash
        ):
            raise ValueError("dataset manifest checksum mismatch")
        self._arrays = {}
        for name, entry in meta["arrays"].items():
            path = directory / (name + ".npy")
            stats = path.stat()
            if path.resolve().parent != directory.resolve() or stats.st_size != entry["bytes"]:
                raise ValueError(f"invalid original payload {name}")
            _verified_payload(
                path.resolve(),
                stats.st_dev,
                stats.st_ino,
                stats.st_size,
                stats.st_mtime_ns,
                stats.st_ctime_ns,
                entry["sha256"],
            )
            self._arrays[name] = np.load(path, mmap_mode="r", allow_pickle=False)
        self._ends = np.cumsum(meta["lengths"])
        split = json.loads((root / "splits" / (task + ".json")).read_text())
        if split["dataset_hash"] != self.dataset_hash or split["ids"] != split_ids(len(self._ends)):
            raise ValueError("episode IDs or split provenance mismatch")
        self.split = {k: list(v) for k, v in split["ids"].items()}
        if train_limit is not None and train_limit not in (40, 90, len(self.split["train"])):
            raise ValueError("train_limit must be 40, 90 or the full split")
        self.split["train"] = self.split["train"][:train_limit]
        self.split_hash = canonical_hash({"dataset_hash": self.dataset_hash, "ids": self.split})
        self._train = frozenset(self.split["train"])
        suffix = str(len(self._train))
        norm_path = root / "normalizers" / f"{task}-{suffix}.json"
        if not norm_path.exists():
            atomic_json(norm_path, self.fit_statistics())
        record = json.loads(norm_path.read_text())
        if record["split_hash"] != self.split_hash or record["source_ids"] != self.split["train"]:
            raise ValueError("normalization provenance mismatch")
        self.norm = Normalizer(record)
        self.norm_hash = self.normalizer_hash = canonical_hash(record)
        return self

    def verify_payloads(self):
        for name, entry in self.meta["arrays"].items():
            if sha256(self.root / "original_data" / self.task / (name + ".npy")) != entry["sha256"]:
                raise ValueError(f"checksum mismatch on original {name}")
        return True

    def require_train(self, episode_id):
        if int(episode_id) not in self._train:
            raise ValueError(f"episode {episode_id} is outside the active training split")

    def episode(self, i):
        if not isinstance(i, (int, np.integer)) or not 0 <= i < len(self._ends):
            raise IndexError(f"invalid episode ID {i}")
        sl = slice(0 if i == 0 else self._ends[i - 1], self._ends[i])
        a = self._arrays
        return Episode(
            a["obs"][sl],
            a["actions"][sl],
            a["images"][sl] if "images" in a else None,
            a["contacts"][sl] if "contacts" in a else None,
            int(i),
        )

    def fit_statistics(self):
        ids = self.split["train"]
        for i in ids:
            self.require_train(i)
        episodes = [self.episode(i) for i in ids]
        result = {
            "task": self.task,
            "dataset_hash": self.dataset_hash,
            "source_ids": ids,
            "split_hash": self.split_hash,
            "method": "population standard deviation, floor 1e-6",
        }
        for name, chunks in (
            ("obs", [e.obs[:, :4] for e in episodes]),
            ("action", [e.actions for e in episodes]),
        ):
            x = np.concatenate(chunks).astype(np.float64)
            result[name + "_mean"] = x.mean(0).tolist()
            result[name + "_std"] = x.std(0).clip(min=1e-6).tolist()
        return result
