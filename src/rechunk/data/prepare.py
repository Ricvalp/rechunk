"""One-time freezing and checksum-bound inspection of the two original data sources."""

import contextlib
import fcntl
import hashlib
import os
from pathlib import Path
import shutil
import urllib.request

import numpy as np

from .core import Dataset, SPLIT_SEED, atomic_json, canonical_hash, sha256, split_ids
from rechunk.histories import valid_anchors

ARCHIVE_URL = "https://diffusion-policy.cs.columbia.edu/data/training/pusht.zip"
ARCHIVE_SHA = "63d52a114a3f010861f0181309d165b7d69133ccae426ece2fc94caed147bdf9"
UPSTREAM = "5ba07ac6661db573af695b419a7947ecb704690f"


@contextlib.contextmanager
def _collection(root, task):
    path = Path(root) / "original_data" / task
    path.mkdir(parents=True, exist_ok=True)
    with (path / ".prepare.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield path


def _finish(root, task, path, lengths, names, details):
    arrays = {}
    for name in names:
        p = path / (name + ".npy")
        x = np.load(p, mmap_mode="r")
        arrays[name] = {
            "sha256": sha256(p),
            "shape": list(x.shape),
            "dtype": x.dtype.name,
            "bytes": p.stat().st_size,
        }
    lengths = list(map(int, lengths))
    meta = {
        "source_kind": "original_demonstrations",
        "schema_version": 1,
        "task": task,
        "command_dt": 0.1,
        "arrays": arrays,
        "lengths": lengths,
        **details,
    }
    meta["dataset_hash"] = canonical_hash(meta)
    ids = split_ids(len(lengths))
    split = {
        "dataset_hash": meta["dataset_hash"],
        "seed": SPLIT_SEED,
        "generator": "numpy.PCG64",
        "ids": ids,
        "split_hash": canonical_hash({"dataset_hash": meta["dataset_hash"], "ids": ids}),
    }
    atomic_json(Path(root) / "splits" / (task + ".json"), split)
    atomic_json(path / "dataset.json", meta)


def _counts(ds):
    lengths = ds.meta["lengths"]
    by_split = {}
    for k, ids in ds.split.items():
        n = [lengths[i] for i in ids]
        by_split[k] = {
            "episodes": len(n),
            "rows": sum(n),
            "measured_transitions": sum(z - 1 for z in n),
            "policy_windows": sum(len(valid_anchors(z, "policy")) for z in n),
            "teacher_windows": sum(len(valid_anchors(z, "teacher")) for z in n),
            "excluded_incomplete_teacher_start": sum(z >= 20 for z in n),
        }
    return by_split


def inspect_dataset(ds):
    ds.verify_payloads()
    path = ds.root / "original_data" / ds.task
    digests = []
    for i in range(len(ds.meta["lengths"])):
        e = ds.episode(i)
        h = hashlib.sha256()
        h.update(e.obs.tobytes())
        h.update(e.actions.tobytes())
        digests.append(h.hexdigest())
    duplicates = [
        [i for i, d in enumerate(digests) if d == digest]
        for digest in sorted(set(digests))
        if digests.count(digest) > 1
    ]
    result = {
        "task": ds.task,
        "dataset_hash": ds.dataset_hash,
        "split_hash": ds.split_hash,
        "normalizer_hash": ds.norm_hash,
        "ids": ds.split,
        "lengths": ds.meta["lengths"],
        "counts": _counts(ds),
        "windows": {"L": 2, "K": 4, "H": 16, "B": 4, "L_f": 2},
        "duplicate_obs_and_action_episode_groups": duplicates,
        "source_schema": ds.meta["source_schema"],
        "arrays": ds.meta["arrays"],
    }
    full = len(ds.split["train"]) == 9 * len(ds.meta["lengths"]) // 10
    name = "inspection.json" if full else f"inspection-train-{len(ds.split['train'])}.json"
    atomic_json(path / name, result)
    return result


def prepare_toy(root, variant="single_route"):
    if variant not in ("single_route", "two_routes"):
        raise ValueError("unknown fixed toy variant")
    with _collection(root, variant) as path:
        if not (path / "dataset.json").exists():
            from rechunk.environments.toy import demo

            base = 310000 if variant == "single_route" else 420000
            records, lengths, obs, actions, attempts = [], [], [], [], []
            for episode in range(200):
                seed = base + episode
                direction = -1 if variant == "two_routes" and episode % 2 else 1
                result, entry = demo(variant, seed, direction)
                attempts.append(entry)
                if result is None:
                    raise ValueError(f"fixed demo seed {seed} failed feasibility: {entry}")
                o, a = result
                obs.append(o)
                actions.append(a)
                lengths.append(len(o))
                records.append(entry)
            np.save(path / "obs.npy", np.concatenate(obs))
            np.save(path / "actions.npy", np.concatenate(actions))
            _finish(
                root,
                variant,
                path,
                lengths,
                ("obs", "actions"),
                {
                    "collector": "inverse discrete dynamics of timed Hermite paths v1",
                    "source_schema": {"state": "float64[N,4]", "action": "float64[N,2]"},
                    "generation": records,
                    "attempted_seeds": [r["seed"] for r in attempts],
                    "rejected_seeds": [],
                },
            )
        ds = Dataset.open(root, variant)
        inspect_dataset(ds)
    return ds


def prepare_pusht(root, archive=None):
    import zarr

    with _collection(root, "pusht") as path:
        if (path / "dataset.json").exists():
            ds = Dataset.open(root, "pusht")
            inspect_dataset(ds)
            return ds
        zip_path = path / "pusht.zip"
        if archive is not None and Path(archive).resolve() != zip_path.resolve():
            if sha256(archive) != ARCHIVE_SHA:
                raise ValueError("input is not the pinned original archive")
            shutil.copyfile(archive, zip_path)
        if not zip_path.exists():
            part = path / "pusht.zip.part"
            with urllib.request.urlopen(ARCHIVE_URL, timeout=90) as src, part.open("wb") as dest:
                shutil.copyfileobj(src, dest)
            if sha256(part) != ARCHIVE_SHA:
                raise ValueError("download checksum mismatch")
            os.replace(part, zip_path)
        if sha256(zip_path) != ARCHIVE_SHA:
            raise ValueError("original Push-T archive checksum mismatch")
        with zarr.ZipStore(str(zip_path), mode="r") as store:
            group = zarr.open_group(store=store, mode="r", path="pusht/pusht_cchi_v7_replay.zarr")
            ends = group["meta/episode_ends"][:]
            rows = int(ends[-1])
            lengths = np.diff(ends, prepend=0)
            if len(ends) != 206 or rows != 25650 or min(lengths) < 2:
                raise ValueError("unexpected fixed release boundaries")
            schema = {"meta/episode_ends": {"shape": list(ends.shape), "dtype": str(ends.dtype)}}
            keys = {"state": "obs", "action": "actions", "img": "images", "n_contacts": "contacts"}
            for key, source in group["data"].arrays():
                if len(source) != rows:
                    raise ValueError(f"unmatched row count: {key}")
                out = None
                if key in keys:
                    dtype = np.uint8 if key == "img" else source.dtype
                    out = np.lib.format.open_memmap(
                        path / (keys[key] + ".npy"), mode="w+", dtype=dtype, shape=source.shape
                    )
                low, high = np.inf, -np.inf
                # Chunk-by-chunk validation also checks the raw recorded RGB dtype and values
                # before doing an exactly lossless conversion to an image-friendly uint8 mmap.
                for start in range(0, rows, source.chunks[0]):
                    sl = slice(start, min(rows, start + source.chunks[0]))
                    block = source[sl]
                    if not np.isfinite(block).all():
                        raise ValueError(f"nonfinite value in {key}")
                    low, high = min(low, float(block.min())), max(high, float(block.max()))
                    if key == "img" and (
                        low < 0 or high > 255 or not np.array_equal(block, block.astype(np.uint8))
                    ):
                        raise ValueError("RGB cannot be losslessly converted to uint8")
                    if out is not None:
                        out[sl] = block
                if out is not None:
                    out.flush()
                    del out
                schema["data/" + key] = {
                    "shape": list(source.shape),
                    "dtype": str(source.dtype),
                    "min": low,
                    "max": high,
                    "chunks": list(source.chunks),
                }
            _finish(
                root,
                "pusht",
                path,
                lengths,
                keys.values(),
                {
                    "download_url": ARCHIVE_URL,
                    "archive_sha256": ARCHIVE_SHA,
                    "upstream_revision": UPSTREAM,
                    "source_schema": schema,
                    "source_license": "No separate data license in archive; original repository MIT.",
                },
            )
        ds = Dataset.open(root, "pusht")
        inspect_dataset(ds)
        return ds
