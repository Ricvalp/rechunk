"""Data-only policy records. The training and proposal paths have no simulator dependency."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from rechunk.data import Dataset, history


def file_digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def require_original(ds):
    if not isinstance(ds, Dataset) or ds.meta.get("source_kind") != "original_demonstrations":
        raise ValueError(
            "policy fitting and frozen proposals require canonical original demonstrations"
        )


def data_ids(ds):
    return {
        "dataset_hash": ds.dataset_hash,
        "split_hash": ds.split_hash,
        "normalizer_hash": ds.norm_hash,
    }


def verify_ids(data, ds):
    for name, value in data_ids(ds).items():
        if data.get(name) != value:
            raise ValueError(f"policy input {name} mismatch")


def reject_evaluation_path(path):
    forbidden = {"development_diagnostics", "final_prediction_tests", "final_policy_tests"}
    if forbidden.intersection(Path(path).resolve().parts):
        raise ValueError("evaluation artifact cannot be a policy fitting parent")


def encoded_history(ep, t, L, norm):
    features, mask = history(ep, t, L, norm)
    return np.asarray(np.concatenate((features, mask)), dtype=np.float32)


@dataclass
class Anchors:
    ids: list
    histories: np.ndarray
    targets: np.ndarray
    groups: dict

    @classmethod
    def recorded(cls, ds, episodes, L, H, K, *, fitting=True):
        ids, histories, targets, groups = [], [], [], {}
        for e in episodes:
            e = int(e)
            if fitting:
                ds.require_train(e)
            ep = ds.episode(e)
            for t in range(0, len(ep.actions) - H + 1, K):
                groups.setdefault(t, []).append(len(ids))
                ids.append((e, t))
                histories.append(encoded_history(ep, t, L, ds.norm))
                targets.append(ds.norm.action(ep.actions[t : t + H]))
        if not ids:
            raise ValueError("no complete policy anchors in this split")
        return cls(ids, np.array(histories, np.float32), np.array(targets, np.float32), groups)


class NoAcceptedLabels(ValueError):
    def __init__(self):
        super().__init__("no_accepted_labels")


def load_labels(path, ds, cfg):
    """Verify serialized accepted training triples, including each original episode parent."""
    path = Path(path)
    if path.is_dir():
        path = path / "manifest.json"
    reject_evaluation_path(path)
    manifest = json.loads(path.read_text())
    verify_ids(manifest, ds)
    for key in ("M", "B", "L_f"):
        if key in cfg and key in manifest.get("config", {}) and cfg[key] != manifest["config"][key]:
            raise ValueError(f"label generation and student configure different {key}")
    if (
        manifest.get("source_kind") != "model_generated_training_target"
        or manifest.get("source_split") != "train"
    ):
        raise ValueError("synthetic dataset is not a training label manifest")
    payload = (path.parent / manifest["examples"]).resolve()
    if not payload.is_relative_to(path.parent.resolve()):
        raise ValueError("label payload must lie under its manifest directory")
    reject_evaluation_path(payload)
    if file_digest(payload) != manifest["sha256"]:
        raise ValueError("accepted-example checksum mismatch")
    for key in ("world_model_checkpoint_hash", "proposal_checkpoint_hash", "teacher_config_hash"):
        if not manifest.get(key):
            raise ValueError(f"missing label parent {key}")
    rows = [json.loads(line) for line in payload.read_text().splitlines() if line.strip()]
    if len(rows) != manifest["count"]:
        raise ValueError("accepted-example count mismatch")
    if not rows:
        raise NoAcceptedLabels()
    ids = set()
    hist, cache, target = [], [], []
    for row in rows:
        verify_ids(row, ds)
        ds.require_train(row["episode_id"])
        if (
            any(
                row.get(key) != manifest[key]
                for key in (
                    "source_split",
                    "source_kind",
                    "world_model_checkpoint_hash",
                    "proposal_checkpoint_hash",
                    "teacher_config_hash",
                )
            )
            or row.get("accepted") is not True
            or row.get("evaluation_only", False)
        ):
            raise ValueError("training label has incompatible provenance")
        if any(row.get(key) != cfg[key] for key in ("H", "K", "L")):
            raise ValueError("training label and policy horizons differ")
        if row["example_id"] in ids:
            raise ValueError("duplicate synthetic example ID")
        ids.add(row["example_id"])
        if (
            row["t"] < cfg["L"] - 1
            or row["t"] % cfg["K"]
            or row["q"] != row["t"] + cfg["K"]
            or row["q"] + cfg["H"] > len(ds.episode(row["episode_id"]).actions)
        ):
            raise ValueError("invalid synthetic target anchor")
        hist.append(np.concatenate((row["history"], row["history_mask"])))
        cache.append(ds.norm.action(np.asarray(row["cache"])))
        key = "reference_target" if cfg["method"] == "R+E" else "target"
        target.append(ds.norm.action(np.asarray(row[key])))
    arrays = [np.array(items, np.float32) for items in (hist, cache, target)]
    ep = ds.episode(rows[0]["episode_id"])
    d = len(ds.norm.obs(ep.obs[0]))
    action_dim = ep.actions.shape[-1]
    shapes = (
        (cfg["L"] * d + (cfg["L"] - 1) * action_dim + 2 * cfg["L"] - 1,),
        (cfg["H"] - cfg["K"], action_dim),
        (cfg["H"], action_dim),
    )
    for arr, shape in zip(arrays, shapes):
        if arr.shape[1:] != shape or not np.isfinite(arr).all():
            raise ValueError(f"invalid accepted training triple shape/values, expected {shape}")
    return dict(
        hist=arrays[0],
        cache=arrays[1],
        target=arrays[2],
        rows=rows,
        manifest_hash=file_digest(path),
    )


def make_batch(anchors, bank, labels, orig_idxs, synthetic_idxs, cfg):
    H, K = cfg["H"], cfg["K"]
    hist = anchors.histories[orig_idxs]
    target = anchors.targets[orig_idxs]
    if len(synthetic_idxs):
        hist = np.concatenate((hist, labels["hist"][synthetic_idxs]))
        target = np.concatenate((target, labels["target"][synthetic_idxs]))
    cache = np.zeros((len(hist), H, target.shape[-1]), np.float32)
    mask = np.zeros((len(hist), H, 1), np.float32)
    if cfg["method"] in ("R", "R+C", "R+E"):
        cache[: len(orig_idxs), : H - K] = bank[orig_idxs]
        mask[: len(orig_idxs), : H - K] = np.array([anchors.ids[i][1] > 0 for i in orig_idxs])[
            :, None, None
        ]
        if len(synthetic_idxs):
            cache[len(orig_idxs) :, : H - K] = labels["cache"][synthetic_idxs]
            mask[len(orig_idxs) :, : H - K] = 1
    return hist, cache, mask, target
