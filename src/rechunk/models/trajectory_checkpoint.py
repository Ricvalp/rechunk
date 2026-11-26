"""Resolve a live bootstrap ensemble without pausing or modifying the trainer."""

import hashlib
import io
import math
import os
from pathlib import Path
import tempfile
import time

import torch

from rechunk.artifacts import digest, file_hash, read
from .training import lineage


class _PublicationGap(Exception):
    """selected.pt is durable before the matching validation curve becomes visible."""


def _verify_identity(record, ds, config):
    parents = lineage(ds)
    expected = {
        **parents,
        "task": ds.task,
        "config": config,
        "config_hash": digest(config),
        "signature": digest({"config": config, **parents}),
    }
    for key, value in expected.items():
        if record.get(key) != value:
            raise ValueError(f"Ensemble checkpoint or receipt has inconsistent {key}")


def _member_best(run, i, ds, parent):
    directory = run / f"member_{i}"
    receipt_path = directory / "training.json"
    if not receipt_path.exists():
        if (directory / "selected.pt").exists() or (directory / "curve.json").exists():
            raise ValueError(f"Member {i} has outputs without a training receipt")
        return None
    receipt = read(receipt_path)
    config = {
        **parent["config"],
        "family": "state",
        "seed": parent["config"]["seed"] + i,
        "bootstrap": True,
    }
    _verify_identity(receipt, ds, config)
    status = receipt["status"]
    if status not in ("running", "completed"):
        raise ValueError(f"Unexpected training status for member {i}: {status}")
    curve_path = directory / "curve.json"
    checkpoint = directory / "selected.pt"
    if not curve_path.exists():
        if status == "completed":
            raise ValueError(f"Completed member {i} lacks its validation curve")
        if checkpoint.exists():
            raise _PublicationGap
        return None
    curve = read(curve_path)
    # Strict improvement in the trainer retains the earliest checkpoint in a tie.
    finite = [r for r in curve if r["score"] is not None and math.isfinite(r["score"])]
    if not finite:
        if status == "completed" or checkpoint.exists():
            raise ValueError(f"Member {i} checkpoint lacks a finite validation score")
        return None
    best = min(finite, key=lambda row: (row["score"], row["step"]))
    if not checkpoint.is_file():
        raise ValueError(f"Member {i} validation curve has no selected checkpoint")
    if status == "completed" and (
        receipt["selected_step"] != best["step"]
        or receipt["best_score"] != best["score"]
        or receipt["final_step"] != curve[-1]["step"]
        or receipt["checkpoint_hash"] != file_hash(checkpoint)
    ):
        raise ValueError(f"Completed member {i} disagrees with its validation curve or checksum")
    return i, receipt, best, checkpoint


def _load_bytes(checkpoint):
    # One open of the source pins its inode across a concurrent os.replace by the trainer.
    data = checkpoint.read_bytes()
    return (
        data,
        hashlib.sha256(data).hexdigest(),
        torch.load(io.BytesIO(data), map_location="cpu", weights_only=True),
    )


def _publish(root, data, checksum):
    directory = root / "development_diagnostics" / "checkpoint_snapshots" / checksum
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "selected.pt"
    if not path.exists():
        with tempfile.NamedTemporaryFile(dir=directory, delete=False) as temp:
            tmp = Path(temp.name)
            try:
                temp.write(data)
                temp.flush()
                os.fsync(temp.fileno())
                try:
                    # Readers see the complete copy. Concurrent publishers cannot replace it.
                    os.link(tmp, path)
                except FileExistsError:
                    pass
            finally:
                tmp.unlink(missing_ok=True)
    if file_hash(path) != checksum:
        raise ValueError(f"Existing checkpoint snapshot has a different checksum: {path}")
    return path


def _resolve(run, ds, root):
    parent_path = run / "training.json"
    parent = read(parent_path)
    config = parent["config"]
    if config["family"] not in ("ensemble", "state_ensemble"):
        raise ValueError("Select a five-member bootstrap ensemble run directory")
    _verify_identity(parent, ds, config)
    if parent["status"] not in ("running", "completed"):
        raise ValueError("Ensemble training receipt must be running or completed")
    candidates = []
    for i in range(5):
        candidate = _member_best(run, i, ds, parent)
        if candidate is not None:
            candidates.append(candidate)
    if not candidates:
        raise ValueError("No ensemble member has a saved validation checkpoint yet")
    i, receipt, best, checkpoint = min(candidates, key=lambda item: (item[2]["score"], item[0]))

    if parent["status"] == "completed":
        if len(candidates) != 5 or any(r["status"] != "completed" for _, r, _, _ in candidates):
            raise ValueError("Completed ensemble lacks five completed bootstrap members")
        entries = [
            {"path": str(p.relative_to(run)), "hash": r["checkpoint_hash"], "score": row["score"]}
            for _, r, row, p in candidates
        ]
        path = run / "selected.pt"
        _, checksum, archive = _load_bytes(path)
        _verify_identity(archive, ds, config)
        if (
            checksum != parent["checkpoint_hash"]
            or i != parent["selected_member"]
            or i != archive["selected"]
            or parent["best_score"] != best["score"]
            or entries != parent["members"]
            or entries != archive["members"]
        ):
            raise ValueError("Completed ensemble selection or archive checksum is inconsistent")
        return path, None

    data, checksum, weights = _load_bytes(checkpoint)
    _verify_identity(weights, ds, receipt["config"])
    if not isinstance(weights.get("model"), dict):
        raise ValueError("Selected member checkpoint lacks model weights")
    if receipt["status"] == "completed" and checksum != receipt["checkpoint_hash"]:
        raise ValueError("Selected member differs from its completed checksum")
    if weights["step"] != best["step"]:
        if receipt["status"] == "running":
            raise _PublicationGap
        raise ValueError("Selected member checkpoint step differs from its validation curve")
    if read(parent_path) != parent:
        raise _PublicationGap
    path = _publish(root, data, checksum)
    member = receipt["config"]
    return path, {
        "path": os.path.relpath(path, root),
        "checkpoint_hash": checksum,
        "family": member["family"],
        "seed": member["seed"],
        "L": member["L"],
        "selected_update": best["step"],
        "training_updates": None,
        "selected_member": i,
        "selection_score": best["score"],
        "source_run": os.path.relpath(run, root),
        "source_member": os.path.relpath(checkpoint.parent, root),
        "source_run_signature": parent["signature"],
        "source_member_signature": receipt["signature"],
        "training_status": "in_progress",
        "point_forecast": "best available bootstrap member",
    }


def resolve_ensemble_best(run_dir, ds, root):
    """Pin the validation winner among available members, or return the completed archive.

    An in-progress snapshot's identity depends on the selected weights and their provenance.
    Subsequent validation checks retaining those weights yield the same evaluation metadata.
    """
    run, root = Path(run_dir).resolve(), Path(root).resolve()
    for attempt in range(30):
        try:
            return _resolve(run, ds, root)
        except _PublicationGap:
            if attempt == 29:
                raise ValueError("Ensemble weights and validation curve are out of sync") from None
            time.sleep(0.1)
        except KeyError as exc:
            raise ValueError(f"Incomplete ensemble provenance: missing {exc.args[0]}") from exc
