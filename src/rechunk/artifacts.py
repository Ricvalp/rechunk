"""Portable immutable stage manifests and atomic, finite JSON records."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
import tempfile
from pathlib import Path

import numpy as np


def serial(value):
    if isinstance(value, np.ndarray):
        return serial(value.tolist())
    if isinstance(value, np.generic):
        return serial(value.item())
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): serial(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [serial(v) for v in value]
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def digest(value):
    return hashlib.sha256(
        json.dumps(serial(value), sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def file_hash(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as f:
        try:
            json.dump(serial(value), f, allow_nan=False, separators=(",", ":"))
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        except BaseException:
            os.unlink(f.name)
            raise
    os.replace(f.name, path)
    return path


def read(path):
    return json.loads(Path(path).read_text())


def runtime():
    import torch

    def git(*args):
        p = subprocess.run(["git", *args], capture_output=True, text=True)
        return p.stdout.strip() if not p.returncode else None

    others = None
    if torch.cuda.is_available():
        try:
            gpu_procs = subprocess.run(
                ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
                capture_output=True,
                text=True,
                timeout=3,
                check=True,
            )
            others = sum(
                value.strip().isdigit() and int(value) != os.getpid()
                for value in gpu_procs.stdout.splitlines()
            )
        except (OSError, subprocess.SubprocessError):
            pass
    return dict(
        other_gpu_compute_contexts_at_start=others,
        revision=git("rev-parse", "HEAD"),
        dirty=bool(git("status", "--porcelain")),
        python=platform.python_version(),
        system=platform.platform(),
        cpu=platform.machine(),
        gpu=torch.cuda.get_device_name() if torch.cuda.is_available() else None,
        precision="float32",
        dependencies={
            p: importlib.metadata.version(p)
            for p in ("numpy", "torch", "scipy", "pymunk", "pygame", "zarr", "numcodecs")
        },
    )
