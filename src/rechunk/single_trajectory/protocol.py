"""Immutable inputs and runtime protocol for the single-trajectory experiment."""

import fcntl
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import yaml

from rechunk.artifacts import digest, file_hash, write_json
from rechunk.geometric.protocol import checked, signed

REPO = Path(__file__).resolve().parents[3]
PROFILES = REPO / "configs" / "single_trajectory"


def config_at(path):
    path = Path(path)
    c = yaml.safe_load(path.read_text())
    if base := c.pop("inherits", None):
        parent = config_at(path.parent / base)
        c = {
            **parent,
            **{
                k: (
                    {**parent[k], **v}
                    if isinstance(v, dict) and isinstance(parent.get(k), dict)
                    else v
                )
                for k, v in c.items()
            },
        }
    if not (
        c["L"] == 2
        and 1 <= c["K"] <= c["H"]
        and c["L_f"] >= 0
        and c["B_panel"]
        and all(type(b) is int and 1 <= b <= c["H"] for b in c["B_panel"])
        and len(set(c["B_panel"])) == len(c["B_panel"])
    ):
        raise ValueError(
            "Invalid history, execution, correction or follow-through horizon"
        )
    if (
        len(set(c["student_seeds"])) != len(c["student_seeds"])
        or not c["student_seeds"]
    ):
        raise ValueError("Student seeds must be distinct and nonempty")
    if c["profile"] == "full_experiment" and len(c["student_seeds"]) < 3:
        raise ValueError(
            "Full comparison needs at least three independent student seeds"
        )
    e = c["evaluation"]
    if not (
        e["timeout"] == 300
        and e["pulse_len"] == 4
        and e["dwell"] > 0
        and min(e["caps"].values()) > 0
        and e["phase_window"] >= 0
    ):
        raise ValueError("Invalid evaluation clock or recovery criterion")
    if (
        not all(type(c[k]) is int for k in ("H", "K", "L", "L_f", "cpu_threads"))
        or c["cpu_threads"] < 1
    ):
        raise ValueError("Clocks and thread counts must be integers")
    if (
        min(c["bank"].values()) < 1
        or c["bank"]["sensitivity_origins"] > c["bank"]["cases"]
    ):
        raise ValueError("Insufficient validation bank budget")
    levels = c["domain"]["prefix_magnitudes_px"]
    if (
        not levels
        or not all(np.isfinite(v) and v > 0 for v in levels)
        or len(set(levels)) != len(levels)
    ):
        raise ValueError("Distinct, positive native perturbation scales are required")
    if c["domain"]["edit_radius_px"] != c["edit_radius"] or not all(
        0 < x < 1 for x in c["domain"]["interpolation_fractions"]
    ):
        raise ValueError("Teacher and measured perturbation domains disagree")
    if (
        set(e["extrapolation_magnitudes"]) & set(e["magnitudes"])
        or min(e["magnitudes"]) != 0
        or list(e["magnitudes"]).count(0) != 1
        or any(m <= max(e["magnitudes"]) for m in e["extrapolation_magnitudes"])
        or min(e["directions"], e["clocks_per_phase"]) < 1
    ):
        raise ValueError(
            "Invalid nominal / within-range / extrapolation evaluation panel"
        )
    return c


def source_hash():
    sources = (REPO / "src/rechunk").rglob("*.py")
    return digest(
        [
            (str(f.relative_to(REPO)), file_hash(f))
            for f in sorted(sources)
            if not f.name.startswith("report") and f.name not in ("wm_report.py",)
        ]
    )


# Dependencies are versioned separately so changing a downstream student or a renderer
# does not invalidate a previously trained dynamics model.
def stage_source(stage):
    paths = {
        "bank": [
            "single_trajectory/banks.py",
            "single_trajectory/data.py",
            "environments/pusht.py",
        ],
        "world-fit": [
            "single_trajectory/model.py",
            "geometric/models.py",
            "models/dynamics.py",
            "geometric/data.py",
        ],
        "world-evaluate": [
            "single_trajectory/wm_evaluation.py",
            "single_trajectory/readiness.py",
            "single_trajectory/model.py",
        ],
        "policy": [
            "single_trajectory/policy.py",
            "policies/network.py",
            "geometric/policies.py",
        ],
        "teacher": [
            "single_trajectory/teacher.py",
            "single_trajectory/teacher_audit.py",
            "geometric/banks.py",
            "geometric/solvers.py",
        ],
        "evaluate": ["single_trajectory/evaluation.py", "environments/pusht.py"],
    }
    names = ["single_trajectory/protocol.py", *paths[stage]]
    return {name: file_hash(REPO / "src/rechunk" / name) for name in names}


def immutable(path, payload):
    item = signed(payload)
    if path.exists():
        if checked(path)["checksum"] != item["checksum"]:
            raise ValueError(
                f"Different immutable inputs at {path}. Choose a new run directory."
            )
    else:
        write_json(path, item)
    return item


@contextmanager
def locked(directory):
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "run.lock").open("a") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"Another process is writing {directory}") from exc
        yield


def stream(*items):
    return int(digest(list(items))[:15], 16)


def direction(seed, n):
    rng = np.random.default_rng(seed)
    angle = rng.uniform(-np.pi, np.pi)
    # A smooth direction in physical action space, max norm per command = 1.
    bend = rng.uniform(-0.45, 0.45)
    a = angle + bend * np.linspace(-1, 1, n)
    return np.column_stack((np.cos(a), np.sin(a)))
