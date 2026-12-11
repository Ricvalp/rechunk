"""Nested origin-family data scaling at a fixed optimization and validation protocol."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from rechunk.artifacts import digest, file_hash
from rechunk.geometric.protocol import checked

from .protocol import immutable


def render_scaling(runs, out):
    if len(runs) < 2:
        raise ValueError(
            "Provide at least two fitted runs with distinct training-group fractions"
        )
    out = Path(out)
    points = []
    protocols = set()
    for run in map(Path, runs):
        plan = checked(run / "plan.json")
        for model in plan["config"]["wm"]["widths"]:
            fit = checked(run / "world" / model / "fit.json")
            if (
                fit["selected_sha256"]
                != file_hash(run / "world" / model / "selected.pt")
                or fit["data_ids"] != plan["data_ids"]
            ):
                raise ValueError("Scaling checkpoint or data identity changed")
            cfg = dict(plan["config"]["wm"])
            fraction = cfg.pop("group_fraction")
            cfg.pop("wall_seconds_per_invocation", None)
            protocols.add(
                digest(
                    [
                        plan["data_ids"],
                        cfg,
                        plan["device"],
                        checked(run / "implementation/world-fit.json")["files"],
                    ]
                )
            )
            points.append(
                {
                    "model": model,
                    "fraction": fraction,
                    "groups": fit["training_groups"],
                    "episodes": fit["training_episodes"],
                    "windows_one_step": fit["training_windows"]["1"],
                    "best_validation": fit["best_validation_loss"],
                    "updates": fit["updates"],
                    "selected_update": fit["selected_update"],
                    "parent": fit["checksum"],
                }
            )
    if len(protocols) != 1 or len({(p["model"], p["fraction"]) for p in points}) != len(
        points
    ):
        raise ValueError(
            "Data scaling requires a shared pool, seed, architecture and optimizer recipe and distinct fractions"
        )
    out.mkdir(parents=True, exist_ok=True)
    immutable(
        out / "scaling.json",
        {
            "protocol": next(iter(protocols)),
            "points": points,
            "sampling": "nested hash-ordered training families, identical full-pool training normalizer and validation windows",
        },
    )
    with (out / "scaling.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=points[0])
        writer.writeheader()
        writer.writerows(points)
    fig, ax = plt.subplots(layout="constrained")
    for model in sorted({p["model"] for p in points}):
        rows = sorted(
            (p for p in points if p["model"] == model), key=lambda p: p["groups"]
        )
        ax.plot(
            [p["groups"] for p in rows],
            [p["best_validation"] for p in rows],
            ".-",
            label=model,
        )
    ax.set(
        xlabel="Dynamics-training origin families",
        ylabel="Selected validation rollout loss",
        yscale="log",
    )
    ax.legend()
    fig.savefig(out / "scaling.png", dpi=150)
    plt.close(fig)
    return out / "scaling.png"
