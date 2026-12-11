"""Rebuild the diagnostic continuation figure from its saved solver nodes."""

from pathlib import Path

import matplotlib
import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

from rechunk.artifacts import read


def plot_trace(out):
    out = Path(out)
    run = read(out / "run.json")
    models = run["models"]
    if not models:
        raise ValueError("No model attempts saved in run.json")
    B = run["B"]
    expert = np.asarray(run["expert_continuation"][:B])
    n = len(models)
    fig = Figure(figsize=(12, 1.8 + 3.2 * n))
    axes = fig.subplots(n, 3, squeeze=False)
    fig.subplots_adjust(
        left=0.085,
        right=0.985,
        bottom=0.165 if n == 1 else 0.13,
        top=1 - 1.42 / (1.8 + 3.2 * n),
        wspace=0.34,
        hspace=0.65,
    )
    labels = {"local": "Kinematic", "dino": "DINO-WM"}
    cmap = matplotlib.colormaps["viridis"]
    colors = cmap(np.linspace(0.05, 0.9, B))
    fig.suptitle(
        "How the corrective commands change along the continuation",
        x=0.085,
        y=0.985,
        ha="left",
        weight="bold",
        fontsize=18,
    )
    fig.text(
        0.085,
        1 - 0.64 / (1.8 + 3.2 * n),
        f"Push-T episode {run['episode']:03}    ·    K = {run['K']}    ·    B = {B}    ·    {run['endpoint_kind']} endpoint",
        fontsize=11,
        color="#344b5a",
    )
    fig.text(
        0.085,
        1 - 1.02 / (1.8 + 3.2 * n),
        "Command in the corrective chunk",
        fontsize=10,
        color="#455864",
    )
    bar = fig.add_axes(
        [0.298, 1 - 1.03 / (1.8 + 3.2 * n), 0.17, 0.085 / (1.8 + 3.2 * n)]
    )
    bar.imshow(
        colors[None, :, :],
        aspect="auto",
        interpolation="nearest",
        extent=[0.5, B + 0.5, -0.5, 0.5],
    )
    bar.set_xticks(np.unique([1, (B + 1) // 2, B]))
    bar.set_yticks([])
    bar.tick_params(labelsize=8, length=2, pad=2)
    bar.spines[:].set_visible(False)
    for i, (name, result) in enumerate(models.items()):
        solver = result["solver"]
        trace = solver["trace"]
        nodes = [r for r in trace if r["accepted"] and "U" in r]
        levels = [r["s"] for r in nodes]
        for j, label in enumerate(
            ["X target edit (px)", "Y target edit (px)", "Endpoint error / tolerance"]
        ):
            ax = axes[i, j]
            ax.set_title(label, fontsize=11, loc="left")
            ax.set(xlim=(0, 1), xticks=[0, 0.25, 0.5, 0.75, 1])
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(axis="y", alpha=0.2)
            ax.tick_params(labelsize=9)
            if i == n - 1:
                ax.set_xlabel("Prefix interpolation  s")
        axes[i, 0].set_ylabel(labels.get(name, name), weight="bold")
        if nodes:
            edits = np.array([r["U"] for r in nodes]) - expert
            for j in (0, 1):
                for k in range(B):
                    axes[i, j].plot(
                        levels,
                        edits[:, k, j],
                        color=colors[k],
                        lw=1.6,
                        marker=".",
                        ms=4,
                    )
                axes[i, j].yaxis.set_major_locator(MaxNLocator(5))
            residual = (
                np.array([r["residual_inf"] for r in nodes])
                / solver["endpoint_tolerance"]
            )
            axes[i, 2].plot(levels, residual, color="#2b658c", lw=1.8, marker="o", ms=3)
        ax = axes[i, 2]
        ax.axhline(1.0, ls="--", lw=1.4, color="#a75532")
        ax.set_yscale("symlog", linthresh=0.001)
        ax.set_ylim(-0.0001, 2.0)
        ax.set_yticks([0, 0.001, 0.01, 0.1, 1], ["0", "0.001", "0.01", "0.1", "1"])
        rej = sum(not r["accepted"] for r in trace)
        ax.set_title(
            f"Error / tolerance   ·   {rej} rejected trials", fontsize=11, loc="left"
        )
        if not solver["success"]:
            ax.text(
                0.03,
                0.07,
                solver["status"].replace("_", " "),
                transform=ax.transAxes,
                color="#9b4324",
                fontsize=9,
                bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.9},
            )
    fig.text(
        0.085,
        0.028,
        "At s = 0 the prefix and corrective commands are expert actions. At s = 1 the full prefix edit has been applied. Dots show accepted solver nodes.",
        fontsize=9.5,
        color="#455864",
    )
    fig.savefig(out / "continuation.png", dpi=145)
    return out / "continuation.png"


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    print(plot_trace(parser.parse_args().run_dir))
