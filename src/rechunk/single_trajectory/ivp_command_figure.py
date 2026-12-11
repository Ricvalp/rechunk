"""Show the accepted U(s) command arrays themselves in absolute and relative arena coordinates."""

from math import ceil
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator

from rechunk.artifacts import read

STYLE = {
    "local": ("Kinematic WM", "#147d73", "^"),
    "dino": ("DINO-WM", "#994019", "s"),
}
EXPERT = "#4c5860"


def _nodes(row, initial):
    nodes = [r for r in row["solver"]["trace"] if r["accepted"] and "U" in r]
    if not nodes:
        if row["solver"]["success"]:
            raise ValueError("Successful solve is missing its accepted path")
        return None
    s = np.array([r["s"] for r in nodes], dtype=float)
    u = np.array([r["U"] for r in nodes], dtype=float)
    if (
        u.shape != (len(nodes), *initial.shape)
        or not np.isfinite(u).all()
        or not np.isfinite(s).all()
        or s[0] != 0.0
        or s[-1] > 1.0
        or np.any(np.diff(s) <= 0.0)
        or not np.array_equal(u[0], initial)
    ):
        raise ValueError("Inconsistent sequence of accepted IVP commands")
    if row["solver"]["success"] and (
        s[-1] != 1.0 or not np.array_equal(u[-1], row["corrective_actions"])
    ):
        raise ValueError("Final accepted commands disagree with the corrective chunk")
    return s, u


def _square_bounds(points):
    pair = points.reshape(-1, 2)
    lo, hi = pair.min(axis=0), pair.max(axis=0)
    width = max((hi - lo).max(), 1.0e-6)
    if not np.any(hi - lo):
        width = 1.0
    center = (hi + lo) / 2.0
    return np.stack((center - 0.60 * width, center + 0.60 * width))


def render_command_figure(run_dir, out_dir):
    """Return the figure path, or None when no solve produced an accepted node."""
    run_dir, out_dir = Path(run_dir), Path(out_dir)
    run = read(run_dir / "run.json")
    b = run["B"]
    initial = np.asarray(run["expert_continuation"][:b], dtype=float)
    if initial.shape != (b, 2) or b < 1:
        raise ValueError("Invalid initial corrective block")
    paths = {}
    handles = [
        Line2D(
            [],
            [],
            color=EXPERT,
            linestyle="--",
            marker="o",
            mfc="white",
            label="Expert chunk at s = 0",
        )
    ]
    for model, row in run["models"].items():
        name, color, marker = STYLE[model]
        data = _nodes(row, initial)
        if data is None:
            handles.append(
                Line2D(
                    [],
                    [],
                    linestyle="none",
                    marker="x",
                    color="#848e95",
                    label=f"{name} · no accepted node",
                )
            )
            continue
        s, u = data
        paths[model] = u
        label = (
            f"{name} · s = 1"
            if row["solver"]["success"]
            else f"{name} · last s = {s[-1]:.5g} (incomplete)"
        )
        handles.append(Line2D([], [], color=color, marker=marker, lw=2, label=label))
    if not paths:
        return None

    cols = min(5, b)
    rows = ceil(b / cols)
    width = max(11.9, 3.95 + 2.25 * cols)
    body = max(5.35, 2.64 * rows)
    height = 2.64 + body
    fig = Figure(figsize=(width, height), facecolor="white")

    def figtext(x, y, *args, **kwargs):
        return fig.text(x / width, 1 - y / height, *args, va="top", **kwargs)

    figtext(
        0.49,
        0.26,
        "How the corrective commands move during integration",
        fontsize=21,
        weight="bold",
        color="#20363d",
    )
    ox, oy = run["offset_xy"]
    figtext(
        0.50,
        0.73,
        f"Push-T episode {run['episode']:03d}    ·    Prefix length K = {run['K']}    ·    Correction length B = {b}    ·    Edit per prefix command ({ox:+g}, {oy:+g}) px at s = 1",
        fontsize=11.4,
        color="#4d6168",
    )
    fig.legend(
        handles=handles,
        ncol=len(handles),
        frameon=False,
        loc="upper left",
        bbox_to_anchor=(0.50 / width, 1 - 1.11 / height),
        borderaxespad=0,
        handlelength=2.2,
        handletextpad=0.7,
        columnspacing=2,
        fontsize=10.4,
    )

    head = 1.67
    figtext(
        0.50,
        head,
        "Target locations on the board",
        fontsize=14.2,
        weight="bold",
        color="#20363d",
    )
    figtext(
        4.14,
        head,
        "Displacement of each command from its expert target",
        fontsize=14.2,
        weight="bold",
        color="#20363d",
    )
    figtext(
        0.50,
        head + 0.32,
        "Each map connects targets in command order.",
        fontsize=9.9,
        color="#4d6168",
    )
    figtext(
        4.14,
        head + 0.32,
        "From the open circle, follow the accepted steps to the colored endpoint. Both axes use arena pixels.",
        fontsize=9.8,
        color="#4d6168",
        wrap=True,
    )
    top = 1 - 2.53 / height
    bottom = 0.50 / height
    grid = fig.add_gridspec(
        rows,
        cols,
        left=4.23 / width,
        right=1 - 0.31 / width,
        top=top,
        bottom=bottom,
        wspace=0.31,
        hspace=0.38,
    )
    final = np.concatenate([initial, *(u[-1] for u in paths.values())])
    zoom = _square_bounds(final)
    edits = {model: u - initial for model, u in paths.items()}
    box = _square_bounds(np.concatenate(list(edits.values())))
    # The absolute maps retain their own arena-pixel axes. The command panels all use one shared extent.
    maps = fig.add_gridspec(
        2, 1, left=0.47 / width, right=3.63 / width, top=top, bottom=bottom, hspace=0.43
    )
    for index, region in enumerate([np.array([[0, 0], [512, 512]]), zoom]):
        ax = fig.add_subplot(maps[index])
        ax.set_aspect("equal", adjustable="box")
        ax.plot(
            *initial.T,
            color=EXPERT,
            ls="--",
            marker="o",
            ms=3,
            mfc="white",
            lw=1.35,
            zorder=4,
        )
        for model, u in paths.items():
            _, color, marker = STYLE[model]
            ax.plot(
                *u[-1].T, ls="-", color=color, lw=1.6, marker=marker, ms=3.8, alpha=0.86
            )
        ax.set_xlim(region[:, 0])
        ax.set_ylim(region[1, 1], region[0, 1])
        ax.tick_params(labelsize=8, length=3)
        ax.set_xlabel("x (arena px)", size=9, labelpad=1)
        ax.set_ylabel("y (arena px)", size=9, labelpad=1)
        if index == 0:
            ax.set_title("Full arena", loc="left", fontsize=10.5, weight="bold")
            ax.set_xticks([0, 256, 512])
            ax.set_yticks([0, 256, 512])
            ax.add_patch(
                Rectangle(
                    zoom[0],
                    *(zoom[1] - zoom[0]),
                    edgecolor="#84929a",
                    fill=False,
                    lw=1.1,
                )
            )
        else:
            ax.set_title("Command region", loc="left", fontsize=10.5, weight="bold")
            ax.xaxis.set_major_locator(MaxNLocator(4))
            ax.yaxis.set_major_locator(MaxNLocator(4))
            for j in sorted({0, b - 1}):
                # Place labels toward the viewport interior, regardless of command orientation.
                leftward = initial[j, 0] > region[:, 0].mean()
                ax.annotate(
                    f"#{j + 1}",
                    initial[j],
                    xytext=(-5 if leftward else 5, -10 if j == b - 1 else 4),
                    textcoords="offset points",
                    ha="right" if leftward else "left",
                    fontsize=8,
                    color=EXPERT,
                )
        ax.grid(alpha=0.14)

    for j in range(b):
        row, col = divmod(j, cols)
        ax = fig.add_subplot(grid[row, col])
        ax.set_aspect("equal", adjustable="box")
        ax.set_title(
            f"Command {j + 1}",
            loc="left",
            fontsize=10.7,
            weight="bold",
            color="#20363d",
        )
        ax.axhline(0, color="#b6c4c6", lw=0.8)
        ax.axvline(0, color="#b6c4c6", lw=0.8)
        for model, delta in edits.items():
            _, color, marker = STYLE[model]
            dx, dy = delta[:, j].T
            ax.plot(dx, dy, color=color, lw=1.6, marker="o", ms=2.8)
            ax.plot(dx[-1], dy[-1], marker=marker, color=color, ms=5.5)
        ax.plot(0, 0, "o", mfc="white", mec=EXPERT, ms=4.4, zorder=5)
        ax.set_xlim(box[:, 0])
        ax.set_ylim(box[1, 1], box[0, 1])
        ax.spines[["top", "right"]].set_visible(False)
        ax.xaxis.set_major_locator(MaxNLocator(3))
        ax.yaxis.set_major_locator(MaxNLocator(3))
        ax.tick_params(labelsize=8, length=3)
        if col == 0:
            ax.set_ylabel("Δy (px)", size=9, labelpad=1)
        if j + cols >= b:
            ax.set_xlabel("Δx (px)", size=9, labelpad=2)
        ax.grid(alpha=0.13)
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / "command_paths.png"
    fig.savefig(out, dpi=160)
    return out
