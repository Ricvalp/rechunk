"""Summarize the original, checksum-verified pendulum demonstrations in native units."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from rechunk.geometric.data import Data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("artifacts/geometric"))
    parser.add_argument("--out", type=Path, help="directory for the PNG and PDF")
    args = parser.parse_args()
    data = Data.open("pendulum_recovery", args.root)
    dest = args.out or args.root / "verification"
    dest.mkdir(parents=True, exist_ok=True)

    records = data.manifest["episodes"]
    episodes = [data.episode(r["episode_id"]) for r in records]
    theta = np.stack([e.obs[:, 0] for e in episodes])
    torque = np.stack([e.actions[:, 0] for e in episodes])
    dt = data.spec.dt
    omega0 = np.array([r["omega_initial"] for r in records])
    omega = np.column_stack((omega0, np.diff(theta, axis=1) / dt))
    time = np.arange(theta.shape[1]) * dt
    gains = [(r["kp"], r["kd"]) for r in records]
    styles = [("#146982", "-"), ("#ac4c19", "--")]

    fig, grid = plt.subplots(2, 2, figsize=(10, 6.7))
    fig.subplots_adjust(left=0.125, right=0.98, bottom=0.11, top=0.79, wspace=0.27, hspace=0.56)
    fig.text(0.1, 0.95, "Pendulum recovery demonstrations", fontsize=20, fontweight="bold")
    fig.text(
        0.1,
        0.91,
        "45 initial conditions × two feedback controllers   •   8 s at 10 Hz",
        fontsize=11,
    )
    marker_ax, angle_ax, speed_ax, torque_ax = grid.ravel()
    for level, split in zip((2, 1, 0), ("train", "validation", "test"), strict=True):
        ids = data.split[split]
        # Both controllers in a group start at precisely the same angle.
        angles = np.unique(theta[ids, 0])
        assert len(angles) == len(data.manifest["groups"][split]) == len(ids) // 2
        marker_ax.plot(angles, [level] * len(angles), "|", color="#31435a", markersize=11)
    marker_ax.set(
        title="Initial angle by split",
        xlabel="Angle from upright (rad)",
        yticks=(2, 1, 0),
        yticklabels=["Train (20)", "Validation (5)", "Test (20)"],
        xlim=(0.348, 0.452),
        ylim=(-0.5, 2.5),
    )
    handles = []
    for gain, (color, style) in zip(sorted(set(gains)), styles, strict=True):
        ids = [i for i, g in enumerate(gains) if g == gain]
        for ax, values in ((angle_ax, theta), (speed_ax, omega), (torque_ax, torque)):
            samples = values[ids]
            kws = {}
            if ax is torque_ax:
                # u[79] is held over [7.9, 8.0), so extend the plot by one endpoint.
                samples = np.column_stack((samples, samples[:, -1]))
                kws["step"] = "post"
            ax.fill_between(
                time,
                samples.min(axis=0),
                samples.max(axis=0),
                color=color,
                alpha=0.22,
                linewidth=0,
                **kws,
            )
            (line,) = ax.plot(
                time,
                np.median(samples, axis=0),
                color=color,
                linestyle=style,
                linewidth=1.8,
                drawstyle="steps-post" if kws else "default",
                label=rf"$k_p={gain[0]},\ k_d={gain[1]}$",
            )
            if ax is angle_ax:
                handles.append(line)
    for ax, title, quantity in (
        (angle_ax, "Angle", "Angle from upright (rad)"),
        (speed_ax, "Angular velocity", "Angular velocity (rad/s)"),
        (torque_ax, "Applied control", "Torque (native units)"),
    ):
        ax.set(title=title, xlabel="Elapsed time (s)", ylabel=quantity, xlim=(0, time[-1]))
    for ax in grid.ravel():
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="x" if ax is marker_ax else "y", alpha=0.2)
    fig.legend(
        handles=handles, loc="center left", bbox_to_anchor=(0.09, 0.858), ncol=2, frameon=False
    )
    fig.text(
        0.48, 0.852, "Lines show medians. Bands span all 45 starts per controller.", fontsize=9
    )
    for ext in ("png", "pdf"):
        path = dest / f"pendulum_demonstrations.{ext}"
        fig.savefig(
            path, dpi=160, metadata={"CreationDate": None, "ModDate": None} if ext == "pdf" else {}
        )
        print(path)
    plt.close(fig)


if __name__ == "__main__":
    main()
