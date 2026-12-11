"""Plot a saved pendulum homotopy in phase space and native torque coordinates."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from rechunk.artifacts import read, write_json
from pendulum_continuation_data import build_case


EXPERT = "#314256"
CORRECTED = "#00796E"
UNCHANGED = "#AD521C"
INTERMEDIATE = "#84C2B9"


def phase_line(ax, points, **style):
    points = np.asarray(points)
    return ax.plot(points[:, 0], points[:, 1], **style)[0]


def draw_figure(case):
    knots, k, b = case["knots"], case["K"], case["B"]
    fig, grid = plt.subplots(2, 2, figsize=(12.1, 8.6))
    fig.subplots_adjust(left=0.081, right=0.979, top=0.81, bottom=0.105, wspace=0.25, hspace=0.67)
    model_ax, native_ax, torque_ax, edit_ax = grid.ravel()
    fig.text(
        0.081,
        0.955,
        "Four corrective torques for the pendulum"
        if b == 4
        else f"{b} corrective torques for the pendulum",
        size=22,
        weight="bold",
        color=EXPERT,
    )
    family = {"fm": "flow matching", "dp": "diffusion"}[case["family"]]
    split_label = "Training" if case["split"] == "train" else "Validation"
    fig.text(
        0.081,
        0.912,
        f"Endpoint-preserving continuation   ·   {case['model_kind'].capitalize()} dynamics   ·   "
        f"{family.capitalize()} policy   ·   {split_label} episode {case['episode_id']}",
        size=11,
        color=EXPERT,
    )
    fig.text(
        0.081,
        0.875,
        f"Steps 0–{k} execute the policy prefix. The correction starts at step {k} "
        f"and targets the expert at step {k + b}. One step = {case['dt']:g} s.",
        size=10,
        color=EXPERT,
    )

    # In aligned error coordinates the model's expert replay is the origin at every clock.
    reference = np.asarray(knots[0]["phase"])
    # Thin the visual fan uniformly in s. The torque panel retains every solver knot.
    ss = np.asarray([node["s"] for node in knots])
    show = {int(np.argmin(np.abs(ss - target))) for target in np.linspace(0, 1, 13)[1:-1]}
    for i in sorted(show - {0, len(knots) - 1}):
        node = knots[i]
        phase_line(
            model_ax,
            1_000 * (np.asarray(node["phase"]) - reference),
            color=INTERMEDIATE,
            lw=0.9,
            alpha=0.77,
        )
    final_error = 1_000 * (np.asarray(knots[-1]["phase"]) - reference)
    phase_line(model_ax, final_error, color=CORRECTED, marker="o", ms=3.5, lw=2.1, zorder=3)
    model_ax.scatter(
        *final_error[0],
        marker="s",
        facecolor="white",
        edgecolor=CORRECTED,
        linewidth=1.6,
        s=48,
        zorder=4,
    )
    model_ax.scatter(0, 0, marker="*", color=EXPERT, s=107, zorder=5)
    # Mark the relative command clock on the final path to show its direction.
    for j in (0, b):
        xy = final_error[j] if j == 0 else (0, 0)
        model_ax.annotate(
            str(k + j),
            xy,
            xytext=(5, -12) if j == 0 else (6, 3),
            textcoords="offset points",
            color=EXPERT,
            fontsize=8,
        )
    model_ax.set(
        xlabel="Angle error from model expert replay (mrad)", ylabel="Velocity error (mrad/s)"
    )
    model_ax.set_title("Model phase paths to a common endpoint", loc="left")
    model_ax.legend(
        handles=[
            Line2D([], [], lw=1.6, color=INTERMEDIATE, label="Intermediate corrections"),
            Line2D([], [], lw=2.1, color=CORRECTED, label="Correction after policy prefix"),
            Line2D([], [], ls="none", marker="*", color=EXPERT, ms=9, label="Expert endpoint"),
        ],
        loc="best",
    )
    model_ax.margins(0.12)

    for name, label, color, ls in [
        ("expert", "Recorded expert", EXPERT, "-"),
        ("unchanged", "Expert torques from policy state", UNCHANGED, "--"),
        ("corrected", "Corrected torques from policy state", CORRECTED, "-"),
    ]:
        path = np.asarray(case["native"][name])
        phase_line(
            native_ax, path, color=color, linestyle=ls, marker=".", ms=5, lw=1.8, label=label
        )
        native_ax.scatter(
            *path[0], facecolor="white", edgecolor=color, marker="s", linewidth=1.4, s=42, zorder=4
        )
        native_ax.scatter(*path[-1], color=color, s=38, zorder=4)
    native_ax.set_title("Physical replay in the pendulum simulator", loc="left")
    native_ax.set(xlabel="Angle from upright (rad)", ylabel="Angular velocity (rad/s)")
    native_ax.legend(loc="best")
    native_ax.margins(0.12)

    clock = k + np.arange(b + 1)
    original = np.asarray(case["torque"]["expert"])
    corrected = np.asarray(case["torque"]["corrected"])
    for arr, label, color, ls in [
        (original, "Recorded expert torque", EXPERT, "--"),
        (corrected, "Corrective torque", CORRECTED, "-"),
    ]:
        torque_ax.stairs(arr, clock, baseline=None, lw=2, color=color, linestyle=ls, label=label)
        torque_ax.plot(
            clock[:-1] + 0.5,
            arr,
            ls="none",
            marker="o",
            mfc="white" if ls == "--" else color,
            mec=color,
            ms=4,
        )
    torque_ax.set(
        xticks=clock,
        xlabel="Step from the start of the policy prefix",
        ylabel="Torque (simulator units)",
    )
    torque_ax.set_title("Commands applied over each step", loc="left")
    torque_ax.legend(loc="best")
    torque_ax.margins(0.05, 0.19)

    edits = np.asarray([node["torque"] for node in knots]) - original
    colors = ["#005B8E", "#A4426D", "#B66520", "#53586B"]
    for i in range(b):
        edit_ax.plot(
            ss,
            edits[:, i],
            color=colors[i % len(colors)],
            linestyle=["-", "--", "-.", ":"][i % 4],
            marker=["o", "s", "^", "D"][i % 4],
            ms=2.7,
            lw=1.6,
            label=f"Step {k + i}",
        )
    edit_ax.set(
        xlabel="Homotopy parameter s  (0 = expert prefix, 1 = policy prefix)",
        ylabel="Torque change from expert",
        xticks=np.linspace(0, 1, 5),
    )
    edit_ax.set_title("How continuation edits each command", loc="left")
    edit_ax.legend(loc="best", ncol=2)
    edit_ax.margins(0.025, 0.12)
    for ax in grid.ravel():
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["bottom", "left"]].set_color("#A5B0B5")
        ax.tick_params(color="#A5B0B5", labelsize=9)
        ax.set_axisbelow(True)
        ax.grid(axis="both", linewidth=0.55, alpha=0.28)
    fig.text(
        0.081,
        0.032,
        f"Squares mark step {k}. Filled endpoints mark step {k + b}. "
        "The model panel shows selected intermediate paths. The torque-edit panel shows every accepted solver knot.",
        fontsize=9,
        color=EXPERT,
    )
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "--run-dir", type=Path, help="Defaults to the seed-17 pendulum pilot directory"
    )
    source.add_argument("--from-json", type=Path, help="Redraw directly from exported numbers")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--stage", choices=("screen", "labels"), default="screen")
    parser.add_argument("--family", choices=("fm", "dp"), default="fm")
    parser.add_argument("--model", choices=("neural", "structured", "oracle"), default="neural")
    parser.add_argument(
        "--case-id", help="Accepted continuation proposal ID (default: median early edit)"
    )
    parser.add_argument("--out", type=Path, help="Output directory")
    args = parser.parse_args()
    if args.from_json:
        case = read(args.from_json)
        out = args.out or args.from_json.parent
    else:
        run = (args.run_dir or Path("artifacts/geometric/runs/pendulum_pilot")).resolve()
        case = build_case(run, args.seed, args.family, args.model, args.case_id, stage=args.stage)
        out = args.out or run / "visualizations" / "continuation"
    out.mkdir(parents=True, exist_ok=True)
    name = f"pendulum-{case['split']}-{case['family']}-{case['model_kind']}-{case['case_id']}"
    if not args.from_json:
        write_json(out / f"{name}.json", case)
    with plt.rc_context(
        {
            "font.family": "DejaVu Sans",
            "axes.titlesize": 13,
            "axes.titleweight": "bold",
            "axes.titlepad": 9,
            "legend.frameon": True,
            "legend.edgecolor": "none",
            "legend.framealpha": 0.91,
            "legend.fontsize": 8,
            "pdf.fonttype": 42,
            "text.color": EXPERT,
            "axes.labelcolor": EXPERT,
        }
    ):
        fig = draw_figure(case)
        for ext in ("png", "pdf"):
            dest = out / f"{name}.{ext}"
            fig.savefig(
                dest, dpi=185, facecolor="white", metadata={"Title": "Pendulum corrective torques"}
            )
            print(dest)
        plt.close(fig)


if __name__ == "__main__":
    main()
