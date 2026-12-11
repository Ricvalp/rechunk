"""Generate and inspect corrective targets for an edited Push-T demonstration."""

import argparse
import math
import os
from pathlib import Path

import torch

from rechunk.artifacts import read

from .ivp_explore import BASE, eligible_recordings, prefix_start_range, run

# This direction and archive window reproduce the visible example in episode 006.
REFERENCE_OFFSET = (25.0, 10.0)


def add_window_arguments(parser):
    parser.add_argument(
        "--model",
        choices=("local", "dino", "both"),
        default="local",
        help="Kinematic checkpoint, frozen DINO-WM, or both",
    )
    parser.add_argument(
        "--k", type=int, default=5, help="Number of edited prefix commands"
    )
    parser.add_argument(
        "--b",
        type=int,
        default=10,
        help="Number of adjustable commands after the prefix",
    )
    parser.add_argument(
        "--h",
        type=int,
        help="Commands after the prefix, including B (playground default B + 10)",
    )
    parser.add_argument(
        "--base",
        type=Path,
        default=BASE,
        help="Prepared single-trajectory artifact root",
    )


def add_solve_arguments(parser):
    add_window_arguments(parser)
    parser.add_argument(
        "--episode",
        type=int,
        default=6,
        help="Publisher recording ID from list-episodes",
    )
    parser.add_argument(
        "--step",
        "--t",
        dest="t",
        type=int,
        default=25,
        help="Archive tick where the prefix begins (step 0 in the figures)",
    )
    parser.add_argument(
        "--dx",
        type=float,
        help="Horizontal shift per prefix command (px, right positive)",
    )
    parser.add_argument(
        "--dy", type=float, help="Vertical shift per prefix command (px, down positive)"
    )
    parser.add_argument(
        "--max-edit",
        type=float,
        default=25,
        help="Maximum Euclidean edit to each of the B corrective commands, in px",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=128,
        help="Maximum accepted integration advances for each model",
    )
    parser.add_argument(
        "--integration-atol",
        type=float,
        help="Absolute tolerance (default 0.02 px) on the RMS Euler–Heun difference across all corrective command coordinates",
    )
    parser.add_argument(
        "--endpoint-atol",
        type=float,
        help="Maximum absolute model endpoint error per coordinate (default 0.02 for projected, 1e-8 for full-history)",
    )
    parser.add_argument(
        "--max-rejected",
        type=int,
        help="Maximum rejected trials per solve (default 64)",
    )
    parser.add_argument(
        "--max-seconds",
        type=float,
        help="Optional wall-time budget per solve, checked between solver calls; loading, probes and rendering take additional time",
    )
    parser.add_argument(
        "--endpoint",
        choices=("projected", "full-history"),
        default="projected",
        help="Use the five-coordinate observable, or local-model full history",
    )
    parser.add_argument(
        "--r-x",
        type=float,
        default=1.0,
        help="Positive action metric weight on x edits",
    )
    parser.add_argument(
        "--r-y",
        type=float,
        default=1.0,
        help="Positive action metric weight on y edits",
    )
    parser.add_argument(
        "--device",
        choices=("cpu", "cuda"),
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="DINO-WM forecast device",
    )
    parser.add_argument(
        "--out",
        type=Path,
        help="New run directory (default: timestamped inside ivp_diagnostics)",
    )


def prefix_offset(dx, dy, magnitude, direction):
    if dx is not None or dy is not None:
        if magnitude is not None or direction is not None:
            raise ValueError(
                "Choose either --dx/--dy or --magnitude with optional --direction"
            )
        return (0.0 if dx is None else dx, 0.0 if dy is None else dy)
    if magnitude is None:
        if direction is not None:
            raise ValueError("Supply --magnitude in pixels when using --direction")
        return REFERENCE_OFFSET
    if not math.isfinite(magnitude) or magnitude < 0:
        raise ValueError(
            "--magnitude must be a nonnegative finite distance in arena pixels"
        )
    x, y = REFERENCE_OFFSET if direction is None else direction
    if not (math.isfinite(x) and math.isfinite(y)) or (x == y == 0):
        raise ValueError("--direction needs a finite, nonzero vector")
    scale = max(abs(x), abs(y))
    x, y = x / scale, y / scale
    length = math.hypot(x, y)
    return x / length * magnitude, y / length * magnitude


def render(run_dir):
    from .ivp_command_figure import render_command_figure
    from .ivp_playground_report import write_report
    from .ivp_visible_integration import render_visible_integration
    from .ivp_visible_replay import render_visible_replay

    run_dir = run_dir.resolve()
    saved = read(run_dir / "run.json")
    if (
        set(saved["model_names"]) != set(saved["models"])
        or not (run_dir / "physical_audit.json").is_file()
    ):
        raise ValueError(
            f"{run_dir} needs a completed solver attempt and physical audit for all requested models"
        )
    media_dir = run_dir / "visible_replay"
    print(f"Drawing the saved command paths in {media_dir}", flush=True)
    render_command_figure(run_dir, media_dir)
    for model in saved["model_names"]:
        print(
            f"{model}: rendering the physical replay and the accepted integration nodes",
            flush=True,
        )
        render_visible_replay(run_dir, media_dir, model)
        render_visible_integration(run_dir, media_dir, model)
    return write_report(run_dir, media_dir)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    solve = commands.add_parser(
        "run", help="Solve, replay in the simulator, and render the result"
    )
    add_solve_arguments(solve)
    solve.add_argument(
        "--magnitude",
        type=float,
        help="Euclidean length of the shift applied to EACH of the K prefix commands, in arena pixels",
    )
    solve.add_argument(
        "--direction",
        nargs=2,
        type=float,
        metavar=("X", "Y"),
        help="Direction for --magnitude; normalized internally (default direction 5 2). Without perturbation flags the offset is (+25,+10) px.",
    )
    episodes = commands.add_parser(
        "list-episodes",
        help="List publisher IDs, local model splits, and inclusive start-step ranges",
    )
    add_window_arguments(episodes)
    redraw = commands.add_parser(
        "render", help="Recreate the figures, videos and report from a saved solve"
    )
    redraw.add_argument("run_dir", type=Path)
    args = parser.parse_args(argv)
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    os.environ.setdefault("MPLBACKEND", "Agg")
    try:
        if args.command == "render":
            index = render(args.run_dir)
        else:
            args.h = args.b + 10 if args.h is None else args.h
            if args.command == "list-episodes":
                print(f"K={args.k}  B={args.b}  H={args.h}  model={args.model}")
                print(
                    "episode  local model split  recorded states  allowed start steps (inclusive)"
                )
                for episode, (family, _) in sorted(
                    eligible_recordings(args.base).items()
                ):
                    first, last = prefix_start_range(
                        args.model, args.k, args.b, args.h, family["n"]
                    )
                    window = (
                        f"{first}–{last}"
                        if first <= last
                        else "too short for this window"
                    )
                    print(
                        f"{episode:>7}  {family['repo_dynamics_split']:<17}  {family['n']:>15}  {window}"
                    )
                return
            args.dx, args.dy = prefix_offset(
                args.dx, args.dy, args.magnitude, args.direction
            )
            print(
                f"Episode {args.episode}, archive step {args.t}: shift each of {args.k} commands "
                f"by ({args.dx:+g}, {args.dy:+g}) px. Solve B={args.b}, H={args.h} "
                f"with a {args.max_edit:g} px corrective edit cap and {args.max_steps} accepted advances per model.",
                flush=True,
            )
            index = render(run(args))
    except (ValueError, FileNotFoundError, FileExistsError) as error:
        parser.exit(2, f"{parser.prog}: {error}\n")
    print(
        f"Results: {index}\nCommand coordinates: {index.parent.parent / 'targets.csv'}",
        flush=True,
    )


if __name__ == "__main__":
    main()
