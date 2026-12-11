"""Show native rejoin poses at a fixed physical step as the IVP advances."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from rechunk.artifacts import file_hash, read, write_json
from rechunk.visualization.media import movie

from .ivp_integration_media import _node_replays
from .ivp_rollout_media import _check_archive
from .ivp_visible_replay import (
    CORRECTED,
    EDGE,
    EDITED,
    MODEL_LABEL,
    MUTED,
    PAPER,
    _distance,
    _legend,
    _overlay,
    _text,
    _viewport,
)
from .wm_evaluation import COMPONENTS, native_errors


def _frame(run, model, solver, viewport, paths, node):
    k, step = run["K"], run["K"] + run["B"]
    s = node["s"]
    image = Image.new("RGB", (1024, 688), PAPER)
    draw = ImageDraw.Draw(image)
    _text(
        draw,
        (26, 19),
        f"The rejoin stays frozen at physical step {step}",
        33,
        bold=True,
    )
    _text(
        draw,
        (27, 68),
        f"As the prefix edit grows, the solver changes the correction.   ·   Episode {run['episode']:03d}   ·   {MODEL_LABEL[model]}",
        19,
        MUTED,
    )
    _legend(draw, (27, 105), True)
    if paths:
        image.paste(_overlay(paths, viewport, step, k, 512, trails=False), (26, 148))
    else:
        draw.rectangle((26, 148, 538, 660), fill="white", outline=EDGE)
        _text(draw, (282, 403), "A branch ended before rejoin.", 21, MUTED, anchor="mm")
    state = (
        "Expert prefix"
        if s == 0
        else "Fully edited prefix"
        if s == 1
        else "Intermediate prefix"
    )
    _text(draw, (577, 159), f"s = {s:.3f}   ·   {state}", 23, bold=True)
    draw.line((578, 213, 965, 213), fill=EDGE, width=5)
    x = 578 + 387 * s
    draw.line((578, 213, x, 213), fill=CORRECTED, width=5)
    draw.ellipse((x - 6, 207, x + 6, 219), fill=CORRECTED)
    _text(draw, (576, 232), "0", 15, MUTED)
    _text(draw, (965, 232), "1", 15, MUTED, anchor="rt")
    dx, dy = s * np.array(run["offset_xy"])
    _text(draw, (577, 288), f"Edit on each of the {k} prefix commands", 18, MUTED)
    _text(draw, (577, 317), f"x {dx:+.1f} px     y {dy:+.1f} px", 24, bold=True)
    _text(draw, (577, 399), "T position error at rejoin", 23, bold=True)
    for j, (key, label, color) in enumerate(
        (
            ("unchanged", "Original commands", EDITED),
            ("corrected", "IVP correction", CORRECTED),
        )
    ):
        value = node["rejoin_errors"].get(key)
        yy = 453 + 56 * j
        _text(draw, (577, yy), label, 19, color)
        _text(
            draw,
            (964, yy - 3),
            f"{_distance(value['block_px'])} px" if value else "Unavailable",
            24,
            color,
            True,
            anchor="rt",
        )
    if not solver["success"] and node["last_accepted"]:
        note = f"Incomplete solve · last accepted s = {s:.5g}"
    else:
        note = "Gray shading marks the expert T."
    _text(draw, (577, 603), note, 17, MUTED)
    _text(draw, (577, 633), "Circles show the pusher at rejoin.", 17, MUTED)
    return image


def render_visible_integration(run_dir, out_dir, model="local"):
    """Keep the physical clock fixed at t+K+B and show every accepted solver node."""
    run_dir, out_dir = Path(run_dir), Path(out_dir)
    run = read(run_dir / "run.json")
    audit = read(run_dir / "physical_audit.json")
    _check_archive(run, audit)
    solver = run["models"][model]["solver"]
    ref = audit["branches"]["expert"]
    nodes = _node_replays(run, audit, model, ref, {})
    t, rejoin = run["t"], run["t"] + run["K"] + run["B"]
    report = {
        "model": model,
        "solver_status": solver["status"],
        "source_sha256": {
            f: file_hash(run_dir / f) for f in ("run.json", "physical_audit.json")
        },
        "relative_physical_step": rejoin - t,
        "absolute_native_tick": rejoin,
        "reset_seed": audit["reset_seed"],
        "accepted_nodes": len(nodes),
        "rejected_trials": sum(not n["accepted"] for n in solver["trace"]),
        "full_prefix_offset_xy_px": run["offset_xy"],
        "nodes": [],
        "fps": 10,
        "frames": 0,
        "video": None,
    }
    out_dir.mkdir(exist_ok=True, parents=True)
    name = f"rejoin_over_s_{model}"
    views = []
    end_poses = []
    for i, node in enumerate(nodes):
        arms = {
            "expert": ref,
            "unchanged": node["unchanged"],
            "corrected": node["corrected"],
        }
        paths = {
            k: np.asarray(a["obs"])[t : rejoin + 1]
            for k, a in arms.items()
            if a["last_tick"] >= rejoin
        }
        if paths:
            end_poses.extend(p[-1] for p in paths.values())
        errors = {
            key: dict(
                zip(COMPONENTS, native_errors(p[-1], paths["expert"][-1]), strict=True)
            )
            for key, p in paths.items()
            if key != "expert" and "expert" in paths
        }
        views.append(paths if len(paths) == len(arms) else {})
        row = {
            "s": node["s"],
            "last_accepted": i == len(nodes) - 1,
            "prefix_offset_xy_px": node["s"] * np.array(run["offset_xy"]),
            "rejoin_errors": errors,
            "terminated_before_rejoin": [k for k in arms if k not in paths],
            "display_frames": max(1, 60 // len(nodes))
            + (16 if i == 0 else 0)
            + (22 if i == len(nodes) - 1 else 0),
        }
        report["nodes"].append(row)
    if nodes:
        viewport = _viewport({"rejoin": np.stack(end_poses)}) if end_poses else None

        def frames():
            for paths, row in zip(views, report["nodes"], strict=True):
                frame = _frame(run, model, solver, viewport, paths, row)
                for _ in range(row["display_frames"]):
                    yield frame

        path = out_dir / f"{name}.mp4"
        movie(path, frames(), fps=report["fps"], preview=False)
        report.update(
            video=path.name,
            video_sha256=file_hash(path),
            frames=sum(r["display_frames"] for r in report["nodes"]),
            arena_crop_xy=viewport[0] if viewport else None,
            arena_crop_side_px=viewport[1] if viewport else None,
        )
    write_json(out_dir / f"{name}.json", report)
    return report


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--model", default="local", choices=("local", "dino"))
    args = parser.parse_args()
    render_visible_integration(
        args.run_dir, args.out or args.run_dir / "visible_replay", args.model
    )
