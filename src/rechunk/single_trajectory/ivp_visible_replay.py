"""A single-board view of the measured prefix deviation and its physical recovery."""

import itertools
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from rechunk.artifacts import file_hash, read, write_json
from rechunk.reporting.trajectory_forecasts import _block_vertices
from rechunk.visualization.media import movie

from .ivp_rollout_media import _check_archive, _font
from .wm_evaluation import native_errors

PAPER = "#f6f7f5"
INK = "#162c39"
MUTED = "#495d68"
REFERENCE = "#556773"
EDITED = "#bc510e"
CORRECTED = "#006ba8"
FILL = "#e3e8eb"
EDGE = "#b9c3c6"
PUSHER_RADIUS = 15.0
MODEL_LABEL = {"local": "Kinematic world model", "dino": "DINO-WM"}


def _text(draw, xy, message, size=20, color=INK, bold=False, anchor="lt"):
    draw.text(xy, message, fill=color, font=_font(size, bold), anchor=anchor)


def _viewport(paths):
    points = []
    for poses in paths.values():
        points.extend(
            [
                poses[:, :2] - PUSHER_RADIUS,
                poses[:, :2] + PUSHER_RADIUS,
                _block_vertices(poses).reshape(-1, 2),
            ]
        )
    xy = np.concatenate(points)
    lo, hi = xy.min(axis=0), xy.max(axis=0)
    span = min(512.0, max(110.0, np.max(hi - lo) + 32.0))
    origin = np.clip((lo + hi - span) / 2.0, 0, 512 - span)
    return origin, span


def _dashes(draw, path, color, width, dash=9.0, gap=5.0):
    """Continuous dash phase even when the path is sampled in tiny increments."""
    phase = 0.0
    period = dash + gap
    for start, end in itertools.pairwise(path):
        delta = end - start
        length = np.linalg.norm(delta)
        if length == 0:
            continue
        consumed = 0.0
        while consumed < length - 1e-8:
            limit = dash if phase < dash else period
            next_length = min(length - consumed, limit - phase)
            if phase < dash:
                segment = np.vstack(
                    (
                        start + delta * (consumed / length),
                        start + delta * ((consumed + next_length) / length),
                    )
                )
                draw.line([tuple(p) for p in segment], fill=color, width=width)
            consumed += next_length
            phase += next_length
            if phase > period - 1e-8:
                phase = 0.0
            elif abs(phase - dash) < 1e-8:
                phase = dash


def _overlay(paths, viewport, step, k, side, *, trails=True):
    origin, span = viewport
    # Draw once at twice the display resolution to keep overlapping thin outlines legible.
    size = 2 * side
    image = Image.new("RGB", (size, size), "white")
    draw = ImageDraw.Draw(image)
    scale = size / span

    def mapped(xy):
        return (xy - origin) * scale

    ref_polygon = mapped(_block_vertices(paths["expert"][step : step + 1])[0])
    draw.polygon([tuple(p) for p in ref_polygon], fill=FILL)
    ref_xy = mapped(paths["expert"][step, :2])
    radius = PUSHER_RADIUS * scale
    draw.ellipse((*tuple(ref_xy - radius), *tuple(ref_xy + radius)), fill=FILL)
    names = ["expert"]
    if step:
        names.append("unchanged")
    if step > k and "corrected" in paths:
        names.insert(1, "corrected")
    angles = np.linspace(0, 2 * np.pi, 81)
    circle = np.column_stack((np.cos(angles), np.sin(angles))) * radius
    for name in names:
        poses = paths[name]
        xy = mapped(poses[step, :2])
        poly = mapped(_block_vertices(poses[step : step + 1])[0])
        color = {"expert": REFERENCE, "unchanged": EDITED, "corrected": CORRECTED}[name]
        lines = [np.vstack((poly, poly[0])), xy + circle]
        if trails:
            lines.insert(
                0, mapped(poses[k if name == "corrected" else 0 : step + 1, :2])
            )
        for line in lines:
            if len(line) < 2:
                continue
            if name == "unchanged":
                _dashes(draw, line, color, width=4, dash=16, gap=12)
            else:
                width = 8 if name == "expert" else 5
                draw.line(
                    [tuple(p) for p in line], fill=color, width=width, joint="curve"
                )
        draw.ellipse((*tuple(xy - 4), *tuple(xy + 4)), fill=color)
    draw.rectangle((0, 0, size - 1, size - 1), outline=EDGE, width=2)
    # A local scale bar preserves native units under the common zoom.
    bar_px = 25
    bar_left = 22
    bar_y = size - 26
    draw.line((bar_left, bar_y, bar_left + bar_px * scale, bar_y), fill=MUTED, width=3)
    _text(draw, (bar_left, bar_y - 8), "25 px", size=22, color=MUTED, anchor="lb")
    return image.resize((side, side), Image.Resampling.LANCZOS)


def _phase(step, k, b, last):
    if step == 0:
        return "Shared start"
    if step == k:
        return "End of the edited prefix"
    if step == k + b:
        return "Planned rejoin"
    if step == last:
        return "Replay ended early"
    if step < k:
        return "Executing the edited prefix"
    return "After the edited prefix"


def _legend(draw, xy, corrected):
    x, y = xy
    styles = [(REFERENCE, "Expert"), (EDITED, "Edited prefix + original commands")]
    if corrected:
        styles.append((CORRECTED, "Edited prefix + correction"))
    for color, label in styles:
        if color == EDITED:
            for left in (x, x + 14):
                draw.line((left, y + 9, left + 9, y + 9), fill=color, width=4)
        else:
            draw.line((x, y + 9, x + 24, y + 9), fill=color, width=4)
        _text(draw, (x + 32, y), label, size=17)
        x += 53 + draw.textlength(label, font=_font(17))


def _errors(paths, name, step):
    return native_errors(paths[name][step], paths["expert"][step])


def _distance(value):
    if 0 < value < 0.01:
        return "<0.01"
    return f"{value:.2f}"


def _readout(draw, xy, paths, step, k):
    x, y = xy
    _text(draw, (x, y), "Distance from expert at this step", size=18, bold=True)
    for i, caption in enumerate(("Pusher", "T position", "T angle")):
        _text(draw, (x + (140, 225, 327)[i], y + 29), caption, 16, MUTED)
    for j, (name, label, color) in enumerate(
        (
            (
                "unchanged",
                "Edited prefix" if step <= k else "Uncorrected",
                EDITED,
            ),
            ("corrected", "Corrected", CORRECTED),
        )
    ):
        if name not in paths or (name == "corrected" and step <= k):
            continue
        row_y = y + 58 + 28 * j
        _text(draw, (x, row_y), label, 15, color, bold=True)
        for dx, value, units in zip(
            (140, 225, 327),
            _errors(paths, name, step),
            (" px", " px", "°"),
            strict=True,
        ):
            _text(draw, (x + dx, row_y), f"{_distance(value)}{units}", 16)


def _subtitle(run, model, success):
    dx, dy = run["offset_xy"]
    edit = f"Prefix targets shifted ({dx:+g}, {dy:+g}) px"
    outcome = (
        MODEL_LABEL.get(model, model)
        if success
        else f"{MODEL_LABEL.get(model, model)} solve incomplete"
    )
    return f"Episode {run['episode']:03d}    ·    {edit}    ·    {outcome}"


def _figure(run, model, paths, viewport, last):
    success = "corrected" in paths
    k, b = run["K"], run["B"]
    image = Image.new("RGB", (1152, 840), PAPER)
    draw = ImageDraw.Draw(image)
    _text(draw, (34, 20), "What the prefix edit does in Push-T", 35, bold=True)
    _text(draw, (35, 69), _subtitle(run, model, success), 19, MUTED)
    _legend(draw, (35, 106), success)
    for x, step in zip((35, 608), (min(last, k), last), strict=True):
        _text(draw, (x, 151), _phase(step, k, b, last), 24, bold=True)
        _text(draw, (x + 500, 157), f"Step {step}", 18, MUTED, anchor="rt")
        image.paste(_overlay(paths, viewport, step, k, 475), (x + 14, 190))
        _readout(draw, (x, 683), paths, step, k)
    note = "Circles show pushers. Lines show their paths. Shading marks the expert T."
    if success:
        note += " Both edited runs share the orange prefix."
    _text(draw, (35, 809), note, 16, MUTED)
    return image


def _movie_frame(run, model, paths, viewport, step, last):
    success = "corrected" in paths
    k, b = run["K"], run["B"]
    image = Image.new("RGB", (1032, 696), PAPER)
    draw = ImageDraw.Draw(image)
    _text(draw, (30, 20), _phase(step, k, b, last), 35, bold=True)
    _text(draw, (31, 69), _subtitle(run, model, success), 18, MUTED)
    _legend(draw, (31, 106), success)
    image.paste(_overlay(paths, viewport, step, k, 528), (31, 148))
    _text(draw, (595, 176), f"Step {step} of {last}", 28, bold=True)
    _text(draw, (596, 221), f"{step / 10:.1f} s of physical time", 19, MUTED)
    if step <= k:
        words = (
            ["The two edited runs share", "the same prefix."]
            if success
            else ["Compare the edited prefix", "with the expert."]
        )
    else:
        words = (
            ["Orange uses the expert commands.", "Blue uses the solved commands."]
            if success
            else ["Orange continues with the", "original expert commands."]
        )
    for row, word in enumerate(words):
        _text(draw, (596, 281 + 27 * row), word, 20)
    _readout(draw, (596, 409), paths, step, k)
    _text(draw, (596, 597), "Circle = pusher   ·   Outline = T", 17, MUTED)
    _text(draw, (596, 627), "Trails trace the pusher center.", 17, MUTED)
    return image


def render_visible_replay(run_dir, out_dir, model="local"):
    """Save two same-scale snapshots, a paused overlay movie, and its physics provenance."""
    run_dir, out_dir = Path(run_dir), Path(out_dir)
    run = read(run_dir / "run.json")
    audit = read(run_dir / "physical_audit.json")
    if model not in run["models"]:
        raise ValueError(f"{model} was not used in {run_dir}")
    records = _check_archive(run, audit)
    t, k, b = run["t"], run["K"], run["B"]
    names = {"expert": "expert", "unchanged": "unchanged"}
    if model in records:
        names["corrected"] = model
    last = min(k + b, min(records[n]["last_tick"] for n in names.values()) - t)
    if last < 0:
        raise ValueError("A physical branch ended before the prefix started")
    paths = {label: records[n]["obs"][t : t + last + 1] for label, n in names.items()}
    for poses in paths.values():
        np.testing.assert_array_equal(poses[0], paths["expert"][0])
    if "corrected" in paths:
        np.testing.assert_array_equal(
            paths["corrected"][: k + 1], paths["unchanged"][: k + 1]
        )
    viewport = _viewport(paths)
    out_dir.mkdir(parents=True, exist_ok=True)
    prefix = f"physical_overlay_{model}"
    png, mp4 = out_dir / f"{prefix}.png", out_dir / f"{prefix}.mp4"
    _figure(run, model, paths, viewport, last).save(png)
    fps = 10
    repeats = [
        20 if s == k or s == last else 8 if s == 0 else 3 for s in range(last + 1)
    ]

    def frames():
        for step, count in enumerate(repeats):
            frame = _movie_frame(run, model, paths, viewport, step, last)
            for _ in range(count):
                yield frame

    movie(mp4, frames(), fps=fps, preview=False)
    report = {
        "source_sha256": {
            file: file_hash(run_dir / file)
            for file in ("run.json", "physical_audit.json")
        },
        "status": run["models"][model]["status"],
        "physical_branches": names,
        "first_native_tick": t,
        "last_relative_step": last,
        "arena_crop_xy": viewport[0].tolist(),
        "arena_crop_side_px": float(viewport[1]),
        "native_hz": 10,
        "display_fps": fps,
        "frame_counts_by_native_observation": repeats,
        "figure": png.name,
        "video": mp4.name,
    }
    write_json(out_dir / f"{prefix}.json", report)
    return report


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--model", default="local", choices=("local", "dino"))
    args = parser.parse_args()
    render_visible_replay(
        args.run_dir, args.out or args.run_dir / "visible_replay", args.model
    )
