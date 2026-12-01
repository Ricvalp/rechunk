"""Render synchronized physical branches exclusively from saved comparison traces."""

import math
from pathlib import Path
import textwrap

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw

from rechunk.visualization.media import (
    INK,
    PAPER,
    PRED,
    REAL,
    REF,
    draw_pose,
    font,
    panel,
)


def _native_path(trace, kind):
    obj = trace.get("predicted", {}).get(kind)
    if isinstance(obj, dict):
        obj = obj.get("poses", obj.get("native"))
    return np.asarray(obj) if obj is not None and len(obj) else None


def _pendulum(title, measured, predicted, expert, i):
    im = Image.new("RGB", (330, 270), PAPER)
    d = ImageDraw.Draw(im)
    d.text((9, 4), title, font=font(14), fill=INK)
    pivot = np.array([165, 185])
    radius = 120.0
    d.line((165, 42, 165, 201), fill="#c9cecc", width=1)

    def rod(path, color, width):
        if path is None or not len(path):
            return
        angle = float(np.asarray(path[min(i, len(path) - 1)]).reshape(-1)[0])
        if not math.isfinite(angle):
            return
        tip = tuple(pivot + radius * np.array([math.sin(angle), -math.cos(angle)]))
        d.line((tuple(pivot), tip), fill=color, width=width)
        r = 5
        d.ellipse((tip[0] - r, tip[1] - r, tip[0] + r, tip[1] + r), fill=color)

    rod(expert, REF, 3)
    rod(predicted, PRED, 3)
    rod(measured, REAL, 4)
    d.ellipse((161, 181, 169, 189), fill=INK)
    return im


def case_movie(task, traces, dest, caption):
    """Traces contain separately restored branches at a common absolute physical q."""
    # Keep one unchanged branch. Include competing corrected targets and students.
    columns = {}
    expert = None
    for name, tr in traces:
        original = tr.get("expert")
        if isinstance(original, dict):
            original = original.get("poses")
        if original is not None:
            expert = np.asarray(original)
        for key, b in tr.get("branches", {}).items():
            if not isinstance(b, dict) or not b.get("poses"):
                continue
            title = key if key != "teacher" else name
            columns.setdefault(
                title,
                (
                    b,
                    _native_path(tr, key),
                    tr.get("solver_status") if key == "teacher" else None,
                    tr.get("replan_steps", []),
                ),
            )
    if not columns:
        return None
    names = list(columns)
    # Display all methods over multiple synchronized rows. Each retained frame
    # after termination is explicitly marked as held.
    ncols = min(3, len(names))
    nrows = math.ceil(len(names) / ncols)
    start = min(
        b.get("steps", [traces[0][1].get("start_step", 0)])[0] for b, _, _, _ in columns.values()
    )
    end = max(
        b.get("steps", list(range(start, start + len(b["poses"]))))[-1]
        for b, _, _, _ in columns.values()
    )
    target = traces[0][1].get("target_step")
    width = max(660, ncols * 330)
    missing = [
        f"{name} ({(tr.get('solver_status') or tr.get('teacher_reason') or 'unavailable').split(',')[0].replace('_', ' ')})"
        for name, tr in traces
        if not (tr.get("branches") or {}).get("teacher")
    ]
    notes = (
        textwrap.wrap("No executed correction for " + ", ".join(missing), width=max(70, width // 7))
        if missing
        else []
    )
    size = (width, 66 + nrows * 308 + 38 + 18 * len(notes))
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    writer = imageio_ffmpeg.write_frames(
        str(dest.with_suffix(".mp4")),
        size,
        fps=10,
        codec="libx264",
        macro_block_size=1,
        output_params=["-threads", "1"],
    )
    gif = []
    durations = []
    stride = max(1, math.ceil((end - start) / 80))
    ticks = list(range(start, end + 1))
    gif_ticks = sorted({*ticks[::stride], end})
    writer.send(None)
    try:
        for tick in ticks:
            canvas = Image.new("RGB", size, PAPER)
            d = ImageDraw.Draw(canvas)
            d.rectangle((0, 0, size[0], 60), fill=INK)
            d.text((12, 5), caption, font=font(17), fill="white")
            d.text(
                (12, 32),
                f"Native step {tick}   {tick * 0.1:.1f} s   |   query {start}   |   teacher endpoint {target if target is not None else 'unavailable'}",
                font=font(15),
                fill="white",
            )
            for idx, title in enumerate(names):
                b, pred, status, replans = columns[title]
                steps = b.get("steps", list(range(start, start + len(b["poses"]))))
                i = min(max(0, tick - int(steps[0])), len(steps) - 1)
                poses = np.asarray(b["poses"])
                issued = b.get("applied", [])
                intended = b.get("intended", [])
                command = issued[i - 1] if i and i <= len(issued) else None
                if task == "pusht":
                    view = panel(task, title, poses, i, pred=pred, command=command)
                    if expert is not None and len(expert):
                        draw_pose(ImageDraw.Draw(view), task, expert[min(i, len(expert) - 1)], REF)
                else:
                    view = _pendulum(title, poses, pred, expert, i)
                tile = Image.new("RGB", (330, 308), PAPER)
                tile.paste(view.crop((0, 0, 330, 243)), (0, 0))
                view = tile
                dv = ImageDraw.Draw(view)
                if i and command is not None:
                    text = "Issued " + np.array2string(
                        np.asarray(command), precision=2, suppress_small=True
                    )
                    if i <= len(intended):
                        text += "   intended " + np.array2string(
                            np.asarray(intended[i - 1]), precision=2, suppress_small=True
                        )
                    dv.text((7, 245), text, font=font(12), fill=INK)
                state = (
                    "terminal hold"
                    if tick > steps[-1]
                    else "terminal"
                    if tick == steps[-1]
                    else "physical rollout"
                )
                dv.text(
                    (7, 265),
                    state
                    + (
                        " · student replan"
                        if title.startswith("student:") and tick in replans
                        else ""
                    )
                    + (" · B endpoint" if tick == target else ""),
                    font=font(13),
                    fill=INK,
                )
                if status:
                    note = (
                        "Accepted for training"
                        if status == "accepted"
                        else "Rejected: " + status.split(",")[0].replace("_", " ")
                    )
                    dv.text((7, 284), note, font=font(12), fill=INK)
                canvas.paste(view, (idx % ncols * 330, 62 + idx // ncols * 308))
            d.text(
                (10, 66 + nrows * 308 + 5),
                "Blue: physical execution    Orange: model forecast    Green: recorded reference",
                font=font(13),
                fill=INK,
            )
            for j, note in enumerate(notes):
                d.text((10, 66 + nrows * 308 + 26 + j * 18), note, font=font(12), fill=INK)
            writer.send(np.asarray(canvas).tobytes())
            if tick in gif_ticks:
                small = canvas.copy()
                small.thumbnail((900, 700))
                gif.append(small.convert("P", palette=Image.Palette.ADAPTIVE))
                j = len(gif) - 1
                durations.append(100 * (gif_ticks[j + 1] - tick) if j + 1 < len(gif_ticks) else 100)
    finally:
        writer.close()
    gif[0].save(
        dest.with_suffix(".gif"),
        save_all=True,
        append_images=gif[1:],
        duration=durations,
        loop=0,
        disposal=2,
    )
    return dict(
        first_step=int(start),
        last_step=int(end),
        frames=end - start + 1,
        duration_seconds=(end - start + 1) * 0.1,
        columns=names,
    )
