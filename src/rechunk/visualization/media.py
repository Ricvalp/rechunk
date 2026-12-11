"""Render exclusively from saved records. Physics and policy RNG are never called."""

import subprocess
import tempfile
from pathlib import Path

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont

INK = "#172d3a"
MUTED = "#546a77"
REAL = "#125b92"
PRED = "#e36c27"
REF = "#648f6b"
OLD = "#ab71ac"
PAPER = "#f7faf8"
WIDTH = 330
HEIGHT = 270


def font(size):
    try:
        return ImageFont.truetype("DejaVuSans.ttf", size)
    except OSError:
        return ImageFont.load_default(size=size)


def label(d, xy, text, size=15, fill=INK):
    d.text(xy, str(text), font=font(size), fill=fill)


def transform(task, p):
    xy = np.asarray(p)[..., :2]
    if task == "pusht":
        return np.array([56, 22]) + xy * 0.422
    return np.array([165, 130]) + xy * np.array([101, -101])


def disk(d, point, radius, fill=None, outline=None, width=1):
    x, y = point
    d.ellipse(
        (x - radius, y - radius, x + radius, y + radius), fill=fill, outline=outline, width=width
    )


def block(d, pose, color, fill=None):
    p = np.asarray(pose)
    theta = p[4]
    rot = np.array([[np.cos(theta), np.sin(theta)], [-np.sin(theta), np.cos(theta)]])
    for coords in [
        [[-60, 0], [60, 0], [60, 30], [-60, 30]],
        [[-15, 30], [15, 30], [15, 120], [-15, 120]],
    ]:
        points = [tuple(x) for x in transform("pusht", np.array(coords) @ rot + p[2:4])]
        d.polygon(points, fill=fill)
        d.line(points + points[:1], fill=color, width=2)


def draw_pose(d, task, pose, color, solid=False):
    if task == "pusht":
        block(d, pose, color, color if solid else None)
    disk(d, transform(task, pose), 6 if task == "pusht" else 4, color if solid else None, color, 2)


def line(d, task, path, color, width=2):
    if len(path) > 1:
        d.line([tuple(x) for x in transform(task, path)], fill=color, width=width)


def panel(
    task,
    title,
    observations,
    idx,
    pred=None,
    reference=None,
    command=None,
    plan=None,
    cache=None,
    subtitle="",
):
    im = Image.new("RGB", (WIDTH, HEIGHT), PAPER)
    d = ImageDraw.Draw(im)
    if task == "pusht":
        d.rectangle((56, 22, 272, 238), outline="#a4b4b5")
        block(d, [0, 0, 256, 256, np.pi / 4], "#91af96", "#e1eee1")
    else:
        d.rectangle((14, 28, 316, 231), outline="#b2c1bf")
        disk(d, transform(task, [0, 0]), 25, fill="#d1d9d7")
        disk(d, transform(task, [1.1, 0]), 8, fill="#d6ebce", outline=REF)
    if reference is not None:
        line(d, task, reference, REF)
    observed = np.asarray(observations)
    ix = min(idx, len(observed) - 1)
    if cache is not None and len(cache) and task == "pusht":
        line(d, task, cache, OLD, 1)
    if plan is not None and len(plan) and task == "pusht":
        line(d, task, plan, "#8992a4", 1)
    if pred is not None:
        j = min(idx, len(pred) - 1)
        line(d, task, pred[: j + 1], PRED)
        draw_pose(d, task, pred[j], PRED)
    line(d, task, observed[: ix + 1], REAL)
    draw_pose(d, task, observed[ix], REAL, solid=True)
    if command is not None:
        u = np.asarray(command)
        if task == "pusht":
            x, y = transform(task, u)
            d.line((x - 4, y, x + 4, y), fill="#bd2e56", width=2)
            d.line((x, y - 4, x, y + 4), fill="#bd2e56", width=2)
        else:
            p = observed[ix, :2]
            line(d, task, [p, p + 0.12 * u], "#bd2e56", 3)
    label(d, (8, 3), title, 15)
    label(d, (8, 246), subtitle, 13, MUTED)
    return im


def frame(panels, heading, foot):
    width = max(760, WIDTH * len(panels))
    height = max(p.height for p in panels)
    canvas = Image.new("RGB", (width, height + 106), PAPER)
    d = ImageDraw.Draw(canvas)
    d.rectangle((0, 0, canvas.width, 37), fill=INK)
    label(d, (10, 7), heading, 16, "white")
    margin = (width - WIDTH * len(panels)) // 2
    for i, p in enumerate(panels):
        canvas.paste(p, (margin + WIDTH * i, 40))
    # Reserve stable space for three lines so candidate-dependent rejection text stays legible.
    words = foot.split()
    lines = [""]
    f = font(14)
    for word in words:
        extended = (lines[-1] + " " + word).strip()
        if d.textlength(extended, font=f) > width - 20:
            lines.append(word)
        else:
            lines[-1] = extended
    for i, line_text in enumerate(lines):
        label(d, (10, height + 44 + 18 * i), line_text, 14)
    return canvas


def movie(path, frames, fps=10, preview=True):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    gen = iter(frames)
    first = next(gen)
    cmd = [
        imageio_ffmpeg.get_ffmpeg_exe(),
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{first.width}x{first.height}",
        "-r",
        str(fps),
        "-i",
        "pipe:0",
        "-c:v",
        "libx264",
        "-threads",
        "2",
        "-crf",
        "20",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(path),
    ]
    gif = []
    import itertools

    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        for i, im in enumerate(itertools.chain([first], gen)):
            proc.stdin.write(im.convert("RGB").tobytes())
            if preview and i % max(1, fps // 5) == 0 and len(gif) < 35:
                mini = im.copy()
                mini.thumbnail((760, 380))
                gif.append(mini.convert("P", palette=Image.Palette.ADAPTIVE))
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError(f"encoding failed: {path}")
    if gif:
        gif[0].save(
            path.with_suffix(".gif"), save_all=True, append_images=gif[1:], duration=200, loop=0
        )
    return path


def audit_frames(task, row, cfg):
    names = list(row["branches"])
    n = max(b["executed_steps"] for b in row["branches"].values())
    status = (
        "accepted"
        if row["candidate"]["accepted"]
        else "rejected: " + ", ".join(row["candidate"]["rejection_reasons"])
    )
    for i in range(n + 1):
        panels = []
        for name in names:
            b = row["branches"][name]
            obs = [row["initial"], *b["native"]]
            pred = [row["initial"], *b["predicted"]]
            u = b["issued"][i - 1] if 0 < i <= len(b["issued"]) else None
            suffix = "terminal display hold" if i >= len(obs) else "verified simulator execution"
            view = panel(
                task,
                name,
                obs,
                i,
                pred=pred,
                reference=row["reference"],
                command=u,
                subtitle=suffix,
            )
            metrics = b["metrics"]
            more = Image.new("RGB", (WIDTH, HEIGHT + 52), PAPER)
            more.paste(view, (0, 0))
            d = ImageDraw.Draw(more)
            if metrics:
                label(
                    d,
                    (8, HEIGHT + 2),
                    f"Measured terminal {metrics['terminal']:.3g}   follow {metrics['follow']:.3g}",
                    13,
                )
            else:
                label(d, (8, HEIGHT + 2), "Endpoint unavailable after termination", 13)
            key = "initial" if name == "unchanged" else "final"
            modelrow = row["exact_diagnostic"] if name == "exact" else row["candidate"]
            obj = modelrow["objectives"][key]
            label(
                d,
                (8, HEIGHT + 24),
                f"Predicted terminal {obj['terminal']:.3g}   follow {obj['follow']:.3g}",
                13,
                MUTED,
            )
            panels.append(more)
        yield frame(
            panels,
            f"{task}   {row['id']}   seed {cfg['seed']}   H{cfg['H']} K{cfg['K']} B{cfg['B']}   native t {row['physical_time'] + i}",
            f"Blue execution · Orange state-model forecast · Green demonstration · {status} · measured gain {row['delta_actual'] if row['delta_actual'] is not None else 'unavailable'}",
        )


def policy_frames(task, rows, seed):
    length = max(r["native_steps"] for r in rows)
    for i in range(length + 1):
        panels = []
        for r in rows:
            ix = min(i, r["native_steps"])
            call = r["calls"][min(ix // r["K"], len(r["calls"]) - 1)] if r["calls"] else {}
            pulse = r["pulse_start"] is not None and r["pulse_start"] <= i < r["pulse_start"] + 4
            u = r["issued"][ix - 1] if ix else None
            note = (
                "pulse"
                if pulse
                else ("terminal: " + r["termination"] if i >= r["native_steps"] else "executing")
            )
            view = panel(
                task,
                r["method"],
                r["observations"],
                ix,
                command=u,
                plan=call.get("chunk"),
                cache=call.get("cache"),
                subtitle=note,
            )
            strip = Image.new("RGB", (WIDTH, HEIGHT + 78), PAPER)
            strip.paste(view, (0, 0))
            d = ImageDraw.Draw(strip)
            lo, hi = (0, 512) if task == "pusht" else (-2.5, 2.5)
            for axis, key in enumerate(("x", "y")):
                y = HEIGHT + axis * 34
                label(d, (7, y + 5), key, 13)
                d.rectangle((25, y + 2, 310, y + 30), outline="#d0d8d7")
                for values, color in ((call.get("cache"), OLD), (call.get("chunk"), REAL)):
                    if values is None or not len(values):
                        continue
                    coords = [
                        (
                            26 + j * 281 / max(1, r["H"] - 1),
                            y + 29 - 26 * (cmd[axis] - lo) / (hi - lo),
                        )
                        for j, cmd in enumerate(values)
                    ]
                    if len(coords) > 1:
                        d.line(coords, fill=color, width=2)
            panels.append(strip)
        yield frame(
            panels,
            f"{task}   rollout {rows[0]['seed']}   train seed {seed}   H{rows[0]['H']} K{rows[0]['K']} M{rows[0]['M']}   command {i}",
            "Blue simulator pose   Red issued target / acceleration   Grey plan   Violet retained commands",
        )


def forecast_frames(task, row, kind, cfg):
    r = row["local"][kind]
    a = [row["initial"], *r["actual"]]
    p = [row["initial"], *r["predicted"]]
    errs = r["physical_errors"]["position"]
    for i in range(len(a)):
        sub = (
            "observed context"
            if i == 0
            else f"position error {errs[i - 1]:.4g}  •  joint kNN {r['support_actual']['kth'][i - 1]:.3g}"
        )
        cmd = r["issued"][i - 1] if i else None
        yield frame(
            [
                panel(task, "Simulator", a, i, command=cmd),
                panel(task, "State predictor", p, i, command=cmd),
                panel(task, "Aligned trajectories", a, i, pred=p, subtitle=sub),
            ],
            f"{task}   {row['id']}   {kind}   pipeline seed {cfg['seed']}   command {row['physical_time'] + i}",
            f"Matched native commands   •   H{cfg['H']} K{cfg['K']} B{cfg['B']}   •   Blue measured / orange forecast in overlay",
        )


def solver_frames(task, row, cfg):
    c = row["candidate"]
    samples = c["solver"]["intermediate"]
    if not samples:
        return
    start = c["prefix_native"][-1]
    for s in samples:
        trajectory = s.get("predicted_native", [])
        for _ in range(6):
            dpanel = panel(
                task,
                "Fixed post-prefix state",
                [start],
                0,
                reference=row["reference"],
                subtitle="computational time only",
            )
            pp = panel(
                task,
                "Best candidate forecast"
                if len(trajectory)
                else "Trajectory unavailable for this iteration",
                [start, *trajectory],
                len(trajectory),
                reference=row["reference"],
                subtitle=f"best J {c['solver']['trace'][s['iteration']]['best_J']:.5g}",
            )
            graph = Image.new("RGB", (WIDTH, HEIGHT), PAPER)
            d = ImageDraw.Draw(graph)
            label(d, (6, 4), "Native corrective commands", 16)
            cmds = np.array(s["actions"])
            refs = np.array(c["initial_commands"])
            for k, (u, v) in enumerate(zip(cmds, refs)):
                label(
                    d,
                    (8, 44 + 40 * k),
                    f"q+{k}   [{u[0]:.2f}, {u[1]:.2f}]   edit {np.linalg.norm(u - v):.2f}",
                    13,
                )
            yield frame(
                [dpanel, pp, graph],
                f"{task}   {row['id']}   solver iteration {s['iteration']}   seed {cfg['seed']}",
                f"Offline optimization   •   physical clock held at q={c['q']}   •   H{cfg['H']} K{cfg['K']} B{cfg['B']}",
            )


def write_browser_webm(path):
    """Atomically encode a VP9 copy of an MP4 for offline browser playback."""
    path = Path(path)
    webm = path.with_suffix(".webm")
    with tempfile.TemporaryDirectory(dir=webm.parent) as directory:
        tmp = Path(directory) / webm.name
        subprocess.run(
            [
                imageio_ffmpeg.get_ffmpeg_exe(),
                "-loglevel",
                "error",
                "-i",
                str(path),
                "-an",
                "-c:v",
                "libvpx-vp9",
                "-threads",
                "2",
                "-row-mt",
                "1",
                "-deadline",
                "realtime",
                "-cpu-used",
                "6",
                "-b:v",
                "0",
                "-crf",
                "26",
                str(tmp),
            ],
            check=True,
        )
        tmp.replace(webm)
    return webm
