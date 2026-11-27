"""Render synchronized offline correction examples from native commands and poses."""

from __future__ import annotations

from html import escape
from io import BytesIO
from pathlib import Path
from urllib.parse import quote

import matplotlib
import numpy as np
from PIL import Image, ImageDraw

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from rechunk.artifacts import read, write_json
from rechunk.evaluation.common import physical_errors
from .trajectory_forecasts import _block_vertices, _document, _font, _table

STREAM_LABELS = {
    "expert": "Recorded expert",
    "proposal": "Original artificial chunk",
    "uncorrected": "Unchanged continuation",
    "optimized": "Optimized correction",
}
COLORS = {
    "expert": "#266b99",
    "proposal": "#b16b11",
    "uncorrected": "#8765a3",
    "optimized": "#08786d",
}
TEXT, MUTED, PAPER, LIGHT, RULE = "#182e39", "#445c68", "#ffffff", "#f2f5f5", "#bdcbd0"
PHYS, GHOST, TARGET = "#303940", "#b8c7cf", "#6b91a7"
PHASE_COLORS = ["#fae8c9", "#dceee7", "#e6edf4"]
W, CW, PAD, PLOT = 1296, 313, 14, 232


def _number(x):
    return f"{float(x):.3g}" if x is not None and np.isfinite(x) else "—"


def _identity(r):
    cfg = r["config"]
    base = f"episode-{int(r['episode_id'])}-t{int(r['t'])}-h{int(cfg['H'])}-k{int(cfg['K'])}-b{int(cfg['B'])}"
    if "proposal_chunk" in r["commands"]:
        policy = r["proposal_source"]
        return f"{base}-{policy['method']}-{quote(str(policy['checkpoint_hash'])[:12], safe='')}"
    return base


def _checkpoint(r):
    value = r.get("checkpoint_hash") or r.get("world_model_checkpoint_hash") or "unavailable"
    return str(value)


def _checkpoint_label(r):
    meta = r.get("checkpoint") or {}
    parts = ["World model"]
    family = meta.get("family")
    if family:
        parts.append(str(family))
    component = Path(meta.get("path", "")).parent.name
    if component.startswith("member_"):
        parts.append(component.replace("_", " "))
    if meta.get("selected_update") is not None:
        parts.append(f"update {meta['selected_update']:,}")
    parts.append(_checkpoint(r)[:14])
    return " · ".join(parts)


def _replay(r):
    result = {}
    source = r.get("physical_replay") or {}
    direct = r.get("physical_poses") or {}
    for name in ("expert", "uncorrected", "optimized"):
        raw = direct.get(name)
        b = source.get("branches", {}).get("unchanged" if name == "uncorrected" else name)
        if raw is None and b is not None:
            raw = b.get("native")
        if raw is not None and len(raw):
            result[name] = np.asarray(raw, dtype=np.float64)
    return result


def _prepare(r):
    cfg = r["config"]
    t, q = int(r["t"]), int(r["q"])
    H, K, B = (int(cfg[k]) for k in ("H", "K", "B"))
    rejoin = int(r["rejoin_step"])
    if q != t + K or rejoin != q + B or not 1 <= B <= H or not 1 <= K <= H:
        raise ValueError("inconsistent prefix, correction or rejoin clocks")
    steps = np.arange(t, q + H + 1)
    if not np.array_equal(r["observation_steps"], steps) or not np.array_equal(
        r["command_steps"], steps[:-1]
    ):
        raise ValueError("commands must start at t and produce the next observation")
    task = r["task"]
    dim = 5 if task == "pusht" else 4
    poses, commands = {}, {}
    policy = r.get("proposal_source") if "proposal_chunk" in r["commands"] else None
    if "proposal_chunk" in r["commands"]:
        if not policy or policy.get("method") not in ("W0", "R"):
            raise ValueError("a policy proposal must identify its W0 or R source")
        original = "proposal_chunk"
        plan_length = int(policy["H"])
        original_steps = np.arange(t, t + plan_length + 1)
        if not np.array_equal(
            r["proposal_observation_steps"], original_steps
        ) or not np.array_equal(r["proposal_command_steps"], original_steps[:-1]):
            raise ValueError("the native policy proposal must have its own contiguous clock")
    else:
        original, plan_length = "artificial_chunk", H
    if plan_length < K:
        raise ValueError("the proposal is shorter than its issued prefix")
    names = STREAM_LABELS.copy()
    if policy:
        names["proposal"] = f"{policy['method']} policy chunk"
    for name in names:
        key = original if name == "proposal" else name
        n = plan_length if name == "proposal" else K + H
        poses[name] = np.asarray(r["poses"][key], dtype=np.float64)
        commands[name] = np.asarray(r["commands"][key], dtype=np.float64)
        if poses[name].shape != (n + 1, dim) or commands[name].shape != (n, 2):
            raise ValueError(f"incorrect pose or command length for {name}")
        if not (np.isfinite(poses[name]).all() and np.isfinite(commands[name]).all()):
            raise ValueError(f"case has a nonfinite native coordinate in {name}")
    # The synchronized GIF ends at the final replacement observation. The source
    # record preserves every policy action and pose, including any longer tail.
    poses["proposal"] = poses["proposal"][: len(steps)]
    commands["proposal"] = commands["proposal"][: len(steps) - 1]
    target = np.asarray(r["commands"]["target"], dtype=np.float64)
    if not np.array_equal(target, commands["optimized"][K:]):
        raise ValueError("saved target differs from optimized continuation")
    if not (
        np.array_equal(commands["uncorrected"][K:], commands["expert"][K:])
        and np.array_equal(target[B:], commands["expert"][K + B :])
        and np.array_equal(commands["optimized"][:K], commands["proposal"][:K])
        and np.array_equal(commands["uncorrected"][:K], commands["optimized"][:K])
    ):
        raise ValueError("saved streams disagree on the issued prefix or recorded suffix")
    replay = _replay(r)
    for name, path in replay.items():
        if path.ndim != 2 or path.shape[1] != dim or len(path) > len(steps):
            raise ValueError(f"invalid native replay grid for {name}")
    # Everything rendered below uses the prefix-relative clock. The source record
    # keeps original episode indices for raw indexing and target export.
    return dict(
        names=names,
        source=policy["method"] if policy else "Artificial",
        plan_length=plan_length,
        H=H,
        K=K,
        B=B,
        rejoin=K + B,
        end=K + H,
        steps=steps - t,
        poses=poses,
        commands=commands,
        target=target,
        replay=replay,
        task=task,
        dt=float(r["command_dt"]),
    )


def _light(color, amount=0.68):
    a = np.array([int(color[i : i + 2], 16) for i in (1, 3, 5)])
    b = np.rint(a * (1 - amount) + 255 * amount).astype(int)
    return "#%02x%02x%02x" % tuple(b)


def _coords(c):
    """One square map domain for every stream, time and physical overlay in the case."""
    xy = []
    for p in [*c["poses"].values(), *c["replay"].values()]:
        xy.append(p[:, :2])
        if c["task"] == "pusht":
            xy.extend([p[:, 2:4], _block_vertices(p).reshape(-1, 2)])
    if c["task"] == "pusht":
        xy.extend(c["commands"].values())
    coords = np.concatenate(xy)
    coords = coords[np.isfinite(coords).all(axis=1)]
    lo, hi = coords.min(0), coords.max(0)
    span = max(float((hi - lo).max()) * 1.14, 40 if c["task"] == "pusht" else 0.1)
    center = (hi + lo) / 2
    direction = np.array([1, 1 if c["task"] == "pusht" else -1])

    def convert(points, i):
        return (np.asarray(points) - center) / span * PLOT * direction + np.array(
            [PAD + i * (CW + 6) + CW / 2, 306]
        )

    return convert, span


def _line(draw, points, color, width=2):
    if len(points) > 1 and np.isfinite(points).all():
        draw.line([tuple(p) for p in points], fill=color, width=width)


def _dashed(draw, points, color, width=1, dash=4):
    for a, b in zip(points[:-1], points[1:]):
        if not np.isfinite([a, b]).all():
            continue
        d = b - a
        length = float(np.linalg.norm(d))
        if length:
            for start in np.arange(0, length, 2 * dash):
                begin, end = a + d * (start / length), a + d * (min(start + dash, length) / length)
                draw.line([tuple(begin), tuple(end)], fill=color, width=width)


def _marker(draw, p, r, color, solid=False):
    x, y = p
    draw.ellipse(
        (x - r, y - r, x + r, y + r), fill=color if solid else None, outline=color, width=2
    )


def _pose(draw, points, verts, step, color, *, dashed=False, solid=False):
    p = points[step]
    if np.isfinite(p).all():
        _marker(draw, p, 4, color, solid)
    if verts is not None:
        (_dashed if dashed else _line)(draw, verts[step], color, 2 if not dashed else 1)


def _phase(c, s):
    if s == 0:
        return "Initial observed pose"
    if s < c["K"]:
        return f"{c['source']} prefix in progress"
    if s == c["K"]:
        return "Correction anchor · last prefix command has landed"
    if s < c["rejoin"]:
        return "Correction in progress"
    if s == c["rejoin"]:
        return "Rejoin target time · compare with the recorded pose"
    return "Recorded expert commands after the intended rejoin"


def _timeline(d, c, s):
    left, right, top = 28, W - 29, 88

    def X(time):
        return left + (right - left) * time / c["end"]

    for x1, x2, label, color in zip(
        (0, c["K"], c["rejoin"]),
        (c["K"], c["rejoin"], c["end"]),
        (f"{c['source']} prefix", "B optimized commands", "Recorded expert suffix"),
        PHASE_COLORS,
    ):
        if x1 != x2:
            d.rectangle((X(x1), top, X(x2), top + 22), fill=color)
            if X(x2) - X(x1) > d.textlength(label, font=_font(12)) + 7:
                d.text(
                    ((X(x1) + X(x2)) / 2, top + 3), label, fill=TEXT, font=_font(12), anchor="mt"
                )
    for i, (time, label) in enumerate(
        [
            (0, "prefix start 0"),
            (c["K"], f"anchor {c['K']}"),
            (c["rejoin"], f"target {c['rejoin']}"),
            (c["end"], f"end {c['end']}"),
        ]
    ):
        if i == 2 and c["rejoin"] == c["end"]:
            continue
        x = X(time)
        d.line((x, top + 22, x, top + 26), fill=MUTED)
        d.text(
            (x, top + 28),
            label,
            fill=MUTED,
            font=_font(12),
            anchor=("lt" if i == 0 else ("rt" if i == 3 else "mt")),
        )
    x = X(s)
    d.line((x, top - 3, x, top + 22), fill=TEXT, width=2)
    d.polygon([(x - 4, top - 4), (x + 4, top - 4), (x, top + 2)], fill=TEXT)


def _geometry(c, convert):
    streams = []
    for i, name in enumerate(c["names"]):

        def geometry(p):
            return (
                convert(p[:, :2], i),
                convert(_block_vertices(p), i) if c["task"] == "pusht" else None,
                convert(p[:, 2:4], i) if c["task"] == "pusht" else None,
            )

        streams.append(
            dict(
                model=geometry(c["poses"][name]),
                expert=geometry(c["poses"]["expert"]),
                replay=geometry(c["replay"][name]) if name in c["replay"] else None,
                commands=convert(c["commands"][name], i) if c["task"] == "pusht" else None,
            )
        )
    return streams


def _stream_note(name, c, j):
    if name == "expert":
        return "Recorded observation and archived command"
    if name == "proposal":
        if j > c["plan_length"]:
            return f"Proposed path ends at step {c['plan_length']}"
        return (
            "Proposed suffix · never issued"
            if j > c["K"]
            else "Model forecast · first K commands issued"
        )
    if j <= c["K"]:
        return "Model forecast · same issued prefix"
    if name == "uncorrected":
        return "Model forecast · original expert commands"
    return (
        "Model forecast · optimized commands"
        if j <= c["K"] + c["B"]
        else "Model forecast · recorded expert suffix"
    )


def _draw_card(d, c, i, name, j, g):
    left = PAD + i * (CW + 6)
    color = COLORS[name]
    d.rounded_rectangle((left, 141, left + CW, 531), radius=7, fill=PAPER, outline=RULE)
    d.text((left + 10, 148), c["names"][name], fill=color, font=_font(18))
    d.text((left + 10, 171), _stream_note(name, c, j), fill=MUTED, font=_font(12))
    gx = left + CW / 2
    d.rectangle((gx - PLOT / 2, 306 - PLOT / 2, gx + PLOT / 2, 306 + PLOT / 2), outline="#e2e9e9")
    k = min(j, len(c["poses"][name]) - 1)
    expert = g["expert"]
    goal = c["K"] + c["B"]
    if c["task"] == "pusht":
        _dashed(d, expert[1][goal], TARGET, dash=3)
    else:
        _marker(d, expert[0][goal], 6, TARGET)
    _line(d, expert[0][: j + 1], GHOST)
    if expert[2] is not None:
        _line(d, expert[2][: j + 1], GHOST)
    m = g["model"]
    _line(d, m[0][: k + 1], _light(color, 0.5), 2)
    if m[2] is not None:
        _line(d, m[2][: k + 1], color, 2)
    replay = g["replay"]
    if replay and name != "expert":
        p_end = min(j + 1, len(replay[0]))
        _dashed(d, replay[0][:p_end], PHYS, width=1)
        if replay[2] is not None:
            _dashed(d, replay[2][:p_end], PHYS)
    active = k == j
    if active:
        _pose(d, m[0], m[1], j, color, solid=name == "expert")
        if replay and j < len(replay[0]) and name != "expert":
            _pose(d, replay[0], replay[1], j, PHYS, dashed=True)
        if j and g["commands"] is not None:
            x, y = g["commands"][j - 1]
            d.line((x - 4, y - 4, x + 4, y + 4), fill=color, width=2)
            d.line((x - 4, y + 4, x + 4, y - 4), fill=color, width=2)
    if not active:
        _pose(d, m[0], m[1], k, _light(color, 0.35))
        d.text(
            (left + 10, 434),
            f"Final forecast at step {c['plan_length']}",
            fill=MUTED,
            font=_font(14),
        )
        d.text(
            (left + 10, 457),
            f"No proposed command after {c['plan_length'] - 1}.",
            fill=MUTED,
            font=_font(13),
        )
        return
    if j:
        u = c["commands"][name][j - 1]
        cmd = f"Command {j - 1}:  [{u[0]:.1f}, {u[1]:.1f}]"
    else:
        cmd = "Initial observation"
    p = c["poses"][name][j]
    if c["task"] == "pusht":
        p1 = f"Pusher  ({p[0]:.1f}, {p[1]:.1f}) px"
        p2 = f"Block  ({p[2]:.1f}, {p[3]:.1f}) px   {np.rad2deg(p[4]) % 360:.1f}°"
    else:
        p1 = f"Position  ({p[0]:.3f}, {p[1]:.3f}) m"
        p2 = f"Velocity  ({p[2]:.3f}, {p[3]:.3f}) m/s"
    d.text((left + 10, 433), cmd, fill=color, font=_font(14))
    d.text((left + 10, 456), p1, fill=TEXT, font=_font(13))
    d.text((left + 10, 476), p2, fill=TEXT, font=_font(13))
    if name == "expert":
        status = "Recorded reference for every comparison"
    elif name == "proposal":
        status = f"Original plan horizon through {c['plan_length']}"
    elif replay is None:
        status = "Model prediction"
    elif j < len(replay[0]):
        status = "Dark dashed outline: simulator replay"
    else:
        status = f"Replay data ends at {len(replay[0]) - 1}"
    d.text((left + 10, 504), status, fill=MUTED, font=_font(12))


def _frames(r, c):
    convert, span = _coords(c)
    geometry = _geometry(c, convert)
    spec = f"H {c['H']}   K {c['K']}   B {c['B']}"
    if "proposal_chunk" in r["commands"]:
        spec += f"     {c['source']} update {r['proposal_source']['checkpoint_update']:,}"
    task = "Push-T" if c["task"] == "pusht" else c["task"].replace("_", " ")
    unit = "px" if c["task"] == "pusht" else "m"
    for s in c["steps"]:
        im = Image.new("RGB", (W, 595), LIGHT)
        d = ImageDraw.Draw(im)
        d.rectangle((0, 0, W, 42), fill=TEXT)
        d.text(
            (PAD, 7),
            f"{task}   /   validation episode {r['episode_id']}      {spec}",
            font=_font(20),
            fill="white",
        )
        d.text(
            (W - PAD, 12),
            _checkpoint_label(r),
            font=_font(14),
            fill="white",
            anchor="rt",
        )
        d.text(
            (PAD, 51),
            f"Relative step {s}  ·  {s * c['dt']:.1f} s from prefix start",
            font=_font(17),
            fill=TEXT,
        )
        d.text((W - PAD, 53), _phase(c, s), font=_font(15), fill=TEXT, anchor="rt")
        _timeline(d, c, s)
        for i, name in enumerate(c["names"]):
            _draw_card(d, c, i, name, s, geometry[i])
        reference = (
            f"Dashed blue T = recorded rejoin target at {c['rejoin']}."
            if c["task"] == "pusht"
            else f"Blue ring = recorded rejoin target at {c['rejoin']}."
        )
        if c["task"] == "pusht":
            footer = "Circle = pusher   ·   T = block   ·   × = issued / proposed target"
        else:
            footer = "Disc = robot position"
        d.text(
            (PAD, 545),
            f"{reference}   {footer}.   Each map spans {span:.3g} {unit}.",
            font=_font(14),
            fill=TEXT,
        )
        d.text(
            (PAD, 568),
            f"The new H-command target starts at {c['K']}: {c['B']} optimized commands followed by {c['H'] - c['B']} recorded expert commands.",
            font=_font(14),
            fill=MUTED,
        )
        yield im


def _errors(c):
    j = c["K"] + c["B"]
    truth = c["poses"]["expert"][j]
    result = []
    for role, paths in [("Model forecast", c["poses"]), ("Simulator replay", c["replay"])]:
        for name in ("uncorrected", "optimized"):
            if name not in paths:
                continue
            value = (
                physical_errors(c["task"], truth, paths[name][j]) if j < len(paths[name]) else {}
            )
            result.append((role, name, value))
    return result


def _command_plot(c):
    unit = "px" if c["task"] == "pusht" else "m/s²"
    fig, axes = plt.subplots(1, 3, figsize=(12.96, 3.08), layout="constrained")
    specs = {
        "expert": dict(ls="-", lw=2.2),
        "proposal": dict(ls=(0, (3, 2)), lw=2),
        "uncorrected": dict(ls=(0, (5, 3)), lw=1.8),
        "optimized": dict(ls="-", lw=1.55),
    }
    markers = {"expert": "o", "proposal": "x", "uncorrected": "s", "optimized": "."}
    bounds = [0, c["K"], c["rejoin"], c["end"]]
    for i, ax in enumerate(axes[:2]):
        for name, u in c["commands"].items():
            x = np.arange(len(u))
            if name == "uncorrected":
                # Exact shared expert values after q. The command table records both.
                continue
            ax.step(
                np.r_[x, x[-1] + 1],
                np.r_[u[:, i], u[-1, i]],
                where="post",
                color=COLORS[name],
                label=c["names"][name],
                **specs[name],
            )
            ax.scatter(
                x[:: max(1, len(u) // 9)],
                u[:: max(1, len(u) // 9), i],
                color=COLORS[name],
                s=10,
                marker=markers[name],
                zorder=5,
                lw=0.6,
            )
        ax.set_title(f"{'XY'[i]} command", loc="left", fontsize=12, fontweight="bold")
        ax.set_ylabel(f"{'Pusher target' if c['task'] == 'pusht' else 'Acceleration'} ({unit})")
    ax = axes[2]
    key = "block_position" if c["task"] == "pusht" else "position"
    for role, paths in [("model", c["poses"]), ("replay", c["replay"])]:
        for name in ("uncorrected", "optimized"):
            if name not in paths:
                continue
            p = paths[name]
            err = physical_errors(c["task"], c["poses"]["expert"][: len(p)], p)[key]
            ax.plot(
                c["steps"][: len(p)],
                err,
                color=COLORS[name],
                ls="-" if role == "model" else "--",
                lw=1.7,
            )
            if c["K"] + c["B"] < len(p):
                ax.scatter(
                    c["rejoin"],
                    err[c["K"] + c["B"]],
                    s=23,
                    color=COLORS[name],
                    marker="o" if role == "model" else "x",
                    zorder=6,
                )
    ax.set_title("Deviation from the expert", loc="left", fontsize=12, fontweight="bold")
    ax.set_ylabel("Block position error (px)" if c["task"] == "pusht" else "Position error (m)")
    for ax in axes:
        for lo, hi, color in zip(bounds, bounds[1:], PHASE_COLORS):
            ax.axvspan(lo, hi, color=color, alpha=0.36, zorder=0)
        for tick in bounds[1:3]:
            ax.axvline(tick, color=MUTED, lw=0.85, ls=":")
        ax.set_xlim(bounds[0], bounds[-1])
        ax.set_xticks(sorted({*bounds, min(c["plan_length"], c["end"])}))
        ax.set_xlabel(
            "Command step from prefix start"
            if ax in axes[:2]
            else "Observation step from prefix start"
        )
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", lw=0.5, alpha=0.3)
    handles = [
        Line2D(
            [],
            [],
            color=COLORS[n],
            lw=2,
            ls="--" if n == "proposal" else "-",
            label=c["names"][n],
        )
        for n in c["names"]
    ]
    if c["replay"]:
        handles.append(Line2D([], [], ls="--", color=PHYS, label="Dashed errors = simulator"))
    fig.legend(
        handles=handles, loc="outside lower center", ncols=len(handles), frameon=False, fontsize=8.5
    )
    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=100)
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def _metrics_table(c):
    rows = []
    for role, name, values in _errors(c):
        metric_keys = (
            ("position", "block_position", "angle_degrees")
            if c["task"] == "pusht"
            else ("position", "velocity", "clearance_error")
        )
        rows.append([role, c["names"][name]] + [_number(values.get(k)) for k in metric_keys])
    if c["task"] == "pusht":
        headers = ["Evidence", "Continuation", "Pusher (px)", "Block (px)", "Wrapped angle (°)"]
    else:
        headers = ["Evidence", "Continuation", "Position (m)", "Velocity (m/s)", "Clearance (m)"]
    return headers, rows


def _save_media(r, c, directory):
    frames = []
    rejoin_im = None
    j0 = c["K"] + c["B"]
    for j, im in enumerate(_frames(r, c)):
        if j == j0:
            rejoin_im = im
        frames.append(im.convert("P", palette=Image.Palette.ADAPTIVE, colors=96))
    gif = directory / "comparison.gif"
    frames[0].save(
        gif,
        save_all=True,
        append_images=frames[1:],
        duration=max(10, 10 * round(100 * c["dt"])),
        disposal=1,
        loop=0,
        optimize=False,
    )
    chart = _command_plot(c)
    height = rejoin_im.height + chart.height + 94
    poster = Image.new("RGB", (W, height), PAPER)
    poster.paste(rejoin_im, (0, 0))
    # Native state at the intended join is the comparison pose even if optimization misses.
    d = ImageDraw.Draw(poster)
    d.text(
        (PAD, rejoin_im.height + 7),
        "Command streams and their resulting motion",
        font=_font(19),
        fill=TEXT,
    )
    d.text(
        (PAD, rejoin_im.height + 34),
        f"Prefix starts at step 0. Baseline resumes the unedited expert commands at {c['K']}. Optimized commands run from {c['K']} through {c['rejoin'] - 1}.",
        font=_font(14),
        fill=MUTED,
    )
    poster.paste(chart, (0, rejoin_im.height + 60))
    d.text(
        (PAD, height - 28),
        f"The original plan ends at step {c['plan_length']}. The replacement uses recorded expert commands through step {c['end'] - 1}.",
        font=_font(14),
        fill=MUTED,
    )
    plot = directory / "construction.png"
    poster.save(plot)
    return gif, plot


def _solver_plot(r, c, path):
    """Use the saved best candidates at each computational iteration at the same q."""
    solver = r["solver"]
    samples = solver.get("intermediate", [])
    if not samples:
        return None
    q, b = c["K"], c["B"]
    goal = c["poses"]["expert"][c["K"] + b]
    unit = "px" if c["task"] == "pusht" else "m"
    delta_unit = unit if c["task"] == "pusht" else "m/s²"
    expert = c["commands"]["expert"][c["K"] : c["K"] + b]
    saved = [
        (f"Iteration {s['iteration']}", np.asarray(s["actions"]), np.asarray(s["poses"]))
        for s in samples
    ]
    saved.append(
        ("Returned correction", c["target"][:b], c["poses"]["optimized"][c["K"] : c["K"] + b + 1])
    )
    palette = plt.colormaps["viridis"](np.linspace(0.12, 0.79, len(samples)))
    colors = list(palette) + [COLORS["optimized"]]
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 6.8), layout="constrained")
    fig.suptitle(
        f"{c['names']['proposal']} · optimization at relative step {q}",
        fontsize=17,
        fontweight="bold",
    )
    cost, track, dx, dy = axes.flat
    trace = solver["trace"]
    if trace:
        cost.plot([s["iteration"] for s in trace], [s["best_J"] for s in trace], color=TEXT, lw=1.7)
    for s, color in zip(samples, colors):
        cost.scatter(
            s["iteration"],
            s["objective"]["J"],
            s=40,
            color=color,
            zorder=5,
            edgecolors="white",
            lw=0.6,
        )
    cost.axhline(r["objectives"]["final"]["J"], ls=":", color=COLORS["optimized"], lw=1)
    cost.set_xlabel("Optimizer iteration")
    cost.set_ylabel("Normalized objective J")
    cost.set_title("Best objective so far", loc="left", fontsize=12, fontweight="bold")
    component = slice(2, 4) if c["task"] == "pusht" else slice(0, 2)
    ref = c["poses"]["expert"][c["K"] : c["K"] + b + 1, component]
    track.plot(*ref.T, color=COLORS["expert"], ls=":", lw=1.6)
    track.scatter(
        *goal[component],
        marker="*",
        s=120,
        color=COLORS["expert"],
        zorder=8,
        label="Expert rejoin target",
    )
    track.scatter(*saved[-1][2][0, component], marker="s", s=38, color=TEXT, zorder=8)
    artist_handles = [
        Line2D([], [], marker="*", lw=1, ls=":", color=COLORS["expert"], label="Expert reference")
    ]
    step = np.arange(q, q + b)
    for (label, action, pose), color in zip(saved, colors):
        delta = action - expert
        returned = label == "Returned correction"
        style = "--" if returned else "-"
        for ax, i in ((dx, 0), (dy, 1)):
            ax.step(
                np.r_[step, q + b],
                np.r_[delta[:, i], delta[-1, i]],
                where="post",
                lw=1.55,
                color=color,
                ls=style,
            )
        local = pose[: b + 1, component]
        track.plot(*local.T, color=color, ls=style, lw=1.55)
        track.scatter(*local[-1], s=23, marker="x", color=color)
        artist_handles.append(Line2D([], [], color=color, ls=style, lw=1.7, label=label))
    if c["task"] == "pusht":
        track.invert_yaxis()
    track.set_aspect("equal", adjustable="datalim")
    track.set_title(
        f"Predicted {'block' if c['task'] == 'pusht' else 'robot'} path to relative step {q + b}",
        loc="left",
        fontsize=12,
        fontweight="bold",
    )
    track.set_xlabel(f"x ({unit})")
    track.set_ylabel(f"y ({unit})")
    for ax, char in ((dx, "x"), (dy, "y")):
        ax.set_title(f"Change in {char} command", loc="left", fontsize=12, fontweight="bold")
        ax.set_xlabel("Candidate command step from prefix start")
        ax.set_ylabel(f"Candidate − expert ({delta_unit})")
        ax.axhline(0, color=MUTED, lw=1, ls=":")
        ax.set_xlim(q, q + b)
        ax.set_xticks(np.unique(np.round(np.linspace(q, q + b, min(b + 1, 5))).astype(int)))
    for ax in axes.flat:
        ax.grid(axis="both", alpha=0.24, lw=0.6)
        ax.spines[["top", "right"]].set_visible(False)
    fig.legend(
        handles=artist_handles,
        loc="outside lower center",
        frameon=False,
        ncols=min(5, len(artist_handles)),
    )
    fig.savefig(path, dpi=125)
    plt.close(fig)
    return path


def _case_html(r, c, directory, target_rows, solver_plot):
    q, join, end = c["K"], c["rejoin"], c["end"]
    h, b, k = c["H"], c["B"], c["K"]
    heads, rows = _metrics_table(c)
    checkpoint_details = escape(_checkpoint_label(r))
    modelhash = escape(_checkpoint(r))
    synthetic_method = (r.get("artificial_construction") or {}).get("method")
    source_html = ""
    if "proposal_chunk" in r["commands"]:
        policy = r["proposal_source"]
        native_k = int(policy["K"])
        source_html = (
            f"<p>The {c['source']} policy predicts {c['plan_length']} actions from the "
            f"recorded history and normally replans every {native_k} actions. "
            f"This example issues the first {k} actions of that one prediction. "
        )
        if c["source"] == "R":
            source_html += (
                f"The revision input is the unused suffix of R’s previous plan at "
                f"demonstration step {int(r['t']) - native_k}, generated at the recorded history. "
                if int(r["t"]) > 0
                else "The revision input is empty at the first decision. "
            )
        else:
            source_html += "W0 generates its plan from noise with an empty cache. "
        source_html += (
            f"Policy checkpoint at update {int(policy['checkpoint_update']):,}, "
            f"SHA-256 <code>{escape(str(policy['checkpoint_hash']))}</code>.</p>"
        )
    elif synthetic_method:
        source_html = (
            f"<p>The artificial chunk uses {escape(str(synthetic_method))}. Its requested amplitude "
            f"is {_number(r.get('amplitude'))} {'px' if c['task'] == 'pusht' else 'm/s²'} "
            f"with seed {escape(str(r.get('seed', 'unknown')))}.</p>"
        )
    header = f"{c['names']['proposal']} · H={h}, K={k}, B={b} · episode {r['episode_id']}"
    plan_caption = f"The original proposal ends at relative step {c['plan_length']}."
    if c["plan_length"] > end:
        plan_caption += f" The synchronized panels show it through step {end}. The full plan is in the numerical record."
    spare = c["H"] - c["B"]
    body = f"""<nav><a href="../index.html">All settings</a><a href="construction.png">Open figure</a><a href="comparison.gif">Open animation</a><a href="target.json">Download target</a><a href="record.json">Full numerical record</a></nav>
    <h1>{escape(header)}</h1><p>{escape(c["task"])} validation · {checkpoint_details}</p><p class="muted">World-model checkpoint SHA-256 <code>{modelhash}</code> · Prefix starts at original demonstration step {int(r["t"])}.</p>{source_html}
    <p>Relative step 0 is the recorded state at the start of the proposal. The first {k} commands take the model to the correction anchor at {q}. From that same predicted state, the unchanged comparator resumes the archived expert commands. The optimizer edits the first {b} commands of the replacement to target the recorded history at step {join}, then appends {spare} expert commands unchanged. The final observation is at {end}.</p>
    <figure><a href="construction.png"><img src="construction.png" alt="Native poses at the rejoin target, command streams and errors throughout the demonstration"></a><figcaption>All pose panels use the same native map scale. Each command acts on the next displayed observation. {plan_caption} The spatial target is the recorded expert pose at {join}.</figcaption></figure>
    <h2>Synchronized motion</h2><figure><a href="comparison.gif"><img src="comparison.gif" alt="Synchronized native-clock comparison of the expert, original proposal and two continuations"></a><figcaption>One frame per recorded observation, from relative step 0 through {end}, at {c["dt"]:.3g} seconds per frame.</figcaption></figure>
    <h2>Residual error at the rejoin target</h2><p>Distances below compare each state at {join} with the recorded expert state at the same native time. Angular differences use the shortest rotation.</p>{_table(heads, rows)}"""
    if solver_plot:
        body += f'<h2>Optimizer iterations at a fixed anchor</h2><figure><a href="{solver_plot.name}"><img src="{solver_plot.name}" alt="Best objective, candidate command edits and predicted trajectories at fixed correction anchor {q}"></a><figcaption>The solver restarts every candidate at the same model history at {q}. The square marks that initial predicted position. Each cross marks a candidate position at {join}. The star marks the recorded target position.</figcaption></figure>'
    objs = r["objectives"]
    body += f"<h2>What the optimizer minimized</h2><p>The terminal term compares histories at {join} in normalized coordinates. The follow-through term scores the next {int(r['follow_end_step']) - int(r['rejoin_step'])} steps under the same expert commands. G combines the terminal and follow-through terms. J adds the penalty for editing the recorded commands.</p>"
    body += _table(
        ["Candidate", "Terminal", "Follow-through", "Edit", "G", "J"],
        [
            [
                caption,
                *[_number(objs[which].get(v)) for v in ("terminal", "follow", "edit", "G", "J")],
            ]
            for caption, which in [("Unchanged", "initial"), ("Optimized", "final")]
        ],
    )
    body += f'<h2>Replacement target</h2><p>These are the {h} native commands starting at {q}. The command columns use {"absolute pusher targets in pixels" if c["task"] == "pusht" else "acceleration in metres per second squared"}. The complete floating-point values are in the <a href="target.json">target JSON</a>.</p>'
    body += _table(
        ["Relative step", "Segment", "Target x", "Target y", "Expert x", "Expert y", "Edit norm"],
        [
            [
                row["relative_command_step"],
                "Optimized" if row["segment"] == "optimized" else "Expert suffix",
                *[f"{v:.3f}" for v in [*row["command"], *row["expert"], row["native_edit_norm"]]],
            ]
            for row in target_rows
        ],
    )
    case = directory / "index.html"
    case.write_text(_document(header, body))
    return case


def write_corrective_examples(records, directory):
    """Write per-case GIF, PNG, complete source record, exact corrective target and a gallery.

    Records may be JSON files or dictionaries from build_visual_example, optionally
    enriched with physical_replay from replay_corrective_example. The renderer
    consumes only recorded numerical material and performs no inference or replay.
    """
    directory = Path(directory)
    directory.mkdir(exist_ok=True, parents=True)
    cases, sections = [], []
    seen = set()
    for source in records:
        r = read(source) if isinstance(source, (str, Path)) else source
        c = _prepare(r)
        slug = _identity(r)
        if slug in seen:
            raise ValueError(f"duplicate setting and episode: {slug}")
        seen.add(slug)
        out = directory / slug
        out.mkdir(exist_ok=True)
        record = write_json(out / "record.json", r)
        expert = c["commands"]["expert"][c["K"] :]
        target_rows = [
            dict(
                command_step=int(r["q"]) + i,
                demonstration_command_step=int(r["q"]) + i,
                relative_command_step=c["K"] + i,
                segment="optimized" if i < c["B"] else "expert_suffix",
                command=u,
                expert=x,
                native_edit_norm=float(np.linalg.norm(u - x)),
            )
            for i, (u, x) in enumerate(zip(c["target"], expert))
        ]
        target = write_json(
            out / "target.json",
            {
                "episode_id": r["episode_id"],
                "task": r["task"],
                "checkpoint_hash": _checkpoint(r),
                "proposal_source": r.get("proposal_source") or {"method": "artificial"},
                "relative_proposal_end_observation_step": c["plan_length"],
                "episode_prefix_start": int(r["t"]),
                "start": int(r["q"]),
                "rejoin_target_step": int(r["rejoin_step"]),
                "relative_anchor_step": c["K"],
                "relative_rejoin_target_step": c["rejoin"],
                "relative_end_observation_step": c["end"],
                "command_dt_seconds": c["dt"],
                "action_units": "px" if c["task"] == "pusht" else "m/s^2",
                "step_convention": {
                    "relative": "Zero-based native command steps from the start of the issued prefix.",
                    "demonstration": "Zero-based native command steps from the start of the recorded episode.",
                    "command_step": "Legacy alias for demonstration_command_step.",
                    "episode_prefix_start": "Demonstration step of relative step 0.",
                    "start": "Demonstration step of the first replacement command.",
                    "rejoin_target_step": "Demonstration step of the rejoin observation.",
                },
                "H": c["H"],
                "B": c["B"],
                "K": c["K"],
                "rows": target_rows,
            },
        )
        gif, plot = _save_media(r, c, out)
        solver_plot = _solver_plot(r, c, out / "optimizer.png")
        html = _case_html(r, c, out, target_rows, solver_plot)
        cases.append(
            dict(
                id=slug,
                html=html,
                gif=gif,
                plot=plot,
                record=record,
                target=target,
                solver_plot=solver_plot,
            )
        )
        key = "block_position" if c["task"] == "pusht" else "position"
        unit = "px" if c["task"] == "pusht" else "m"
        dist = {(role, name): v.get(key) for role, name, v in _errors(c)}
        head = f"{c['names']['proposal']} · H={c['H']} · K={c['K']} · B={c['B']}"
        solver_link = f'<a href="{slug}/optimizer.png">Solver iterations</a>' if solver_plot else ""
        physical = ""
        if c["replay"]:
            physical = f" Simulator replay gives {_number(dist.get(('Simulator replay', 'uncorrected')))} and {_number(dist.get(('Simulator replay', 'optimized')))} {unit}, respectively."
        sections.append(f"""<section><h2><a href="{slug}/index.html">{head}</a></h2>
          <p>Episode {r["episode_id"]} · prefix begins 0 · correction begins {c["K"]} · rejoin target {c["rejoin"]} · final observation {c["end"]}. At the target step, the {"block" if c["task"] == "pusht" else "robot"} position error is {_number(dist.get(("Model forecast", "uncorrected")))} {unit} under the unchanged continuation and {_number(dist.get(("Model forecast", "optimized")))} {unit} under the optimized correction.{physical}</p>
          <figure><a href="{slug}/index.html"><img loading="lazy" src="{slug}/construction.png" alt="Correction construction for {head}"></a></figure>
          <nav><a href="{slug}/index.html">Review case</a><a href="{slug}/comparison.gif">Play synchronized GIF</a><a href="{slug}/construction.png">Open figure</a>{solver_link}<a href="{slug}/target.json">Target commands</a><a href="{slug}/record.json">Full record</a></nav></section>""")
    if not cases:
        raise ValueError("at least one corrective example is required")
    title = "How the teacher builds a corrective target"
    intro = """<h1>How the teacher builds a corrective target</h1><p>Step 0 is the recorded state where the original chunk is proposed. The first K commands of that chunk take the world model to the correction anchor. Here the teacher constructs a new H-command target, optimizing B commands before copying the remaining expert commands. The panels compare the model forecast under that correction with the original plan and the unchanged expert continuation.</p><p>The rejoin target is a recorded state and history at a specified time. The residual errors show how closely the two continuations reach it. Simulator branches, where available, are independent physical checks under the same commands. These examples illustrate optimization on validation data.</p>"""
    page = directory / "index.html"
    page.write_text(_document(title, intro + "".join(sections)))
    return dict(html=page, cases=cases)
