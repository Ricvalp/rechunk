"""Report full validation trajectories from saved native-coordinate predictions."""

from __future__ import annotations

from collections import defaultdict
from functools import lru_cache
from html import escape
from pathlib import Path

import matplotlib
import numpy as np
from PIL import Image, ImageDraw, ImageFont

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

from rechunk.artifacts import write_json
from rechunk.evaluation.common import physical_errors

MODES = ("open_loop", "teacher_forced")
MODE_NAMES = {"open_loop": "Free-running", "teacher_forced": "One-step, observed history"}
NAMES = {
    "state-new": "State MLP · new",
    "state-pilot": "State MLP · pilot",
    "ensemble": "Ensemble",
    "lewm": "LeWM",
    "dino": "DINO",
    "persistence": "Persistence",
    "velocity": "Constant velocity",
}
METRICS = {
    "position": "Position",
    "block_position": "Block position",
    "angle_degrees": "Block orientation",
    "velocity": "Velocity",
    "clearance_error": "Obstacle clearance",
}
COLORS = ["#006999", "#d86a20", "#218673", "#9271b8", "#b8426b", "#78818b", "#866c27"]
MEASURED, PREDICTED = "#276887", "#c35321"


def _name(model):
    return NAMES.get(model, model)


def _units(task):
    if task == "pusht":
        return {"position": "px", "block_position": "px", "angle_degrees": "deg"}
    return {"position": "m", "velocity": "m/s", "clearance_error": "m"}


def _metric(metric, unit):
    title = "Pusher position" if metric == "position" and unit == "px" else METRICS[metric]
    return f"{title} ({'°' if unit == 'deg' else unit})"


def _mean(a):
    a = np.asarray(a, dtype=np.float64)
    a = a[np.isfinite(a)]
    return float(a.mean()) if len(a) else None


def _aggregate(first, second):
    first, second = np.asarray(first), np.asarray(second)
    paired = np.isfinite(first) & np.isfinite(second)
    row = {"eligible_episodes": len(first)}
    for name, data in zip(
        (*MODES, "paired_delta"), (first, second, first[paired] - second[paired])
    ):
        data = data[np.isfinite(data)]
        if name == "paired_delta":
            row["paired_n"] = len(data)
        else:
            row[f"{name}_n"] = len(data)
        if len(data):
            median, p90 = np.quantile(data, (0.5, 0.9))
            row.update(
                {f"{name}_mean": float(data.mean()), f"{name}_median": median, f"{name}_p90": p90}
            )
        else:
            row.update({f"{name}_{stat}": None for stat in ("mean", "median", "p90")})
    return row


def _outside(task, poses):
    if task == "pusht":
        # Coordinates of pusher and T-body origin, in the original 512 px arena.
        return ((poses[:, :4] < 0) | (poses[:, :4] > 512)).any(axis=1)
    return (np.abs(poses[:, :2]) + 0.035 > [1.5, 1.0]).any(axis=1)


def _validate(ds, episodes):
    rows = sorted(episodes, key=lambda e: e["episode_id"])
    ids = [int(e["episode_id"]) for e in rows]
    if not rows or ids != sorted(ds.split["validation"]):
        raise ValueError("supply each validation episode exactly once")
    names = list(rows[0]["models"])
    if not names:
        raise ValueError("supply at least one model")
    dim = 5 if ds.task == "pusht" else 4
    prepared = []
    for e in rows:
        eid = int(e["episode_id"])
        truth = np.asarray(e["truth"], dtype=np.float64)
        commands = np.asarray(e["commands"], dtype=np.float64)
        if (
            e["t"] != 0
            or truth.ndim != 2
            or truth.shape[1] != dim
            or len(truth) < 2
            or commands.shape != (len(truth) - 1, 2)
            or not np.isfinite(truth).all()
            or not np.isfinite(commands).all()
        ):
            raise ValueError(
                f"episode {eid} needs finite native poses and matched commands from t=0"
            )
        if "lengths" in ds.meta and len(truth) != ds.meta["lengths"][eid]:
            raise ValueError(f"episode {eid} ends before or after its native terminal observation")
        if set(e["models"]) != set(names):
            raise ValueError(f"episode {eid} has different models")
        models = {}
        for name in names:
            modes = {m: np.asarray(e["models"][name][m], dtype=np.float64) for m in MODES}
            if any(x.shape != truth[1:].shape for x in modes.values()):
                raise ValueError(f"episode {eid} model {name} needs one prediction per command")
            models[name] = modes
        prepared.append(dict(episode_id=eid, t=0, truth=truth, commands=commands, models=models))
    return prepared, names


def _measure(task, data, dt):
    units = _units(task)
    episode_rows, endpoint_rows, curves, status_rows, trajectory_means = [], [], [], [], []
    groups = defaultdict(list)
    for e in data:
        eid, truth = e["episode_id"], e["truth"][1:]
        for model, modes in e["models"].items():
            errors = {}
            for mode, path in modes.items():
                full = np.isfinite(path).all(axis=1)
                outside = _outside(task, path) & full
                first_missing = np.flatnonzero(~full)
                status_rows.append(
                    dict(
                        episode_id=eid,
                        model=model,
                        mode=mode,
                        horizon=len(path),
                        finite_poses=int(full.sum()),
                        finite_fraction=float(full.mean()),
                        first_nonfinite_horizon=int(first_missing[0] + 1)
                        if len(first_missing)
                        else None,
                        finite_endpoint=bool(full[-1]),
                        outside_workspace_poses=int(outside.sum()),
                        outside_workspace_endpoint=bool(outside[-1]) if full[-1] else None,
                    )
                )
                with np.errstate(invalid="ignore", over="ignore"):
                    errors[mode] = physical_errors(task, truth, path)
            for metric, unit in units.items():
                a, b = (errors[m][metric] for m in MODES)
                groups[model, metric].append((a, b))
                paired = np.isfinite(a) & np.isfinite(b)
                episode_rows.append(
                    dict(
                        episode_id=eid,
                        model=model,
                        metric=metric,
                        unit=unit,
                        horizon=len(a),
                        open_loop=a[-1],
                        teacher_forced=b[-1],
                        paired_delta=a[-1] - b[-1] if paired[-1] else None,
                        open_loop_trajectory_mean=_mean(a),
                        teacher_forced_trajectory_mean=_mean(b),
                        paired_trajectory_delta_mean=_mean(a[paired] - b[paired]),
                        paired_steps=int(paired.sum()),
                        open_loop_finite_steps=int(np.isfinite(a).sum()),
                        teacher_forced_finite_steps=int(np.isfinite(b).sum()),
                    )
                )
    for (model, metric), paths in groups.items():
        key = dict(model=model, metric=metric, unit=units[metric])
        endpoint_rows.append(
            {**key, **_aggregate(*np.asarray([(a[-1], b[-1]) for a, b in paths]).T)}
        )
        # Average within episode before averaging across episodes. For differences
        # use the intersection of finite native times within each episode.
        ep_means = np.asarray([[_mean(a), _mean(b)] for a, b in paths], dtype=np.float64)
        row = _aggregate(*ep_means.T)
        differences = []
        for a, b in paths:
            paired = np.isfinite(a) & np.isfinite(b)
            differences.append(_mean(a[paired] - b[paired]))
        differences = np.asarray(differences, dtype=np.float64)
        paired_stats = _aggregate(differences, np.zeros(len(differences)))
        row.update({k: v for k, v in paired_stats.items() if k.startswith("paired_")})
        trajectory_means.append({**key, **row})
        for h in range(1, max(len(a) for a, _ in paths) + 1):
            matched = np.asarray([(a[h - 1], b[h - 1]) for a, b in paths if h <= len(a)])
            curves.append({**key, "horizon": h, "seconds": dt * h, **_aggregate(*matched.T)})
    return episode_rows, endpoint_rows, curves, status_rows, trajectory_means


def _scale(axis, metric, values, *, horizontal=False):
    finite = np.asarray([v for v in values if v is not None and np.isfinite(v)])
    linthresh = {"px": 1, "deg": 1, "m": 0.01, "m/s": 0.01}[metric]
    setter = axis.set_xscale if horizontal else axis.set_yscale
    if len(finite) and finite.max() > 100 * linthresh:
        setter("symlog", linthresh=linthresh)
        return f"linear to {linthresh:g}, then logarithmic"
    return ""


def _plots(curves, episode_rows, units, names, directory):
    by_curve = defaultdict(list)
    for row in curves:
        by_curve[row["model"], row["metric"]].append(row)
    colors = {m: COLORS[i % len(COLORS)] for i, m in enumerate(names)}
    fig, axes = plt.subplots(
        len(units) + 1,
        2,
        figsize=(13, 2.65 * len(units) + 3.35),
        sharex=True,
        squeeze=False,
        height_ratios=[1] * len(units) + [0.52],
        layout="constrained",
    )
    fig.suptitle("Forecast error through the entire episode", fontsize=16, fontweight="bold")
    for j, mode in enumerate(MODES):
        axes[0, j].set_title(MODE_NAMES[mode], loc="left", fontweight="bold")
        for i, (metric, unit) in enumerate(units.items()):
            ax = axes[i, j]
            for model in names:
                series = by_curve[model, metric]
                ax.plot(
                    [r["horizon"] for r in series],
                    [r[mode + "_mean"] for r in series],
                    color=colors[model],
                    linewidth=1.5,
                    label=_name(model),
                )
            both = [r[m + "_mean"] for r in curves if r["metric"] == metric for m in MODES]
            note = _scale(ax, unit, both)
            finite = [v for v in both if v is not None and np.isfinite(v)]
            ax.set_ylim(0, max(max(finite, default=0) * 1.08, 1e-9))
            ax.set_ylabel(_metric(metric, unit))
            if note:
                ax.text(
                    0.01,
                    0.97,
                    note,
                    ha="left",
                    va="top",
                    transform=ax.transAxes,
                    fontsize=7.5,
                    color="#535e63",
                    bbox=dict(facecolor="white", alpha=0.8, edgecolor="none", pad=1),
                )
        count = axes[-1, j]
        # Show the lower envelope of the finite-metric counts for each model,
        # plus the physical number of episodes that actually reach each lead.
        for model in names:
            series = [by_curve[model, met] for met in units]
            h = [r["horizon"] for r in series[0]]
            count.step(
                h,
                np.min([[r[mode + "_n"] for r in s] for s in series], axis=0),
                where="mid",
                color=colors[model],
                lw=1,
            )
        count.step(
            h,
            [r["eligible_episodes"] for r in series[0]],
            where="mid",
            color="#25272a",
            lw=1.8,
            ls="--",
        )
        count.set_ylabel("Episodes")
        count.set_ylim(bottom=0)
        count.yaxis.set_major_locator(MaxNLocator(integer=True, nbins=3))
        count.set_xlabel("Native commands since the initial observation")
    handles = [Line2D([], [], color=colors[m], label=_name(m)) for m in names]
    handles.append(Line2D([], [], color="#25272a", ls="--", label="Eligible episodes"))
    fig.legend(
        handles=handles, loc="outside lower center", ncols=min(4, len(handles)), frameon=False
    )
    for ax in axes.flat:
        ax.grid(axis="y", lw=0.6, alpha=0.3)
        ax.spines[["top", "right"]].set_visible(False)
    plot = directory / "forecast-errors.png"
    fig.savefig(plot, dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(
        1,
        len(units),
        figsize=(5 * len(units), 2.2 + 0.64 * len(names)),
        squeeze=False,
        layout="constrained",
    )
    fig.suptitle(
        "Paired endpoint errors at each episode’s final native step", fontsize=15, fontweight="bold"
    )
    for ax, (metric, unit) in zip(axes.flat, units.items()):
        all_values = []
        for y, model in enumerate(names):
            items = [r for r in episode_rows if r["model"] == model and r["metric"] == metric]
            for offset, r in zip(np.linspace(-0.26, 0.26, len(items)), items):
                p, q = r["open_loop"], r["teacher_forced"]
                yy = y + offset
                if np.isfinite(p) and np.isfinite(q):
                    ax.plot([q, p], [yy, yy], color="#c2c7c8", linewidth=0.9, zorder=1)
                for x, marker, color in [(q, "|", MEASURED), (p, "o", PREDICTED)]:
                    if np.isfinite(x):
                        ax.scatter(
                            x,
                            yy,
                            marker=marker,
                            color=color,
                            s=15 if marker == "o" else 60,
                            linewidth=0.9,
                            zorder=2,
                        )
                        all_values.append(x)
        note = _scale(ax, unit, all_values, horizontal=True)
        ax.set_xlabel(_metric(metric, unit) + ("\n" + note if note else ""))
        ax.set_xlim(left=0)
        ax.set_yticks(range(len(names)), [_name(m) for m in names])
        ax.set_ylim(len(names) - 0.6, -0.6)
        ax.spines[["right", "top"]].set_visible(False)
        ax.grid(axis="x", lw=0.6, alpha=0.3)
    handles = [
        Line2D([], [], color=PREDICTED, marker="o", ls="", label="Free-running"),
        Line2D(
            [],
            [],
            color=MEASURED,
            marker="|",
            ls="",
            markersize=10,
            label="One-step, observed history",
        ),
    ]
    fig.legend(handles=handles, loc="outside lower center", ncols=2, frameon=False)
    endpoint_plot = directory / "paired-endpoints.png"
    fig.savefig(endpoint_plot, dpi=150)
    plt.close(fig)
    return plot, endpoint_plot


# Draw into an indexed palette directly: every frame has the same color mapping.
PALETTE = [
    "f5f7f6",
    "ffffff",
    "183343",
    "47606e",
    "bac8cc",
    "276887",
    "c35321",
    "a6c5d5",
    "edbd9e",
    "dce8e1",
    "769a86",
    "954513",
    "e2e8ea",
    "192e3d",
]
(
    BG,
    WHITE,
    INK,
    MUTED,
    EDGE,
    BLUE,
    ORANGE,
    PALE_BLUE,
    PALE_ORANGE,
    GOAL,
    GOAL_EDGE,
    WARNING,
    GRAY,
    DARK,
) = range(len(PALETTE))
CARD_W, CARD_H = 248, 252
BLOCK_OUTLINE = np.asarray(
    [[-60, 0], [60, 0], [60, 30], [15, 30], [15, 120], [-15, 120], [-15, 30], [-60, 30], [-60, 0]],
    dtype=float,
)


@lru_cache(maxsize=10)
def _font(size):
    try:
        return ImageFont.truetype("DejaVuSans.ttf", size)
    except OSError:
        return ImageFont.load_default(size=size)


def _block_vertices(pose):
    with np.errstate(invalid="ignore"):
        theta = pose[:, 4, None]
        c, s = np.cos(theta), np.sin(theta)
        x, y = BLOCK_OUTLINE.T
        return np.stack(
            [c * x - s * y + pose[:, 2, None], s * x + c * y + pose[:, 3, None]], axis=-1
        )


def _canvas(size):
    im = Image.new("P", size, BG)
    palette = [b for color in PALETTE for b in bytes.fromhex(color)]
    im.putpalette(palette + [0] * (768 - len(palette)))
    return im


def _xy_segments(points):
    """Pixel paths with explicit gaps. Avoid joining segments across missing data."""
    segments = []
    current = []
    for i, point in enumerate(points):
        if np.isfinite(point).all():
            current.append(tuple(map(float, point)))
        elif current:
            segments.append((i - len(current), current))
            current = []
    if current:
        segments.append((len(points) - len(current), current))
    return segments


def _draw_trail(draw, segments, lead, color):
    for start, points in segments:
        stop = lead - start + 1
        if stop > 1:
            draw.line(points[:stop], fill=color, width=1)


def _card(task, title, truth, forecast, origin, workspace):
    ox, oy = origin
    corners = np.asarray(workspace)
    paths = [truth] if forecast is None else [truth, forecast]
    shapes = [_block_vertices(p) if task == "pusht" else None for p in paths]
    fit = [corners]
    for path, vertices in zip(paths, shapes):
        fit.append(path[:, :2])
        if vertices is not None:
            fit.append(path[:, 2:4])
            fit.append(vertices.reshape(-1, 2))
    coords = np.concatenate(fit)
    coords = coords[np.isfinite(coords).all(axis=1)]
    lo, hi = coords.min(0), coords.max(0)
    span = float(np.max(hi - lo)) * 1.06
    center = lo + (hi - lo) / 2
    side = 166
    direction = np.array([1, 1 if task == "pusht" else -1])

    def xy(points):
        # Normalizing before multiplying by pixels avoids overflow for long diverging forecasts.
        return (np.asarray(points) - center) / span * side * direction + np.array(
            [ox + CARD_W / 2, oy + 110]
        )

    def box(a, b):
        pts = xy([a, b])
        return (*pts.min(0), *pts.max(0))

    unit = "px" if task == "pusht" else "m"

    def decorate(draw):
        draw.rounded_rectangle(
            (ox + 2, oy + 2, ox + CARD_W - 3, oy + CARD_H - 2), radius=5, fill=WHITE, outline=EDGE
        )
        draw.text((ox + 10, oy + 4), title, fill=INK, font=_font(15))
        draw.rectangle(box(*workspace), outline=EDGE, width=1)
        if task == "pusht":
            goal = _block_vertices(np.array([[0, 0, 256, 256, np.pi / 4]]))[0]
            draw.polygon([tuple(p) for p in xy(goal)], fill=GOAL, outline=GOAL_EDGE)
        else:
            draw.ellipse(box([-0.25, -0.25], [0.25, 0.25]), fill=GRAY)
            draw.ellipse(box([1.02, -0.08], [1.18, 0.08]), outline=GOAL_EDGE)
        draw.text((ox + 10, oy + 190), f"View spans {span:.3g} {unit}", fill=MUTED, font=_font(12))

    layers = []
    for p, vertices in zip(paths, shapes):
        points = xy(p[:, :2])
        layer = dict(points=points, agent=_xy_segments(points))
        if vertices is not None:
            layer["block"] = _xy_segments(xy(p[:, 2:4]))
            layer["vertices"] = xy(vertices)
        layers.append(layer)
    errors = {} if forecast is None else physical_errors(task, truth, forecast)
    outside = None if forecast is None else _outside(task, forecast)

    def draw_at(draw, lead):
        for i, layer in enumerate(layers):
            color, pale = (BLUE, PALE_BLUE) if i == 0 else (ORANGE, PALE_ORANGE)
            _draw_trail(draw, layer["agent"], lead, pale)
            if "block" in layer:
                _draw_trail(draw, layer["block"], lead, color)
                verts = layer["vertices"][lead]
                if np.isfinite(verts).all():
                    draw.line([tuple(pt) for pt in verts], fill=color, width=2)
            pt = layer["points"][lead]
            if np.isfinite(pt).all():
                x, y = pt
                draw.ellipse(
                    (x - 3, y - 3, x + 3, y + 3),
                    outline=color,
                    width=2,
                    fill=BLUE if i == 0 else None,
                )
        if forecast is None:
            line1 = "Native recorded observation"
            line2 = (
                "Pusher circle · body outline"
                if task == "pusht"
                else "Position in the toy workspace"
            )
        elif not np.isfinite(forecast[lead]).all():
            line1 = "Nonfinite forecast"
            line2 = "Only finite coordinates are shown"
        elif lead == 0:
            line1 = "Shared initial observation"
            line2 = "Free-running from the next command"
        else:
            if task == "pusht":
                line1 = f"Pusher {errors['position'][lead]:.3g} px · block {errors['block_position'][lead]:.3g} px"
                line2 = f"Angle {errors['angle_degrees'][lead]:.3g}°"
            else:
                line1 = f"Position error {errors['position'][lead]:.3g} m"
                line2 = f"Velocity error {errors['velocity'][lead]:.3g} m/s"
            if outside[lead]:
                line2 += " · outside workspace"
        draw.text((ox + 10, oy + 207), line1, font=_font(13), fill=INK)
        draw.text(
            (ox + 10, oy + 226),
            line2,
            font=_font(12),
            fill=WARNING
            if forecast is not None and (outside[lead] or not np.isfinite(forecast[lead]).all())
            else MUTED,
        )

    return decorate, draw_at


def _gif(task, episode, dt, path):
    truth, models = episode["truth"], episode["models"]
    count = len(models) + 1
    cols = min(4, count)
    rows = (count + cols - 1) // cols
    base = _canvas((max(734, CARD_W * cols + 12), 72 + rows * CARD_H + 10))
    d = ImageDraw.Draw(base)
    d.rectangle((0, 0, base.width, 38), fill=DARK)
    d.text((11, 45), "Measured motion", fill=BLUE, font=_font(14))
    d.text((151, 45), "Free-running prediction", fill=ORANGE, font=_font(14))
    d.text(
        (342, 45), "Fixed scale per panel fits the entire finite path", fill=MUTED, font=_font(13)
    )
    workspace = ([0, 0], [512, 512]) if task == "pusht" else ([-1.5, -1], [1.5, 1])
    cards = []
    series = [("Recorded demonstration", None)] + [
        (_name(n), np.vstack([truth[:1], m["open_loop"]])) for n, m in models.items()
    ]
    for i, (title, forecast) in enumerate(series):
        origin = ((base.width - cols * CARD_W) // 2 + i % cols * CARD_W, 72 + i // cols * CARD_H)
        with np.errstate(invalid="ignore", over="ignore"):
            decorate, draw_at = _card(task, title, truth, forecast, origin, workspace)
        decorate(d)
        cards.append(draw_at)
    frames = []
    for lead in range(len(truth)):
        im = base.copy()
        d = ImageDraw.Draw(im)
        d.text(
            (12, 8),
            f"{task}  /  validation episode {episode['episode_id']}     •     command {lead} of {len(truth) - 1}     •     {lead * dt:.2f} s",
            fill=WHITE,
            font=_font(17),
        )
        for draw_at in cards:
            draw_at(d, lead)
        frames.append(im)
    frames[0].save(
        path,
        save_all=True,
        append_images=frames[1:],
        duration=max(10, 10 * round(100 * dt)),
        optimize=False,
        disposal=1,
        loop=0,
    )
    return path


CSS = """body{margin:0;background:#f5f7f6;color:#183343;font:16px/1.5 system-ui,sans-serif}main{max-width:1080px;margin:auto;background:white;padding:42px clamp(18px,4vw,55px)}h1{font-size:clamp(1.8rem,4vw,2.9rem);line-height:1.1}h2{margin-top:2.1rem}p{max-width:87ch}a{color:#12618b}img{width:100%;height:auto}table{border-collapse:collapse;font-size:.92rem;font-variant-numeric:tabular-nums}th,td{text-align:right;border-bottom:1px solid #d8e2e3;padding:.38rem .65rem}th:first-child,td:first-child{text-align:left}thead{background:#edf2f2}figure{margin:1.3rem 0}figcaption,.muted{font-size:.9rem;color:#475d68}section{overflow-x:auto}nav{display:flex;flex-wrap:wrap;gap:1.1rem}code{font-size:.85em}"""


def _document(title, body):
    return f'<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{escape(title)}</title><style>{CSS}</style></head><body><main>{body}</main></body></html>'


def _fmt(v):
    return f"{v:.3g}" if v is not None and np.isfinite(v) else "—"


def _table(headers, rows):
    thead = "".join(f'<th scope="col">{s}</th>' for s in headers)
    tbody = "".join("<tr>" + "".join(f"<td>{s}</td>" for s in row) + "</tr>" for row in rows)
    return (
        f"<section><table><thead><tr>{thead}</tr></thead><tbody>{tbody}</tbody></table></section>"
    )


def _pages(data, ds, directory, summary, episode_rows):
    task = escape(ds.task)
    status = summary["model_status"]
    status_map = {(r["episode_id"], r["model"], r["mode"]): r for r in status}
    intro = f"<h1>Full-episode forecast errors</h1><p>{task} · {len(data)} validation episodes · {sum(len(e['commands']) for e in data):,} measured transitions · {summary['native_dt']:.3g} s per native command.</p>"
    intro += "<p>Each free-running forecast starts at the first observation and follows the recorded commands to the final observed state. One-step forecasts use the observed history at each command. Both use the same target poses. Position errors are Euclidean distances. Block orientation uses the absolute shortest angular distance.</p>"
    method_notes = []
    if "ensemble" in summary["models"]:
        method_notes.append("The ensemble point forecast uses its validation-selected member.")
    if {"lewm", "dino"}.intersection(summary["models"]):
        method_notes.append(
            "Visual-model trajectories show native poses decoded from their predicted representations."
        )
    methods_html = '<p class="muted">' + " ".join(method_notes) + "</p>" if method_notes else ""
    intro += methods_html
    intro += '<nav><a href="#endpoints">Final steps</a><a href="#episodes">Episode GIFs</a><a href="summary.json">Summary data</a><a href="curves.json">Horizon data</a><a href="episodes.json">Episode metrics</a></nav>'
    intro += '<h2>Error by forecast horizon</h2><figure><a href="forecast-errors.png"><img src="forecast-errors.png" alt="Mean physical error and contributor counts by native command"></a><figcaption>Each mean gives one vote to every eligible episode with a finite value for that metric. Longer horizons have fewer eligible episodes. The bottom panels show eligible episodes (dashed) and the smallest finite contributor count across metrics for each model (colored). Counts for every metric and paired differences are in the horizon data.</figcaption></figure>'
    intro += '<h2 id="endpoints">Errors at the final observed step</h2><figure><a href="paired-endpoints.png"><img src="paired-endpoints.png" alt="Endpoint error for each episode, model and prediction mode"></a><figcaption>Each segment joins two measurements on the same episode. A lone marker indicates a single finite endpoint. The table gives the means and number of finite observations per mode. The final column averages free-running minus one-step differences on paired finite episodes.</figcaption></figure>'
    intro += _table(
        [
            "Model",
            "Metric",
            "Free-running",
            "Finite / eligible",
            "One-step",
            "Finite / eligible",
            "Paired count",
            "Mean difference",
        ],
        [
            [
                escape(_name(r["model"])),
                _metric(r["metric"], r["unit"]),
                _fmt(r["open_loop_mean"]),
                f"{r['open_loop_n']} / {r['eligible_episodes']}",
                _fmt(r["teacher_forced_mean"]),
                f"{r['teacher_forced_n']} / {r['eligible_episodes']}",
                r["paired_n"],
                _fmt(r["paired_delta_mean"]),
            ]
            for r in summary["endpoints"]
        ],
    )
    intro += "<h2>Forecast coverage</h2><p>Finite-pose counts require every native coordinate. Metric-specific counts above require only the coordinates used by that metric. An outside-workspace count includes finite poses where a pusher or block origin leaves the 512 px arena in Push-T, or the robot crosses the toy workspace boundary. Those poses remain in all error estimates.</p>"
    coverage = []
    for model in data[0]["models"]:
        for mode in MODES:
            s = [r for r in status if r["model"] == model and r["mode"] == mode]
            total = sum(r["horizon"] for r in s)
            nonfinite = [str(r["episode_id"]) for r in s if not r["finite_endpoint"]]
            coverage.append(
                [
                    escape(_name(model)),
                    MODE_NAMES[mode],
                    f"{sum(r['finite_poses'] for r in s):,} / {total:,}",
                    f"{sum(r['finite_endpoint'] for r in s)} / {len(s)}",
                    ", ".join(nonfinite) or "—",
                    f"{sum(r['outside_workspace_poses'] for r in s):,}",
                ]
            )
    intro += _table(
        [
            "Model",
            "Mode",
            "Finite poses / steps",
            "Finite endpoints",
            "Nonfinite endpoint IDs",
            "Outside poses",
        ],
        coverage,
    )
    intro += '<h2 id="episodes">Validation episodes</h2><p>Each replay includes the initial observation and every measured successor. Each panel uses a fixed spatial range fitted to its complete finite path. Its caption gives the width of the view in native units. The arena boundary remains visible as a rectangle.</p>'
    links = []
    for e in data:
        eid = e["episode_id"]
        slug = f"episode-{eid}"
        n = len(e["commands"])
        links.append(
            [
                f'<a href="episodes/{slug}.html">Episode {eid}</a>',
                n,
                f"{summary['native_dt'] * n:.1f}",
                f'<a href="episodes/{slug}.gif">Full GIF</a>',
                f'<a href="episodes/{slug}.json">Native arrays</a>',
            ]
        )
        body = f'<nav><a href="../index.html#episodes">All validation episodes</a><a href="{slug}.gif">Open GIF</a><a href="{slug}.json">Native arrays</a></nav><h1>Validation episode {eid}</h1><p>{task} · {n} commands · {summary["native_dt"] * n:.1f} seconds from the first observation to the final measured state.</p><figure><img src="{slug}.gif" alt="Recorded and free-running native trajectories for episode {eid}"><figcaption>Blue marks the recording. Orange marks the free-running model under the same commands. Each panel fits the full path at its labeled scale. Nonfinite coordinates, when present, leave gaps.</figcaption></figure><h2>Final-step errors</h2>'
        body += methods_html
        body += _table(
            ["Model", "Metric", "Free-running", "One-step", "Paired difference"],
            [
                [
                    escape(_name(r["model"])),
                    _metric(r["metric"], r["unit"]),
                    _fmt(r["open_loop"]),
                    _fmt(r["teacher_forced"]),
                    _fmt(r["paired_delta"]),
                ]
                for r in episode_rows
                if r["episode_id"] == eid
            ],
        )
        body += "<h2>Per-model coverage</h2>"
        body += _table(
            ["Model", "Mode", "Finite steps", "First nonfinite step", "Outside steps"],
            [
                [
                    escape(_name(m)),
                    MODE_NAMES[mode],
                    f"{r['finite_poses']} / {n}",
                    r["first_nonfinite_horizon"] or "—",
                    r["outside_workspace_poses"],
                ]
                for m in e["models"]
                for mode in MODES
                for r in [status_map[eid, m, mode]]
            ],
        )
        (directory / "episodes" / f"{slug}.html").write_text(
            _document(f"Validation episode {eid}", body)
        )
    intro += _table(["Episode", "Commands", "Seconds", "Animation", "Record"], links)
    path = directory / "index.html"
    path.write_text(_document(f"{task} full-episode validation forecasts", intro))
    return path


def write_trajectory_report(ds, episodes, out_dir):
    """Render predictions from every validation episode; receives no live models.

    Native truth is [H+1,D], commands [H,2] and each model supplies open_loop and
    teacher_forced [H,D] from t=0. Returns paths to the report, plots, JSON
    summary/tables and a mapping from integer episode IDs to complete native-time GIFs.
    """
    directory = Path(out_dir)
    raw = directory / "episodes"
    raw.mkdir(parents=True, exist_ok=True)
    data, names = _validate(ds, episodes)
    dt = float(ds.meta["command_dt"])
    units = _units(ds.task)
    episode_rows, endpoints, curves, status, trajectory_means = _measure(ds.task, data, dt)
    lineage = {key: getattr(ds, key) for key in ("dataset_hash", "split_hash", "norm_hash")}
    summary = dict(
        task=ds.task,
        split="validation",
        episodes=len(data),
        native_dt=dt,
        units=units,
        **lineage,
        models=names,
        endpoints=endpoints,
        model_status=status,
        trajectory_means=trajectory_means,
        endpoint_definition="one terminal measured step per episode",
        paired_difference="open_loop minus teacher_forced, matched within episode",
        nonfinite="null; metric-specific finite denominators and complete-pose status are reported",
    )
    paths = dict(
        summary=write_json(directory / "summary.json", summary),
        curves=write_json(directory / "curves.json", curves),
        episodes=write_json(directory / "episodes.json", episode_rows),
    )
    gifs = {}
    for e in data:
        eid = e["episode_id"]
        path = raw / f"episode-{eid}.json"
        write_json(
            path,
            {
                **e,
                "task": ds.task,
                "split": "validation",
                "native_dt": dt,
                **lineage,
                "times": list(range(len(e["truth"]))),
                "state_unit": "native; Push-T angle in radians",
            },
        )
        gifs[eid] = _gif(ds.task, e, dt, path.with_suffix(".gif"))
    paths["plot"], paths["endpoint_plot"] = _plots(curves, episode_rows, units, names, directory)
    paths["html"] = _pages(data, ds, directory, summary, episode_rows)
    return {**paths, "gifs": gifs}
