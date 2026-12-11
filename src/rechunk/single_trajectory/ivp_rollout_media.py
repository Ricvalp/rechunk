"""Render corrected Push-T execution from recorded, independently reset physics branches."""

from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from rechunk.artifacts import file_hash, read, write_json
from rechunk.reporting.trajectory_forecasts import _block_vertices
from rechunk.visualization.media import movie

from .wm_evaluation import native_errors

FPS = 10
W, HEIGHT, ARENA = 1200, 734, 348
ARENA_SCALE = ARENA / 512.0
PAPER, INK, SOFT = "#f7f8f6", "#192f37", "#4d6168"
COLORS = ("#485665", "#a55624", "#147d73")
BLOCK, PUSHER, GOAL, COMMAND = "#7a8a99", "#196993", "#e0f0da", "#aa3b63"
DISPLAY_NAMES = {"local": "Kinematic WM", "dino": "DINO-WM"}
GOAL_SHAPE = _block_vertices(np.array([[0, 0, 256, 256, np.pi / 4]]))[0]


@lru_cache(maxsize=24)
def _font(size, bold=False):
    return ImageFont.truetype("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf", size)


def _put(d, x, y, value, size=17, color=INK, bold=False, anchor="lt"):
    d.text((x, y), str(value), font=_font(size, bold), fill=color, anchor=anchor)


def _phase(n, k, b, h):
    if n == 0:
        return "Start of prefix"
    if n < k:
        return f"Prefix  ·  {n}/{k} issued"
    if n == k:
        return "End of prefix  ·  correction starts here"
    if n == k + b:
        return f"Rejoin time  ·  after all {b} corrective commands"
    if n < k + b:
        return f"Executing correction  ·  {n - k}/{b} issued"
    if n == k + h:
        return "End of expert tail"
    return f"Expert tail  ·  {n - k - b}/{h - b} issued"


def _number(x):
    return "<0.001" if 0 < x < 0.001 else f"{x:.3f}"


def _disk(draw, at, radius, fill, outline=None, width=1):
    x, y = at
    draw.ellipse(
        (x - radius, y - radius, x + radius, y + radius),
        fill=fill,
        outline=outline,
        width=width,
    )


def _vertices(points, origin):
    return [tuple(xy) for xy in np.asarray(points) * ARENA_SCALE + origin]


def _frame(run, model, records, n):
    k, b, h = run["K"], run["B"], run["H"]
    tick = run["t"] + n
    im = Image.new("RGB", (W, HEIGHT), PAPER)
    d = ImageDraw.Draw(im)
    _put(
        d,
        24,
        17,
        f"Executing the {DISPLAY_NAMES.get(model, model)} correction in Push-T",
        30,
        bold=True,
    )
    _put(
        d,
        24,
        60,
        f"Episode {run['episode']:03d}   ·   Physical simulator replay   ·   K = {k} prefix   /   B = {b} correction   /   H = {h} continuation",
        17,
        SOFT,
    )
    _put(d, 24, 98, _phase(n, k, b, h), 21, bold=True)
    _put(d, W - 24, 101, f"Step {n} of {k + h}   ·   {n / FPS:.1f} s", 18, anchor="rt")
    bar_left, bar_right = 24, W - 24

    def bar_x(step):
        return bar_left + int((bar_right - bar_left) * step / (k + h))

    for start, end, color in [
        (0, k, "#c7b2a1"),
        (k, k + b, "#73b5ab"),
        (k + b, k + h, "#bdcbd3"),
    ]:
        if end > start:
            d.rectangle((bar_x(start), 136, bar_x(end) - 1, 142), fill=color)
    _disk(d, (bar_x(n), 139), 5, INK)

    titles = ["Expert replay", "Unchanged continuation", "Corrected continuation"]
    captions = [
        "Expert prefix + expert commands",
        "Altered prefix + expert commands",
        "Altered prefix + U(1) + expert tail",
    ]
    names = ("expert", "unchanged", model)
    ref = records["expert"]["obs"]
    for i, name in enumerate(names):
        x0 = 24 + 392 * i
        color = COLORS[i]
        _put(d, x0, 163, titles[i], 21, color, bold=True)
        _put(d, x0, 195, captions[i], 16, SOFT)
        origin = (x0 + 12, 226)
        ox, oy = origin
        d.rectangle(
            (ox, oy, ox + ARENA, oy + ARENA), fill="#ffffff", outline="#c1ccce", width=1
        )
        d.rectangle(
            (
                ox + 5 * ARENA_SCALE,
                oy + 5 * ARENA_SCALE,
                ox + 506 * ARENA_SCALE,
                oy + 506 * ARENA_SCALE,
            ),
            outline="#d9dfe0",
            width=2,
        )

        goal = _vertices(GOAL_SHAPE, origin)
        d.polygon(goal, fill=GOAL)
        d.line(goal, fill="#94ac87", width=1)
        branch = records[name]
        if tick > branch["last_tick"]:
            _put(
                d,
                ox + ARENA / 2,
                oy + ARENA / 2,
                "Branch terminated",
                20,
                SOFT,
                True,
                "mm",
            )
            continue
        pose = branch["obs"][tick]
        shape = _vertices(_block_vertices(pose[None, :])[0], origin)
        d.polygon(shape, fill=BLOCK)
        d.line(shape, fill="#526575", width=2)
        trail = _vertices(branch["obs"][run["t"] : tick + 1, :2], origin)
        if n > 0:
            d.line(trail, fill="#72a9bd", width=3)
        _disk(d, trail[-1], 15 * ARENA_SCALE, PUSHER, outline="#144a67", width=2)

        if n > 0:
            # Frame n shows the pose AFTER action n-1 (the cross). Never show action n.
            previous = branch["actions"][tick - 1]
            cx, cy = _vertices(previous[None, :], origin)[0]
            d.line((cx - 6, cy, cx + 6, cy), fill=COMMAND, width=2)
            d.line((cx, cy - 6, cx, cy + 6), fill=COMMAND, width=2)

        if name == "expert":
            _put(d, x0, 596, "Reference pose at this step", 16, color, bold=True)
        elif tick < len(ref):
            pusher, block, angle = native_errors(pose, ref[tick])
            _put(
                d,
                x0,
                596,
                f"T error  {_number(block)} px     Angle error  {_number(angle)}°",
                16,
                color,
                bold=True,
            )
            _put(d, x0, 627, f"Pusher error  {_number(pusher)} px", 16)
        else:
            _put(d, x0, 596, "Expert branch ended earlier", 16, SOFT)
        if tick > run["t"] and tick <= len(records["expert"]["actions"]):
            edit = np.linalg.norm(
                branch["actions"][tick - 1] - records["expert"]["actions"][tick - 1]
            )
            _put(d, x0, 654, f"Last command edit  {_number(edit)} px", 16)
    d.line((24, 687, W - 24, 687), fill="#cad3d4")
    _put(
        d,
        24,
        706,
        "Gray T = block     Green T = fixed goal     Blue disk & trail = pusher     Pink + = last command     Errors are relative to the expert at the same step.",
        15,
        SOFT,
    )
    return im


def _check_archive(run, audit):
    t, k, b, h = (run[key] for key in ("t", "K", "B", "H"))
    if (t, k, b, h, run["episode"], run["q"]) != (
        audit["anchor"],
        audit["k"],
        audit["b"],
        audit["horizon"],
        audit["episode_id"],
        t + k,
    ) or audit["ticks"] != {"query": t + k, "rejoin": t + k + b, "tail": t + k + h}:
        raise ValueError("Solver and physical replay have inconsistent episode clocks")
    if (
        k <= 0
        or t < 0
        or not 1 <= b <= h
        or audit["reset_seed"] != run["canonical_original"]
    ):
        raise ValueError("Invalid physical replay interval or reset seed")
    records = {}
    continuation = np.asarray(run["expert_continuation"])
    for name in ("expert", "unchanged", *run["models"]):
        prefix = run["expert_prefix"] if name == "expert" else run["applied_prefix"]
        if name in run["models"]:
            row = run["models"][name]
            solver = row["solver"]
            if not solver["success"]:
                if row["corrective_actions"] is not None or name in audit["branches"]:
                    raise ValueError(
                        f"{name} has a physical candidate despite a failed solve"
                    )
                continue
            u = np.asarray(row["corrective_actions"])
            nodes = [
                node for node in solver["trace"] if node["accepted"] and "U" in node
            ]
            if (
                not nodes
                or nodes[-1]["s"] != 1.0
                or not np.array_equal(u, nodes[-1]["U"])
                or not np.array_equal(u, solver["U"])
                or u.shape != (b, 2)
            ):
                raise ValueError(f"{name} actions disagree with the accepted s=1 node")
            target = np.concatenate([u, continuation[b:]])
            if not np.array_equal(target, row["target"]):
                raise ValueError(
                    f"{name} corrected target or expert tail mismatches the run"
                )
        else:
            target = continuation
        expected = np.concatenate([prefix, target])
        arm = audit["branches"][name]
        last = arm["last_tick"]
        obs = np.asarray(arm["obs"], dtype=float)
        actions = np.asarray(arm["actions"], dtype=float).reshape(-1, 2)
        if (
            obs.shape != (last + 1, 5)
            or actions.shape != (last, 2)
            or last > t + k + h
            or (last < t + k + h and not arm["termination"])
            or not np.isfinite(obs).all()
            or expected.shape != (k + h, 2)
            or not np.array_equal(actions[t:], expected[: max(0, last - t)])
        ):
            raise ValueError(
                f"Native {name} commands or observation clock disagree with the solve"
            )
        records[name] = {"last_tick": last, "obs": obs, "actions": actions}
    return records


def _frames(run, model, records, last, rejoin_still):
    for n in range(last + 1):
        image = _frame(run, model, records, n)
        if rejoin_still is not None and n == run["K"] + run["B"]:
            image.save(rejoin_still)
        yield image


def render_rollouts(run_dir, output_dir):
    """Render accepted final corrections only. Filenames in the manifest are relative to output_dir."""
    run_dir, output_dir = Path(run_dir), Path(output_dir)
    run = read(run_dir / "run.json")
    audit = read(run_dir / "physical_audit.json")
    records = _check_archive(run, audit)
    output_dir.mkdir(parents=True, exist_ok=True)
    result = {}
    for model, row in run["models"].items():
        if not row["solver"]["success"]:
            result[model] = {
                "status": row["status"],
                "video": None,
                "still": None,
                "frames": 0,
            }
            continue
        rejoin = run["K"] + run["B"]
        last = (
            max(records[n]["last_tick"] for n in ("expert", "unchanged", model))
            - run["t"]
        )
        corrected_last = records[model]["last_tick"] - run["t"]
        if corrected_last <= run["K"]:
            result[model] = {
                "status": "terminated_before_correction",
                "video": None,
                "still": None,
                "frames": 0,
            }
            continue
        video = f"rollout_{model}.mp4"
        still = f"rollout_{model}_rejoin.png" if corrected_last >= rejoin else None

        frames = _frames(
            run, model, records, last, output_dir / still if still else None
        )
        movie(output_dir / video, frames, fps=FPS, preview=False)
        result[model] = {
            "status": "rendered"
            if corrected_last == run["K"] + run["H"]
            else "rendered_truncated",
            "video": video,
            "still": still,
            "frames": last + 1,
            "fps": FPS,
            "resolution": [W, HEIGHT],
            "native_origin": run["t"],
            "rejoin_frame": rejoin if still else None,
            "corrected_last_frame": corrected_last,
            "comparison_at_rejoin": audit["comparisons"][model]["rejoin"],
            "unchanged_at_rejoin": audit["comparisons"]["unchanged"]["rejoin"],
        }
    write_json(
        output_dir / "rollouts.json",
        {
            "models": result,
            "run_sha256": file_hash(run_dir / "run.json"),
            "physical_audit_sha256": file_hash(run_dir / "physical_audit.json"),
        },
    )
    return result
