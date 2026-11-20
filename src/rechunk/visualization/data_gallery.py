"""Development-only data montage and native replay comparison. Re-render from numerical records."""

import argparse
import html
import json
import math
import os
from pathlib import Path
import time

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from rechunk.data import Dataset
from rechunk.data.core import atomic_json, sha256, TASKS
from rechunk.environments import make_env, verify_branch
from rechunk.artifacts import runtime

INK = "#182430"
MUTED = "#465761"
COMMAND = "#d05214"
ACTUAL = "#2869a0"
BLOCK = "#167b57"
ANGLE = "#8f4597"
BG = "#f1f3f1"


def font(size):
    try:
        return ImageFont.truetype("DejaVuSans.ttf", size)
    except OSError:
        return ImageFont.load_default(size=size)


TITLE, SUB, BODY, SMALL = (font(n) for n in (24, 17, 15, 13))


def selection(ds):
    """Choose by inputs/motion only. No ground truth branch error or model scores enter selection."""
    result = []
    for split in ("train", "validation"):
        ids = ds.split[split]
        if ds.task == "pusht":
            # Largest cumulative absolute wrapped rotation and lowest contact occupancy.
            def spin(i):
                a = np.diff(ds.episode(i).obs[:, 4]).astype(float)
                return np.sum(np.abs(np.arctan2(np.sin(a), np.cos(a))))

            rot = max(ids, key=spin)
            low = min(
                [i for i in ids if i != rot], key=lambda i: np.mean(ds.episode(i).contacts[1:] > 0)
            )
            selected = [
                (rot, "largest total block rotation"),
                (low, "lowest contact fraction among remaining episodes"),
            ]
        elif ds.task == "two_routes":
            selected = []
            for side in ("upper", "lower"):
                i = next(i for i in ids if ds.meta["generation"][i]["route"] == side)
                selected.append((i, "first " + side + " route in seeded order"))
        else:
            by_clearance = sorted(
                ids, key=lambda i: np.min(np.linalg.norm(ds.episode(i).obs[:, :2], axis=1))
            )
            selected = [
                (by_clearance[0], "smallest waypoint clearance"),
                (by_clearance[-1], "largest waypoint clearance"),
            ]
        result.extend({"split": split, "episode": int(i), "rule": rule} for i, rule in selected)
    return result


def collect(root):
    root = Path(root)
    directory = root / "development_diagnostics" / "data_review"
    directory.mkdir(parents=True, exist_ok=True)
    for task in TASKS:
        ds = Dataset.open(root, task)
        cases = selection(ds)
        replay_id = ds.split["validation"][0]
        case_id = f"{task}-replay-e{replay_id:03d}"
        e = ds.episode(replay_id)
        half = len(e.obs) // 2
        branch_file = root / "development_diagnostics" / "branch_verification" / (task + ".json")
        if branch_file.exists():
            evidence = next(
                r
                for r in json.loads(branch_file.read_text())["records"]
                if r["episode_id"] == replay_id and r["anchor"] == half
            )
            if evidence["dataset_hash"] != ds.dataset_hash:
                raise ValueError("saved branch evidence belongs to a different dataset")
        else:
            evidence = verify_branch(ds, replay_id, half, len(e.obs))
        if not evidence["source_a_verified"]:
            raise ValueError("gallery requires explicit successful replay verification")
        env = make_env(task, evidence["seed"])
        start = time.perf_counter()
        pos = [env.state.copy()]
        frames = [env.render()]
        issued = []
        try:
            for a in e.actions[:-1]:
                x, _, done, info = env.step(a)
                pos.append(x)
                frames.append(env.render())
                issued.append(info["issued_action"])
                if done:
                    break
        finally:
            env.close()
        n = len(pos)
        err = np.stack(pos) - e.obs[:n]
        if task == "pusht":
            err[:, 4] = np.arctan2(np.sin(err[:, 4]), np.cos(err[:, 4]))
        capture = directory / (case_id + ".npz")
        with capture.with_suffix(".partial").open("wb") as f:
            np.savez_compressed(
                f,
                recorded=e.obs[:n],
                replayed=pos,
                recorded_commands=e.actions[:n],
                replayed_commands=issued,
                errors=err,
                replay_rgb=frames,
            )
        os.replace(capture.with_suffix(".partial"), capture)
        atomic_json(
            directory / (task + ".json"),
            {
                "task": task,
                "source_kind": "simulator_evaluation",
                "dataset_hash": ds.dataset_hash,
                "split_hash": ds.split_hash,
                "montage": cases,
                "replay_id": replay_id,
                "replay_case": case_id,
                "recorded_vs_replay": str(capture.name),
                "capture_sha256": sha256(capture),
                "seed": evidence["seed"],
                "verification": evidence,
                "capture_native_steps": len(issued),
                "capture_seconds": time.perf_counter() - start,
                "runtime": runtime(),
            },
        )


def panel(task, state, command, rgb=None, size=(320, 240), path=None):
    """Action marks exist only on a copy of a display frame."""
    w, h = size
    if task == "pusht":
        side = min(w, h)
        image = Image.new("RGB", (w, h), "#ffffff")
        offset = (w - side) // 2
        image.paste(
            Image.fromarray(np.asarray(rgb)).resize((side, side), Image.Resampling.NEAREST),
            (offset, 0),
        )

        def loc(p):
            return (float(offset + p[0] * side / 512), float(p[1] * side / 512))
    else:
        image = Image.new("RGB", (w, h), "#ffffff")
        unit = min(w / 3, h / 2)

        def loc(p):
            return (float(w / 2 + p[0] * unit), float(h / 2 - p[1] * unit))

        d = ImageDraw.Draw(image)

        def disc(p, r, color):
            x, y = loc(p)
            r *= unit
            d.ellipse((x - r, y - r, x + r, y + r), fill=color)

        disc((0, 0), 0.25, "#545c65")
        disc((1.1, 0), 0.08, "#8bbd91")
        if path is not None and len(path) > 1:
            d.line([loc(p[:2]) for p in path], fill="#9dbfce", width=2)
        disc(state[:2], 0.035, ACTUAL)
    d = ImageDraw.Draw(image)
    if task == "pusht":
        x, y = loc(command)
        d.line((x - 6, y, x + 6, y), fill=COMMAND, width=3)
        d.line((x, y - 6, x, y + 6), fill=COMMAND, width=3)
    else:
        x, y = loc(state[:2])
        u, v = loc(state[:2] + 0.17 * command)
        d.line((x, y, u, v), fill=COMMAND, width=3)
        if math.hypot(u - x, v - y) > 2:
            theta = math.atan2(v - y, u - x)
            d.polygon(
                [(u, v)]
                + [
                    (u - 7 * math.cos(theta + a), v - 7 * math.sin(theta + a))
                    for a in (0.45, -0.45)
                ],
                fill=COMMAND,
            )
    return image


def write_movie(directory, stem, frames):
    mp4 = directory / (stem + ".mp4")
    partial = directory / (stem + ".partial.mp4")
    stills = []
    writer = None
    try:
        for i, im in enumerate(frames):
            if writer is None:
                writer = imageio_ffmpeg.write_frames(
                    str(partial),
                    im.size,
                    fps=10,
                    codec="libx264",
                    pix_fmt_in="rgb24",
                    pix_fmt_out="yuv420p",
                    macro_block_size=1,
                    output_params=["-threads", "1", "-movflags", "+faststart"],
                    ffmpeg_log_level="error",
                )
                writer.send(None)
                im.save(directory / (stem + ".png"))
            writer.send(np.ascontiguousarray(im))
            if i < 50 and i % 2 == 0:
                small = im.copy()
                small.thumbnail((544, 390), Image.Resampling.LANCZOS)
                stills.append(small)
    finally:
        if writer is not None:
            writer.close()
    os.replace(partial, mp4)
    stills[0].save(
        directory / (stem + ".gif"),
        save_all=True,
        append_images=stills[1:],
        duration=200,
        loop=0,
        optimize=False,
    )


def montage(ds, cases):
    episodes = [ds.episode(c["episode"]) for c in cases]
    for t in range(max(len(e.obs) for e in episodes)):
        im = Image.new("RGB", (800, 636), BG)
        d = ImageDraw.Draw(im)
        d.text((18, 8), f"{ds.task}   |   Original demonstrations", font=TITLE, fill=INK)
        clock = f"Native index {t:03d}   ·   {t / 10:.1f} s"
        d.text((18, 42), clock, font=BODY, fill=MUTED)
        for k, (e, c) in enumerate(zip(episodes, cases)):
            x = 16 + 396 * (k % 2)
            y = 70 + 267 * (k // 2)
            j = min(t, len(e.obs) - 1)
            text = f"{c['split']}  ·  e{c['episode']:03d}  ·  row {j}" + (
                "   |   held" if t > j else ""
            )
            d.text((x, y), text, font=SUB, fill=INK)
            p = panel(
                ds.task,
                e.obs[j],
                e.actions[j],
                e.images[j] if e.images is not None else None,
                size=(372, 222),
                path=e.obs[: j + 1],
            )
            im.paste(p, (x, y + 26))
        d.text((18, 607), legend(ds.task), font=BODY, fill=INK)
        yield im


def legend(task):
    return (
        "Orange cross = issued absolute target    ·    Blue circle = pusher    ·    Green T = goal"
        if task == "pusht"
        else "Orange arrow = applied acceleration (0.17 m per m/s²)    ·    Blue dot = body    ·    Green disk = goal"
    )


def trace(d, box, values, t, colors, labels, units):
    x, y, w, h = box
    top = max(float(values.max()), 1e-12)
    d.rectangle((x, y, x + w, y + h), outline="#bcc5ca")
    for i in range(values.shape[1]):
        points = [
            (x + j * w / (len(values) - 1), y + h - (h - 4) * float(v) / top)
            for j, v in enumerate(values[: t + 1, i])
        ]
        if len(points) > 1:
            d.line(points, fill=colors[i], width=2)
    d.text((x, y - 19), f"{units}   0 – {top:.2g}", font=SMALL, fill=MUTED)
    dx = 0
    for color, label in zip(colors, labels):
        d.text((x + dx, y + h + 4), label, font=SMALL, fill=color)
        dx += int(SMALL.getlength(label)) + 15


def replay_frames(ds, record, arrays):
    rr = arrays["replayed"]
    orig = arrays["recorded"]
    err = arrays["errors"]
    actions = arrays["recorded_commands"]
    ep = ds.episode(record["replay_id"])
    pos = np.linalg.norm(err[:, :2], axis=1)
    v = np.linalg.norm(err[:, 2:4], axis=1)
    for t in range(len(rr)):
        im = Image.new("RGB", (800, 496), BG)
        d = ImageDraw.Draw(im)
        d.text((18, 8), record["replay_case"], font=TITLE, fill=INK)
        d.text(
            (18, 42),
            f"Verification A   ·   seed {record['seed']}   ·   physical command {t:03d}   ·   {t / 10:.1f} s",
            font=BODY,
            fill=MUTED,
        )
        d.text((18, 70), "Recorded observation", font=SUB, fill=INK)
        d.text(
            (410, 70),
            "Simulator replay · approximate RGB"
            if ds.task == "pusht"
            else "Independent simulator replay",
            font=SUB,
            fill=INK,
        )
        images = [ep.images[t] if ep.images is not None else None, arrays["replay_rgb"][t]]
        for x, states, img in zip((18, 410), (orig, rr), images):
            p = panel(ds.task, states[t], actions[t], img, size=(370, 220), path=states[: t + 1])
            im.paste(p, (x, 99))
        d.text((18, 326), legend(ds.task), font=SMALL, fill=MUTED)
        if ds.task == "pusht":
            trace(
                d,
                (22, 385, 356, 61),
                np.stack((pos, v), 1),
                t,
                [ACTUAL, BLOCK],
                ["pusher", "block"],
                "Position error, target-coordinate units",
            )
            trace(
                d,
                (419, 385, 356, 61),
                np.abs(np.rad2deg(err[:, 4:5])),
                t,
                [ANGLE],
                ["wrapped rotation"],
                "Angle error, degrees",
            )
        else:
            trace(d, (22, 385, 356, 61), pos[:, None], t, [ACTUAL], ["body"], "Position error, m")
            trace(
                d, (419, 385, 356, 61), v[:, None], t, [BLOCK], ["velocity"], "Velocity error, m/s"
            )
        yield im


def render(root):
    root = Path(root)
    source = root / "development_diagnostics" / "data_review"
    out = root / "reports" / "data-review"
    out.mkdir(parents=True, exist_ok=True)
    index = []
    cards = []
    for task in TASKS:
        ds = Dataset.open(root, task)
        r = json.loads((source / (task + ".json")).read_text())
        if (
            r["dataset_hash"] != ds.dataset_hash
            or sha256(source / r["recorded_vs_replay"]) != r["capture_sha256"]
        ):
            raise ValueError("data gallery source checksum mismatch")
        montage_id = task + "-original-montage"
        write_movie(out, montage_id, montage(ds, r["montage"]))
        with np.load(source / r["recorded_vs_replay"]) as z:
            captured = {k: z[k] for k in z.files}
        write_movie(out, r["replay_case"], replay_frames(ds, r, captured))
        mon_record = {
            **r,
            "case_id": montage_id,
            "model": "recorded expert",
            "clock": "10 Hz; hold last image for episodes whose stored rows end earlier",
            "trajectories": [
                {
                    "episode": c["episode"],
                    "selection": c["rule"],
                    "split": c["split"],
                    "obs": ds.episode(c["episode"]).obs.tolist(),
                    "actions": ds.episode(c["episode"]).actions.tolist(),
                }
                for c in r["montage"]
            ],
        }
        rep_record = {
            **r,
            "case_id": r["replay_case"],
            "model": "pinned simulator",
            "individual_native_steps": len(captured["replayed_commands"]),
            **{k: v.tolist() for k, v in captured.items() if k != "replay_rgb"},
        }
        if task == "pusht":
            original = ds.episode(r["replay_id"]).images[: len(captured["replay_rgb"])]
            delta = np.abs(captured["replay_rgb"].astype(np.int16) - original)
            rep_record["recorded_rgb_comparison"] = {
                "matching_frames": int((delta == 0).all(axis=(1, 2, 3)).sum()),
                "compared_frames": len(delta),
                "fraction_pixels_different": float((delta > 0).any(3).mean()),
                "mean_absolute_channel_error": float(delta.mean()),
                "maximum_absolute_channel_error": int(delta.max()),
                "native_channel_range": [0, 255],
                "per_frame_mae": delta.mean((1, 2, 3)).tolist(),
                "scope": "validation replay display comparison only; all visual fitting uses original RGB",
            }
        for stem, name, m in [
            (montage_id, "Original demonstrations", mon_record),
            (r["replay_case"], "Recorded and replayed", rep_record),
        ]:
            files = {ext: stem + "." + ext for ext in ("mp4", "gif", "png", "json")}
            m["files"] = files
            atomic_json(out / files["json"], m)
            index.append(
                {
                    "case_id": stem,
                    "task": task,
                    "title": name,
                    "files": files,
                    "sha256": {ext: sha256(out / f) for ext, f in files.items()},
                }
            )
            cards.append(
                f'<article><h2>{html.escape(task)} · {name}</h2><video controls preload="none" poster="{files["png"]}" src="{files["mp4"]}"></video><p><a href="{files["json"]}">Numerical record</a> · <a href="{files["gif"]}">GIF preview</a> · <a href="{files["mp4"]}">MP4</a></p><small>{stem}</small></article>'
            )
    atomic_json(out / "index.json", {"source_kind": "development_visualization", "cases": index})
    (out / "index.html").write_text(
        """<!DOCTYPE html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Demonstrations and replay</title><style>
    body{font:16px/1.55 system-ui,sans-serif;max-width:1240px;margin:2.5rem auto;padding:0 1.5rem;color:#182430;background:#f9faf8}main{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,440px),1fr));gap:24px}article{background:white;border:1px solid #ccd5d6;border-radius:7px;padding:16px}video{width:100%;display:block}h2{font-size:1.2rem}small{color:#465761}a{color:#14537e}p{max-width:75ch}
    </style><h1>Demonstrations and replay</h1><p>Training and validation trajectories show the original robot motion and applied commands at 10 Hz. Each replay starts from a seeded reset and executes the recorded command history. Pose discrepancy traces compare the recorded and reconstructed motion on a common clock.</p><p><a href="index.json">Case index and file hashes</a></p><main>"""
        + "".join(cards)
        + "</main></html>"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("collect", "render", "all"))
    parser.add_argument("--root", type=Path, default=Path("artifacts"))
    args = parser.parse_args()
    if args.stage in ("collect", "all"):
        collect(args.root)
    if args.stage in ("render", "all"):
        render(args.root)
