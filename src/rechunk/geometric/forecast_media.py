"""Fixed original-validation rollouts for inspecting geometric world-model training."""

import math
import os
from pathlib import Path
import tempfile

import numpy as np
from PIL import Image, ImageDraw
import torch

from rechunk.artifacts import file_hash, write_json
from rechunk.visualization.media import (
    HEIGHT,
    INK,
    PAPER,
    PRED,
    REAL,
    WIDTH,
    block,
    draw_pose,
    font,
    frame,
    line,
    transform,
)


def _tile(task, title, poses, i, color, velocity, command):
    im = Image.new("RGB", (WIDTH, HEIGHT), PAPER)
    draw = ImageDraw.Draw(im)
    draw.text((10, 4), title, font=font(16), fill=color)
    pose = poses[i]
    if not np.isfinite(pose).all() or (task == "pusht" and np.abs(pose[:4]).max() > 1e6):
        draw.text((10, 106), "Forecast outside plotting range", font=font(15), fill=INK)
        return im
    if task == "pendulum_recovery":
        pivot = (165, 135)
        tip = (165 + 93 * math.sin(pose[0]), 135 - 93 * math.cos(pose[0]))
        draw.line((165, 31, 165, 144), fill="#a5b4b8")
        draw.line((pivot, tip), fill=color, width=5)
        draw.ellipse((tip[0] - 6, tip[1] - 6, tip[0] + 6, tip[1] + 6), fill=color)
        draw.ellipse((161, 131, 169, 139), fill=INK)
        subtitle = f"θ {pose[0]:+.3f} rad    ω {velocity[i]:+.3f} rad/s"
    else:
        draw.rectangle((56, 22, 272, 238), outline="#a4b4b5")
        block(draw, [0, 0, 256, 256, np.pi / 4], "#91af96", "#e1eee1")
        line(draw, task, poses[: i + 1], color)
        draw_pose(draw, task, pose, color, solid=True)
        if command is not None:
            x, y = transform(task, command)
            draw.line((x - 4, y, x + 4, y), fill="#bd2e56", width=2)
            draw.line((x, y - 4, x, y + 4), fill="#bd2e56", width=2)
        subtitle = f"Block ({pose[2]:.1f}, {pose[3]:.1f}) px    θ {pose[4]:+.2f} rad"
    draw.text((10, 245), subtitle, font=font(14), fill=INK)
    return im


def render_validation_forecast(data, model, path, *, horizon, step, checkpoint_hash=None):
    """Start at a measured complete h[t]. Both branches receive the recorded native commands."""
    if horizon < 1:
        raise ValueError("world-model forecast media requires a positive horizon")
    # Keep one anchor across fits, models and updates, independently of forecast error.
    # Pendulum recovery is fastest early in the recording. The midpoint illustrates
    # a later phase of pushing on the original Push-T corpus.
    for eid in sorted(data.split["validation"]):
        ep = data.episode(eid)
        last = min(len(ep.obs) - 1 - horizon, len(ep.actions) - horizon)
        if last >= 1:
            break
    else:
        raise ValueError("no complete original validation window at the requested horizon")
    t = 1 if data.task == "pendulum_recovery" else (last + 1) // 2
    commands = np.asarray(ep.actions[t : t + horizon])
    measured = np.asarray(ep.obs[t : t + horizon + 1])
    template = next(iter(model.parameters()), None)
    if template is None:
        template = next(model.buffers())
    with torch.inference_mode():
        h = template.new_tensor(data.history(eid, t))
        rows = [h]
        for u in template.new_tensor(data.norm.action(commands)).unbind():
            h = model(h, u)
            rows.append(h)
        encoded = torch.stack(rows).detach().cpu().double().numpy()
    pred = data.norm.decode_obs(encoded[:, model.d : 2 * model.d])
    w_truth = w_model = None
    if data.task == "pendulum_recovery":
        w_truth = np.diff(ep.obs[t - 1 : t + horizon + 1, 0]) / data.spec.dt
        previous = data.norm.decode_obs(encoded[:, : model.d])
        w_model = (pred[:, 0] - previous[:, 0]) / data.spec.dt

    frames = []
    for i in range(horizon + 1):
        command = commands[i - 1] if i else None
        panels = [
            _tile(data.task, "Recorded demonstration", measured, i, REAL, w_truth, command),
            _tile(data.task, f"{model.kind.title()} prediction", pred, i, PRED, w_model, command),
        ]
        issued = (
            "Measured initial history"
            if command is None
            else (
                f"Applied torque {command[0]:+.3f}"
                if data.task == "pendulum_recovery"
                else f"Applied pusher target ({command[0]:.1f}, {command[1]:.1f}) px"
            )
        )
        label = f"{data.task}  |  validation episode {eid}  |  update {step}  |  lead {i}/{horizon}"
        footer = f"Native step {t + i}  ·  +{i * data.spec.dt:.1f} s  ·  {issued}. Open-loop prediction from step {t} using the same recorded commands."
        frames.append(frame(panels, label, footer).convert("P", palette=Image.Palette.ADAPTIVE))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    duration = 10 * round(100 * data.spec.dt)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        try:
            frames[0].save(
                handle,
                format="GIF",
                save_all=True,
                append_images=frames[1:],
                duration=duration,
                loop=0,
                disposal=2,
            )
            handle.flush()
            os.fsync(handle.fileno())
        except BaseException:
            os.unlink(handle.name)
            raise
    os.replace(handle.name, path)
    write_json(
        path.with_suffix(".json"),
        dict(
            task=data.task,
            data_ids=data.ids,
            model_kind=model.kind,
            split="validation",
            episode_id=eid,
            t=t,
            horizon=horizon,
            update=step,
            checkpoint_hash=checkpoint_hash,
            native_dt=data.spec.dt,
            native_commands=commands,
            native_steps=list(range(t, t + horizon + 1)),
            measured=measured,
            predicted=pred,
            measured_omega=w_truth,
            predicted_omega=w_model,
            gif_sha256=file_hash(path),
        ),
    )
    return path
