"""Synchronized native-time validation forecasts suitable for local or W&B media logging."""

import os
import tempfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from rechunk.artifacts import file_hash, write_json
from rechunk.data import history
from rechunk.visualization.media import frame, panel

from .dynamics import forecast


def _positive_int(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 1:
        raise ValueError(f"{name} must be a positive integer")


def validation_forecast_cases(ds, *, horizon=16, count=1, seed=9382):
    """Pick episode-balanced, complete validation windows without consulting any model.

    Keep the seed and requested horizon fixed across checkpoints. Within a round each
    eligible episode contributes at most one anchor, and a window is never repeated.
    A measured successor is required for every command, including the final command.
    """
    _positive_int(horizon, "horizon")
    _positive_int(count, "count")
    rng = np.random.default_rng(seed)
    available = {}
    for eid in sorted(ds.split["validation"]):
        ep = ds.episode(eid)
        n = min(len(ep.obs) - horizon, len(ep.actions) - horizon + 1)
        if n > 0:
            available[eid] = rng.permutation(n).tolist()
    if sum(map(len, available.values())) < count:
        raise ValueError(f"fewer than {count} complete validation windows at horizon {horizon}")
    cases = []
    while len(cases) < count:
        for eid in rng.permutation(list(available)):
            eid = int(eid)
            cases.append((eid, int(available[eid].pop())))
            if not available[eid]:
                del available[eid]
            if len(cases) == count:
                break
    return cases


def _prediction(ds, ep, t, commands, model):
    """Use only observations through t. Leave live training flags, gradients and RNG intact."""
    visual = bool(getattr(model, "visual", False))
    if visual and ep.images is None:
        raise ValueError("a visual forecast requires recorded validation RGB history")
    times = np.maximum(0, np.arange(t - model.L + 1, t + 1))
    images = ep.images[times] if visual else None
    h, _ = history(ep, t, model.L, ds.norm)
    modes = [(module, module.training) for module in model.modules()]
    cuda_devices = [model.origin.device.index] if model.origin.is_cuda else []
    try:
        with torch.random.fork_rng(devices=cuda_devices), torch.inference_mode():
            model.eval()
            path = forecast(ds, model, h, commands, images=images)["native"]
    finally:
        # A frozen encoder can deliberately stay in eval mode inside a training predictor.
        for module, training in modes:
            module.training = training
    return {
        "native": path,
        "representation": "visual decoded pose" if visual else "state forecast",
        "context_times": times,
        "checkpoint_hash": getattr(model, "checkpoint_hash", None),
        "L": model.L,
    }


def render_forecast_gif(ds, models, case, path, *, horizon=16, step=None):
    """Render one explicit (validation_episode_id, anchor_t) with a shared command stream.

    Models maps panel labels to live or frozen Predictors. The adjacent JSON contains
    exact native commands, initial and future poses, predictions and GIF checksum.
    Visual models display their pose readout from recursively forecast embeddings.
    """
    _positive_int(horizon, "horizon")
    path = Path(path)
    if path.suffix.lower() != ".gif" or not models:
        raise ValueError("supply a .gif path and at least one named predictor")
    eid, t = case
    if not all(
        isinstance(v, (int, np.integer)) and not isinstance(v, (bool, np.bool_)) for v in case
    ):
        raise ValueError("episode ID and anchor must be integers")
    if eid not in ds.split["validation"]:
        raise ValueError("forecast media only accepts validation episode IDs")
    ep = ds.episode(eid)
    if t < 0 or t + horizon >= len(ep.obs) or t + horizon > len(ep.actions):
        raise ValueError("forecast window lacks a measured validation successor")
    truth = np.asarray(ep.obs[t : t + horizon + 1])
    commands = np.asarray(ep.actions[t : t + horizon])
    lineage = dict(
        dataset_hash=ds.dataset_hash, split_hash=ds.split_hash, normalizer_hash=ds.norm_hash
    )
    predictions = {}
    for name, model in models.items():
        if not isinstance(name, str) or not name.strip() or model.task != ds.task:
            raise ValueError("each panel needs a named predictor for the dataset's task")
        if getattr(model, "lineage", None) is not None and model.lineage != lineage:
            raise ValueError("validation media dataset differs from predictor lineage")
        info = _prediction(ds, ep, t, commands, model)
        if info["native"].shape != truth[1:].shape:
            raise ValueError("forecast must produce one native pose per supplied command")
        predictions[name] = info

    dt = float(ds.meta["command_dt"])
    duration = max(10, 10 * round(100 * dt))  # GIF stores frame delays in centiseconds.
    gif_frames = []
    for lead in range(horizon + 1):
        command = commands[lead - 1] if lead else None
        state_label = "Initial observed pose" if lead == 0 else f"Result of command {t + lead - 1}"
        panels = [
            panel(
                ds.task, "Recorded ground truth", truth, lead, command=command, subtitle=state_label
            )
        ]
        for name, record in predictions.items():
            poses = np.concatenate((truth[:1], record["native"][:lead]), axis=0)
            finite = np.isfinite(poses).all()
            subtitle = record["representation"] if finite else "Non-finite forecast · see record"
            panels.append(
                panel(
                    ds.task,
                    name,
                    truth,
                    lead,
                    pred=poses if finite else None,
                    command=command,
                    subtitle=subtitle,
                )
            )
        label = f"{ds.task}   validation e{eid} at {t}   native t={t + lead}   +{lead * dt:.2f} s"
        if step is not None:
            label += f"   update {step}"
        canvas = frame(
            panels,
            label,
            "Blue: measured trajectory    Orange: recursive model forecast    "
            "Crimson: same issued command in every panel",
        )
        gif_frames.append(canvas.convert("P", palette=Image.Palette.ADAPTIVE))
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        try:
            gif_frames[0].save(
                tmp,
                format="GIF",
                append_images=gif_frames[1:],
                save_all=True,
                duration=duration,
                loop=0,
                disposal=2,
            )
            tmp.flush()
            os.fsync(tmp.fileno())
        except BaseException:
            os.unlink(tmp.name)
            raise
    os.replace(tmp.name, path)
    write_json(
        path.with_suffix(".json"),
        {
            **lineage,
            "source_kind": "validation_forecast_media",
            "split": "validation",
            "task": ds.task,
            "episode_id": eid,
            "t": t,
            "horizon": horizon,
            "step": step,
            "native_dt": dt,
            "frame_duration_ms": duration,
            "native_times": list(range(t, t + horizon + 1)),
            "native_commands": commands,
            "truth": truth,
            "predictions": predictions,
            "gif_sha256": file_hash(path),
        },
    )
    return path
