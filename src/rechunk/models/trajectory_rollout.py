"""Full validation-episode predictions under the original sequence of native commands."""

import numpy as np
import torch

from rechunk.data import history

from .dynamics import Context, tensor
from .training import lineage
from .visual import VisualPredictor


def _predict_transitions(ds, ep, model, commands, batch_size):
    """Return encoded predictions for o[1:] in both evaluation modes."""
    visual = bool(getattr(model, "visual", False))
    offsets = np.arange(1 - model.L, 1)
    h0, _ = history(ep, 0, model.L, ds.norm)
    initial = model.start(
        tensor(h0[None], model.origin),
        ep.images[np.maximum(0, offsets)][None] if visual else None,
    )
    actions = ds.norm.action(tensor(commands, model.origin))
    ctx = initial
    open_loop = []
    for a in actions.split(1):
        ctx = model.advance(ctx, a)
        open_loop.append(model.current(ctx.h))

    # Both modes have exactly the same information at t=0.
    one_step = [open_loop[0]]
    if len(commands) > 1:
        encoded_frames = None
        if type(model).start is VisualPredictor.start:
            # Both visual families encode each image independently in eval mode. Encode
            # every measured anchor frame once; each row below sees only its own past.
            features = [initial.z[:, -1]]
            for lo in range(1, len(commands), batch_size):
                frames = ep.images[lo : min(lo + batch_size, len(commands))]
                features.append(model.encode(frames[:, None])[:, 0])
            encoded_frames = torch.cat(features)

        for lo in range(1, len(commands), batch_size):
            times = np.arange(lo, min(lo + batch_size, len(commands)))
            hs = np.stack([history(ep, int(t), model.L, ds.norm)[0] for t in times])
            hs = tensor(hs, model.origin)
            if visual:
                window = np.maximum(0, times[:, None] + offsets)
                if encoded_frames is None:
                    ctx = model.start(hs, ep.images[window])
                else:
                    index = torch.as_tensor(window, device=encoded_frames.device)
                    ctx = Context(hs, encoded_frames[index])
            else:
                ctx = model.start(hs)
            following = model.advance(ctx, actions[lo : lo + len(times)])
            one_step.append(model.current(following.h))
    return torch.cat(open_loop), torch.cat(one_step)


def predict_episode(ds, model, episode_id, *, batch_size=16):
    """Forecast all measured transitions of one original validation episode.

    Arrays `truth`, `open_loop` and `one_step` have the same [N, native pose]
    shape. Row zero always contains the true initial observation and is excluded
    when scoring predictions. Row t+1 follows native command `commands[t]`.
    Open-loop recursion sees the initial padded history and the commands.
    One-step forecasts reinitialize from the measured history through t,
    including original RGB for visual predictors. A terminal recorded command
    without a measured successor is discarded.

    `observation_steps` and `command_steps` use zero-based native indices.
    `time_seconds` is elapsed time from episode start on the observation grid.
    Nonfinite forecast values are preserved for diagnostics.
    """
    if (
        isinstance(episode_id, (bool, np.bool_))
        or not isinstance(episode_id, (int, np.integer))
        or episode_id not in ds.split["validation"]
    ):
        raise ValueError("episode_id must identify an original validation episode")
    if (
        isinstance(batch_size, (bool, np.bool_))
        or not isinstance(batch_size, (int, np.integer))
        or batch_size < 1
    ):
        raise ValueError("batch_size must be a positive integer")
    if model.task != ds.task or (model.lineage is not None and model.lineage != lineage(ds)):
        raise ValueError("predictor task or lineage differs from the validation dataset")
    dt = float(ds.meta["command_dt"])
    if not np.isfinite(dt) or dt <= 0:
        raise ValueError("command_dt must be finite and positive")

    ep = ds.episode(int(episode_id))
    truth = np.array(ep.obs, copy=True)
    n = len(truth)
    if n < 1 or truth.shape != (n, 5 if ds.task == "pusht" else 4):
        raise ValueError("episode must contain a nonempty native pose trajectory")
    if ep.actions.shape not in ((n - 1, 2), (n, 2)):
        raise ValueError("recorded commands must cover every measured transition")
    if getattr(model, "visual", False) and (ep.images is None or len(ep.images) != n):
        raise ValueError("visual prediction needs aligned recorded RGB observations")
    commands = np.array(ep.actions[: n - 1], copy=True)
    open_loop = one_step = truth[:1]
    if n > 1:
        modes = [(module, module.training) for module in model.modules()]
        cuda_devices = [model.origin.device.index] if model.origin.is_cuda else []
        try:
            with torch.random.fork_rng(devices=cuda_devices), torch.inference_mode():
                model.eval()
                predictions = _predict_transitions(ds, ep, model, commands, batch_size)
                open_loop, one_step = (
                    np.concatenate((truth[:1], ds.norm.decode_obs(p).cpu().numpy()))
                    for p in predictions
                )
        finally:
            for module, training in modes:
                module.training = training
    steps = np.arange(n)
    return {
        "episode_id": int(episode_id),
        "source_split": "validation",
        "truth": truth,
        "open_loop": open_loop,
        "one_step": one_step,
        "commands": commands,
        "observation_steps": steps,
        "command_steps": steps[:-1],
        "time_seconds": steps * dt,
        "dt_seconds": dt,
    }
