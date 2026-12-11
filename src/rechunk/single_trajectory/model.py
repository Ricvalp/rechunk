"""Smooth L=2 Push-T maps trained on grouped, measured dynamics transitions."""

import math
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch import nn

from rechunk.artifacts import digest, file_hash, write_json
from rechunk.geometric.models import HistoryMap
from rechunk.geometric.protocol import checked, signed
from rechunk.geometric.tracking import track_fit
from rechunk.models.dynamics import rotate_pair, tower
from rechunk.models.training import atomic_torch

from .protocol import stream

CONTRACT = "pusht-abs-target-10Hz-L2-normalized-xy-sincos-14-v1"
DEFAULTS = {
    "steps": 20_000,
    "widths": {"residual": 256, "kinematic": 256},
    "batch": 128,
    "lr": 3e-4,
    "validation_every": 250,
    "validation_cases": 128,
    "horizons": [1, 2, 4, 8, 16, 28],
    "horizon_weights": [1.0] * 6,
    "feature_weights": [1.0, 2.0, 2.0],
    "moving_fraction": 0.5,
    "grad_clip": 5.0,
    "plateau_patience": 4,
    "early_stop_patience": 15,
    "seed": 17,
    "min_lr": 1e-6,
    "group_fraction": 1.0,
    "wall_seconds_per_invocation": 0.0,
}


def wm_settings(config):
    cfg = {**DEFAULTS, **config.get("wm", {})}
    hs, ws, fs = cfg["horizons"], cfg["horizon_weights"], cfg["feature_weights"]
    if (
        len(hs) != len(ws)
        or not hs
        or sorted(set(hs)) != hs
        or hs[0] != 1
        or max(hs)
        < config["K"] + max(config["H"], max(config["B_panel"]) + config["L_f"])
        or any(type(h) is not int or h < 1 for h in hs)
        or len(fs) != 3
        or not all(np.isfinite(v) and v > 0 for v in [*ws, *fs])
        or not 0 <= cfg["moving_fraction"] < 1
        or not 0 < cfg["group_fraction"] <= 1
        or not 0 < cfg["min_lr"] <= cfg["lr"]
        or cfg["grad_clip"] <= 0
        or cfg["wall_seconds_per_invocation"] < 0
        or min(
            cfg[k]
            for k in (
                "steps",
                "validation_every",
                "validation_cases",
                "batch",
                "plateau_patience",
                "early_stop_patience",
            )
        )
        < 1
        or set(cfg["widths"]) != {"residual", "kinematic"}
        or min(cfg["widths"].values()) < 1
    ):
        raise ValueError("Invalid Push-T rollout-training protocol")
    return cfg


def _free_pd_coefficients():
    # One native tick is ten semi-implicit Euler PD updates of a kinematic circle.
    dt = 0.01
    step = np.array([[1 - 100 * dt**2, dt * (1 - 20 * dt)], [-100 * dt, 1 - 20 * dt]])
    m = np.linalg.matrix_power(step, 10)
    # Eliminate latent velocity analytically from two measured positions and previous target.
    a = 1 - m[0, 0]
    return np.array(
        [np.trace(m), -np.linalg.det(m), a, 1 - np.trace(m) + np.linalg.det(m) - a]
    )


def _rotate(x, sc, inverse=False):
    s, c = sc.unbind(-1)
    if inverse:
        s = -s
    return torch.stack(
        (c * x[..., 0] - s * x[..., 1], s * x[..., 0] + c * x[..., 1]), -1
    )


class KinematicContactMap(nn.Module):
    """Known pusher controller, body-frame learned T response, and smooth angular rotation."""

    d = 6
    kind = "kinematic"

    def __init__(self, data, width):
        super().__init__()
        self.register_buffer("pd", torch.as_tensor(_free_pd_coefficients()))
        for key in ("obs_mean", "obs_std", "action_mean", "action_std"):
            self.register_buffer(
                key, torch.as_tensor(data.norm.record[key], dtype=torch.float64)
            )
        self.net = tower(15, width, 3)
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, h, a):
        prev, cur = h[..., :6], h[..., 6:12]
        old = prev[..., :4] * self.obs_std + self.obs_mean
        xy = cur[..., :4] * self.obs_std + self.obs_mean
        old_u = h[..., 12:] * self.action_std + self.action_mean
        u = a * self.action_std + self.action_mean
        p, b = xy[..., :2], xy[..., 2:]
        pnext = (
            self.pd[0] * p
            + self.pd[1] * old[..., :2]
            + self.pd[2] * u
            + self.pd[3] * old_u
        )
        sc = cur[..., 4:]
        ang_vel = prev[..., 5] * sc[..., 0] - prev[..., 4] * sc[..., 1]
        features = torch.cat(
            [
                *[
                    _rotate(v, sc, inverse=True) / 50
                    for v in (
                        p - b,
                        pnext - b,
                        u - p,
                        p - old[..., :2],
                        b - old[..., 2:],
                    )
                ],
                ang_vel[..., None],
                sc,
                (b - 256) / 256,
            ],
            -1,
        )
        delta = self.net(features)
        # Native-dimensional output scales are fixed a priori; wall-relative features above
        # permit non-equivariant near-wall behavior. No contact or velocity oracle input.
        bnext = b + _rotate(delta[..., :2] * 12, sc)
        new_xy = (torch.cat((pnext, bnext), -1) - self.obs_mean) / self.obs_std
        y = torch.cat((new_xy, rotate_pair(sc, 0.15 * delta[..., 2])), -1)
        return torch.cat((cur, y, a), -1)


def make_map(data, variant, width):
    if variant == "residual":
        return HistoryMap(data, "neural", width)
    if variant == "kinematic":
        return KinematicContactMap(data, width)
    raise ValueError(f"Unknown dynamics variant {variant}")


def rollout(model, h, commands):
    states = []
    for u in commands.unbind(-2):
        h = model(h, u)
        states.append(h)
    return torch.stack(states, -2)


class Windows:
    """One copy of each episode; indices for each horizon never cross its measured suffix."""

    def __init__(self, data, split, cfg):
        group = defaultdict(list)
        for eid in data.split[split]:
            group[str(data.metadata(eid)["family"])].append(eid)
        keys = sorted(group, key=lambda g: digest(["nested-wm-groups", cfg["seed"], g]))
        if split == "train":
            keys = keys[: math.ceil(len(keys) * cfg["group_fraction"])]
        self.groups = keys
        encoded, actions, starts, moving = [], [], defaultdict(list), defaultdict(list)
        self.episodes = 0
        offset = 0
        for g in keys:
            for eid in group[g]:
                ep = data.episode(eid)
                n = len(ep.actions)
                if len(ep.obs) != n + 1:
                    raise ValueError(
                        "Windows require one measured successor per applied command"
                    )
                o = data.norm.obs(np.asarray(ep.obs, dtype=np.float64))
                a = data.norm.action(np.asarray(ep.actions, dtype=np.float64))
                encoded.append(o.astype(np.float32))
                # Storage padding only; no selected action index can reach this sentinel.
                actions.append(np.concatenate([a, np.zeros((1, 2))]).astype(np.float32))
                turn = np.diff(ep.obs[:, 4])
                active = (
                    np.linalg.norm(np.diff(ep.obs[:, 2:4], axis=0), axis=-1) > 0.3
                ) | (np.abs(np.arctan2(np.sin(turn), np.cos(turn))) > np.deg2rad(0.3))
                count = np.r_[0, np.cumsum(active)]
                for horizon in cfg["horizons"]:
                    ts = np.arange(1, n - horizon + 1)
                    starts[horizon].append(ts + offset)
                    moving[horizon].append(ts[count[ts + horizon] > count[ts]] + offset)
                offset += n + 1
                self.episodes += 1
        self.obs = torch.from_numpy(np.concatenate(encoded))
        self.action = torch.from_numpy(np.concatenate(actions))
        self.starts = {k: np.concatenate(seq) for k, seq in starts.items()}
        self.moving = {k: np.concatenate(seq) for k, seq in moving.items()}
        if any(len(x) == 0 for x in self.starts.values()):
            raise ValueError(
                "No complete windows at a requested training/validation horizon"
            )

    def get(self, indices, horizon, device):
        i = torch.as_tensor(indices, dtype=torch.long)
        j = i[:, None] + torch.arange(horizon)
        h = torch.cat([self.obs[i - 1], self.obs[i], self.action[i - 1]], -1)
        return h.to(device), self.action[j].to(device), self.obs[j + 1].to(device)

    def sample(self, rng, h, bs, fraction):
        n = int(bs * fraction) if len(self.moving[h]) else 0
        return np.r_[rng.choice(self.starts[h], bs - n), rng.choice(self.moving[h], n)]


def _loss(model, batch, weights):
    h, a, y = batch
    error = (rollout(model, h, a)[..., 6:12] - y).square()
    parts = torch.stack([error[..., j : j + 2].mean() for j in (0, 2, 4)])
    return (weights * parts).sum() / weights.sum(), parts.detach()


@torch.no_grad()
def _validate(model, windows, val_indices, device, weights, hw):
    model.eval()
    comps = []
    for h, idx in val_indices.items():
        comp = []
        for i in np.array_split(idx, max(1, math.ceil(len(idx) / 128))):
            _, part = _loss(model, windows.get(i, h, device), weights)
            comp.append(part * len(i))
        comps.append(sum(comp) / len(idx))
    vals = torch.stack(comps)
    score = float((hw @ vals @ weights / weights.sum()).item())
    return score, {
        f"validation/h{h}/{k}_mse": float(val)
        for h, row in zip(val_indices, vals.cpu().tolist(), strict=True)
        for k, val in zip(("pusher", "block", "orientation"), row, strict=True)
    }


def _fit_source():
    from rechunk.geometric import models
    from rechunk.models import dynamics

    return digest(
        [file_hash(f) for f in (__file__, models.__file__, dynamics.__file__)]
    )


def _fit_one(data, train, val, cfg, out, variant, device, stop_after, wall_deadline):
    out.mkdir(parents=True, exist_ok=True)
    scientific = {k: v for k, v in cfg.items() if k != "wall_seconds_per_invocation"}
    inputs = {
        "variant": variant,
        "cfg": scientific,
        "data_ids": data.ids,
        "contract": CONTRACT,
        "source": _fit_source(),
        "device": str(device),
    }
    sig = digest(inputs)
    selected, last, done = out / "selected.pt", out / "last.pt", out / "fit.json"
    if done.exists():
        r = checked(done)
        if r["signature"] != sig or r["selected_sha256"] != file_hash(selected):
            raise ValueError("Changed dynamics fit or parents; start a new run")
        return True
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(
            stream("wm-init", cfg["seed"], variant)
        )
        model = make_map(data, variant, cfg["widths"][variant]).to(
            device=device, dtype=torch.float32
        )
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=1e-6)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt,
        factor=0.5,
        patience=cfg["plateau_patience"],
        min_lr=cfg["min_lr"],
        threshold=0,
    )
    rng = np.random.default_rng(stream("wm-batches", cfg["seed"]))
    val_rng = np.random.default_rng(stream("wm-validation", cfg["seed"]))
    val_indices = {
        h: val_rng.choice(v, min(len(v), cfg["validation_cases"]), replace=False)
        for h, v in val.starts.items()
    }
    horizons = cfg["horizons"]
    probs = np.asarray(cfg["horizon_weights"], dtype=float)
    probs = probs / probs.sum()
    weights = torch.tensor(cfg["feature_weights"], device=device, dtype=torch.float32)
    hw = weights.new_tensor(probs)
    start, best, best_at, bad, curve, elapsed, best_weights = (
        0,
        float("inf"),
        0,
        0,
        [],
        0.0,
        None,
    )
    if last.exists():
        state = torch.load(last, map_location="cpu", weights_only=True)
        if state["signature"] != sig:
            raise ValueError("World model resume parents or recipe changed")
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        scheduler.load_state_dict(state["scheduler"])
        rng.bit_generator.state = state["rng"]
        start, best, best_at, bad, curve, elapsed, best_weights = [
            state[k]
            for k in (
                "step",
                "best",
                "best_at",
                "bad",
                "curve",
                "elapsed",
                "best_weights",
            )
        ]
    until = min(stop_after, cfg["steps"]) if stop_after is not None else cfg["steps"]
    if until < start:
        raise ValueError("Requested stop precedes saved update")
    now = time.monotonic()
    with track_fit(
        out,
        job_type="single-trajectory-world",
        name=f"single-trajectory-{variant}-s{cfg['seed']}",
        config=inputs,
        total=cfg["steps"],
        signature=sig,
    ) as log:
        step = start
        should_stop = bad >= cfg["early_stop_patience"]
        for step in range(start + 1, until + 1) if not should_stop else ():
            model.train()
            h = int(rng.choice(horizons, p=probs))
            batch = train.get(
                train.sample(rng, h, cfg["batch"], cfg["moving_fraction"]), h, device
            )
            opt.zero_grad(set_to_none=True)
            loss, comp = _loss(model, batch, weights)
            loss.backward()
            grad = torch.nn.utils.clip_grad_norm_(
                model.parameters(), cfg["grad_clip"], error_if_nonfinite=True
            )
            opt.step()
            metrics = {
                "train/loss": float(loss.detach()),
                "train/horizon": h,
                "optimizer/grad_norm": float(grad),
                "optimizer/lr": opt.param_groups[0]["lr"],
                **{
                    f"train/{name}_mse": float(v)
                    for name, v in zip(
                        ("pusher", "block", "orientation"), comp, strict=True
                    )
                },
            }
            validation = (
                step == 1 or step % cfg["validation_every"] == 0 or step == cfg["steps"]
            )
            if validation:
                v, m = _validate(model, val, val_indices, device, weights, hw)
                if not np.isfinite(v):
                    raise FloatingPointError("Nonfinite validation rollout error")
                scheduler.step(v)
                if v < best:
                    best, best_at, bad = v, step, 0
                    best_weights = {
                        k: p.detach().cpu().clone()
                        for k, p in model.state_dict().items()
                    }
                else:
                    bad += 1
                metrics.update(m)
                metrics.update({"validation/loss": v, "selection/update": best_at})
            timed_out = time.monotonic() >= wall_deadline
            if log.due(step) or validation or timed_out or step == until:
                media = None
                if validation and (
                    step == 1
                    or step == cfg["steps"]
                    or step % (10 * cfg["validation_every"]) == 0
                ):
                    from .wm_report import training_preview

                    path = training_preview(
                        data,
                        model,
                        out / "previews" / f"validation_{step:06d}.gif",
                        cfg,
                    )
                    if path is not None:
                        media = {"validation/fixed_forecast": path}
                log.log(step, metrics, media=media)
                curve.append(dict(step=step, **metrics))
            should_stop = bad >= cfg["early_stop_patience"]
            if validation or timed_out or step == until:
                atomic_torch(
                    last,
                    {
                        "signature": sig,
                        "step": step,
                        "model": model.state_dict(),
                        "opt": opt.state_dict(),
                        "scheduler": scheduler.state_dict(),
                        "rng": rng.bit_generator.state,
                        "best_at": best_at,
                        "best": best,
                        "best_weights": best_weights,
                        "curve": curve,
                        "bad": bad,
                        "elapsed": elapsed + time.monotonic() - now,
                    },
                )
            if should_stop or timed_out:
                break
        if step < cfg["steps"] and not should_stop:
            log.status("paused")
            return False
        if best_weights is None:
            raise ValueError("No finite validation checkpoint")
        record = dict(
            **inputs,
            signature=sig,
            step=best_at,
            weights=best_weights,
            normalizer=data.norm.record,
        )
        atomic_torch(selected, record)
        ready = {
            "signature": sig,
            "variant": variant,
            "width": cfg["widths"][variant],
            "data_ids": data.ids,
            "contract": CONTRACT,
            "selected_sha256": file_hash(selected),
            "updates": step,
            "selected_update": best_at,
            "best_validation_loss": best,
            "stop_reason": "validation_plateau" if should_stop else "update_budget",
            "wall_seconds": elapsed + time.monotonic() - now,
            "curve": curve,
            "training_windows": {str(h): len(i) for h, i in train.starts.items()},
            "training_groups": len(train.groups),
            "training_episodes": train.episodes,
        }
        write_json(done, signed(ready))
        log.summary({"selection/update": best_at, "selection/validation_loss": best})
    return True


def train_models(data, out, config, *, device="cpu", stop_after=None):
    from .data import Pool

    if (
        not isinstance(data, Pool)
        or data.task != "pusht"
        or set(data.split) != {"train", "validation", "test"}
    ):
        raise ValueError("World fitting requires the expanded dynamics pool")
    cfg = wm_settings(config)
    out = Path(out)
    train, val = (Windows(data, s, cfg) for s in ("train", "validation"))
    deadline = (
        time.monotonic() + cfg["wall_seconds_per_invocation"]
        if cfg["wall_seconds_per_invocation"]
        else float("inf")
    )
    status = {}
    for v in cfg["widths"]:
        if time.monotonic() >= deadline:
            break
        status[v] = _fit_one(
            data, train, val, cfg, out / v, v, device, stop_after, deadline
        )
    return status


def load_teacher(data, checkpoint, device="cpu", dtype=torch.float64):
    checkpoint = Path(checkpoint)
    fit = checked(checkpoint.parent / "fit.json")
    if file_hash(checkpoint) != fit["selected_sha256"]:
        raise ValueError("Frozen weights checksum mismatch")
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if (
        state["contract"] != CONTRACT
        or state["data_ids"] != data.ids
        or state["normalizer"] != data.norm.record
        or state["signature"] != fit["signature"]
        or state["source"] != _fit_source()
    ):
        raise ValueError(
            "Frozen model state, software, data or normalization contract mismatch"
        )
    with torch.random.fork_rng(devices=[]):
        model = make_map(
            data, state["variant"], state["cfg"]["widths"][state["variant"]]
        ).to(dtype=dtype)
    model.load_state_dict(state["weights"])
    model.checkpoint_hash = fit["selected_sha256"]
    return model.to(device=device).eval().requires_grad_(False)
