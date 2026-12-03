"""Smooth deterministic maps of complete L=2 histories in fixed training coordinates."""

import os
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from rechunk.artifacts import digest, file_hash, read, write_json
from rechunk.models.dynamics import rotate_pair, tower

from .data import Data, pendulum_step
from .tracking import track_fit


class HistoryMap(nn.Module):
    def __init__(self, data, kind, width):
        super().__init__()
        self.task, self.kind, self.d = data.task, kind, data.obs_dim
        self.norm = data.norm
        if kind == "neural":
            self.net = tower(
                data.spec.history_dim + data.action_dim, width, data.spec.native_obs_dim
            )
        elif self.task == "pendulum_recovery" and kind in ("oracle", "structured"):
            # Physical coefficients are provided only to the explicitly privileged oracle.
            coefficients = [0.985, 0.981, 0.1] if kind == "oracle" else [0.0] * 3
            self.register_buffer("coef", torch.tensor(coefficients, dtype=torch.float64))
        else:
            raise ValueError(f"{kind} world model is unavailable for {self.task}")

    def forward(self, h, u):
        previous, current = h[..., : self.d], h[..., self.d : 2 * self.d]
        if self.kind == "neural":
            delta = self.net(torch.cat((h, u), dim=-1))
            pred = (
                torch.cat(
                    (
                        current[..., :4] + delta[..., :4],
                        rotate_pair(current[..., 4:6], delta[..., 4]),
                    ),
                    dim=-1,
                )
                if self.task == "pusht"
                else current + delta
            )
        else:
            theta = self.norm.decode_obs(current)
            velocity = (theta - self.norm.decode_obs(previous)) / 0.1
            next_velocity = (
                self.coef[0] * velocity
                + self.coef[1] * theta.sin()
                + self.coef[2] * self.norm.decode_action(u)
            )
            pred = self.norm.obs(theta + 0.1 * next_velocity)
        return torch.cat((current, pred, u), dim=-1)


def _windows(data, split, horizon):
    if split not in ("train", "validation"):
        raise ValueError("model pools use original train/validation only")
    histories, actions, observations, sources = [], [], [], []
    for eid in data.split[split]:
        ep = data.episode(eid)
        ts = np.arange(1, len(ep.obs) - horizon)
        if not len(ts):
            continue
        x, a = data.norm.obs(ep.obs), data.norm.action(ep.actions)
        histories.append(np.concatenate((x[ts - 1], x[ts], a[ts - 1]), axis=-1))
        times = ts[:, None] + np.arange(horizon)
        actions.append(a[times])
        observations.append(x[times + 1])
        sources.extend((int(eid), int(t)) for t in ts)
    if not sources:
        raise ValueError(f"no complete {horizon}-step {split} windows")
    return (
        *[torch.from_numpy(np.concatenate(z)) for z in (histories, actions, observations)],
        sources,
    )


def _path(model, h, a):
    rows = []
    for u in a.unbind(-2):
        h = model(h, u)
        rows.append(h)
    return torch.stack(rows, -2)


def _mse(model, h, a, target):
    return (_path(model, h, a)[..., model.d : 2 * model.d] - target).square().mean()


def _on_device(pool, device, dtype):
    return tuple(x.to(device=device, dtype=dtype) for x in pool[:3])


def _validation_mses(model, pools):
    with torch.no_grad():
        return [
            sum(
                _mse(model, *part).item() * len(part[0])
                for part in zip(*(x.split(512) for x in pool), strict=True)
            )
            / len(pool[0])
            for pool in pools
        ]


def _replay_curve(log, curve):
    best, best_at = float("inf"), None
    for row in curve:
        values = {"train/loss": row["loss"], "validation/loss": row["validation"]}
        for key in (
            "train/one_step_mse",
            "train/four_step_mse",
            "validation/one_step_mse",
            "validation/four_step_mse",
        ):
            if key in row:
                values[key] = row[key]
        if row["validation"] is not None and row["validation"] < best:
            best, best_at = row["validation"], row["step"]
        if best_at is not None:
            values.update({"selection/validation_loss": best, "selection/update": best_at})
        log.log(row["step"], values)


def _tracker(out, settings, signature):
    return track_fit(
        out,
        job_type="world-model",
        name=f"{settings['task']}-{settings['kind']}-s{settings['seed']}",
        config=settings,
        total=settings["steps"],
        signature=signature,
    )


def _forecast_media(log, data, model, step, horizon, tag, checkpoint_hash=None):
    if not log.wandb_enabled:
        return {}
    from .forecast_media import render_validation_forecast

    path = render_validation_forecast(
        data,
        model,
        log.directory / "media" / f"{tag}-{step:06}.gif",
        horizon=horizon,
        step=step,
        checkpoint_hash=checkpoint_hash,
    )
    return {f"forecast/{tag}": path}


def _log_selected(log, data, model, record, diagnostics):
    summary = {
        "fit/optimizer_updates": record["steps"],
        "fit/model_source": record["model_source"],
        "checkpoint/sha256": record["checkpoint_hash"],
        "data/training_episodes": len(record["training_episode_ids"]),
        "data/validation_episodes": len(record["validation_episode_ids"]),
        "jacobian/status": diagnostics["action_jacobian"]["status"],
    }
    if "selected_update" in record:
        summary.update(
            {
                "selection/update": record["selected_update"],
                "selection/validation_loss": record["best_validation_loss"],
            }
        )
    for row in diagnostics["forecasts"]:
        summary[f"forecast/h{row['horizon']}/windows"] = row["windows"]
        for stat in ("mean", "p95"):
            for name, val in row[stat].items():
                summary[f"forecast/{stat}/h{row['horizon']}/{name}"] = val
    for horizon in (1, 4):
        rows = [
            r["frobenius_error"]
            for r in diagnostics["action_jacobian"].get("rows", [])
            if r["horizon"] == horizon and r["frobenius_error"] is not None
        ]
        if rows:
            summary[f"jacobian/h{horizon}/mean_frobenius_error"] = float(np.mean(rows))
    design = record.get("design")
    if design is not None:
        summary["structured/design_rank"] = design["rank"]
        summary["structured/train_transitions"] = design["train_transitions"]
        if "velocity_mse" in design:
            summary["structured/train_velocity_mse"] = design["velocity_mse"]
        for col, val in zip(design["columns"], design["coefficients"], strict=True):
            summary[f"structured/coefficient/{col}"] = float(val)
        for i, val in enumerate(design["singular_values"]):
            summary[f"structured/design_singular_value_{i + 1}"] = float(val)
    media = _forecast_media(
        log,
        data,
        model,
        record.get("selected_update", 0),
        max(record["horizon_panel"]),
        "selected_validation",
        record["checkpoint_hash"],
    )
    log.summary(summary, media=media)


def _atomic_torch(path, value):
    with tempfile.NamedTemporaryFile(mode="wb", dir=path.parent, delete=False) as handle:
        try:
            torch.save(value, handle)
            handle.flush()
            os.fsync(handle.fileno())
        except BaseException:
            os.unlink(handle.name)
            raise
    os.replace(handle.name, path)


def _weights(model):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def _structured(data, model):
    designs, targets = [], []
    for eid in data.split["train"]:
        ep = data.episode(eid)
        theta = ep.obs[:, 0]
        omega = np.diff(theta) / data.spec.dt
        designs.append(
            np.column_stack((omega[:-1], np.sin(theta[1:-1]), ep.actions[1 : len(theta) - 1, 0]))
        )
        targets.append(omega[1:])
    x, y = np.concatenate(designs), np.concatenate(targets)
    scale = np.linalg.norm(x, axis=0)
    if np.any(scale == 0):
        raise ValueError("no excitation for a required structured design column")
    coeff, _, rank, spectra = np.linalg.lstsq(x / scale, y, rcond=None)
    coeff /= scale
    with torch.no_grad():
        model.coef.copy_(model.coef.new_tensor(coeff))
    return dict(
        columns=["inferred_omega", "sin(theta)", "applied_torque"],
        column_l2=scale,
        singular_values=spectra,
        rank=int(rank),
        coefficients=coeff,
        velocity_mse=float(np.mean((x @ coeff - y) ** 2)),
        train_transitions=len(y),
        response="omega_next from measured angle differences",
        known_dt=data.spec.dt,
    )


def _settings(data, kind, config, seed):
    if kind not in ("neural", "oracle", "structured") or (
        data.task == "pusht" and kind != "neural"
    ):
        raise ValueError(f"unsupported world model {kind!r} for {data.task}")
    steps = int(config.get("wm_steps", 5000)) if kind == "neural" else 0
    effective = dict(
        schema=1,
        kind=kind,
        seed=int(seed),
        task=data.task,
        **data.ids,
        width=int(config.get("wm_width", 256)) if kind == "neural" else 0,
        steps=steps,
        batch=int(config.get("wm_batch", 256)) if kind == "neural" else 0,
        learning_rate=float(config.get("wm_lr", 3e-4)) if kind == "neural" else 0,
        validate_every=int(config.get("wm_val_every", max(1, min(250, steps // 5))))
        if steps
        else 0,
        jacobian_cases=int(config.get("wm_jacobian_cases", 32)),
        horizon_panel=[1, 4, 8, 16] if data.task != "pusht" else [1, 4, 8, 12, 16, 20, 24, 28],
    )
    if (
        kind == "neural"
        and min(
            steps,
            effective["width"],
            effective["batch"],
            effective["validate_every"],
            effective["learning_rate"],
        )
        <= 0
    ):
        raise ValueError("neural training settings must be positive")
    if effective["jacobian_cases"] < 1:
        raise ValueError("expected at least one post-training derivative diagnostic case")
    return effective


def _fit_network(data, model, pools, validation, settings, signature, device, out, stop_after, log):
    steps, period = settings["steps"], settings["validate_every"]
    model.to(device=device, dtype=torch.float32)
    train = [_on_device(p, "cpu", torch.float32) for p in pools]
    val = [_on_device(p, device, torch.float32) for p in validation]
    opt = torch.optim.Adam(model.parameters(), lr=settings["learning_rate"])
    streams = [
        torch.Generator().manual_seed(x)
        for x in np.random.SeedSequence([settings["seed"], 13271]).generate_state(2).tolist()
    ]
    start, best, best_at, curve, elapsed, best_weights = 0, float("inf"), None, [], 0.0, None
    last = out / "last.pt"
    if last.exists():
        saved = torch.load(last, map_location="cpu", weights_only=True)
        if saved["signature"] != signature:
            raise ValueError("world model resume configuration/inputs changed")
        model.load_state_dict(saved["model"])
        opt.load_state_dict(saved["optimizer"])
        for rng, state in zip(streams, saved["rng"], strict=True):
            rng.set_state(state)
        start, best, best_at, curve, elapsed, best_weights = [
            saved[k] for k in ("step", "best_score", "best_step", "curve", "elapsed", "best_model")
        ]
        _replay_curve(log, curve)
    until = min(stop_after if stop_after is not None else steps, steps)
    media_every = period * max(1, (steps + 4 * period - 1) // (4 * period))
    then = time.monotonic()
    for step in range(start + 1, until + 1):
        model.train()
        opt.zero_grad(set_to_none=True)
        component_mses = []
        loss = 0.0
        for rng, pool in zip(streams, train, strict=True):
            indices = torch.randint(len(pool[0]), (settings["batch"],), generator=rng)
            mse = _mse(model, *(x[indices].to(device) for x in pool))
            component_mses.append(mse.detach())
            loss += 0.5 * mse
        if not torch.isfinite(loss):
            raise FloatingPointError(f"nonfinite world-model loss at {step}")
        loss.backward()
        opt.step()
        validate = step % period == 0 or step == steps
        if log.due(step) or validate or step == until:
            one, four = (v.item() for v in component_mses)
            values = {
                "train/loss": loss.item(),
                "train/one_step_mse": one,
                "train/four_step_mse": four,
                "optimizer/learning_rate": opt.param_groups[0]["lr"],
            }
            media = {}
            if validate:
                model.eval()
                val_one, val_four = _validation_mses(model, val)
                score = 0.5 * val_one + 0.5 * val_four
                curve.append(
                    dict(
                        step=step,
                        loss=values["train/loss"],
                        validation=score,
                        **{
                            "train/one_step_mse": one,
                            "train/four_step_mse": four,
                            "validation/one_step_mse": val_one,
                            "validation/four_step_mse": val_four,
                        },
                    )
                )
                if np.isfinite(score) and score < best:
                    best, best_at, best_weights = score, step, _weights(model)
                values.update(
                    {
                        "validation/loss": score,
                        "validation/one_step_mse": val_one,
                        "validation/four_step_mse": val_four,
                        "selection/validation_loss": best,
                        "selection/update": best_at,
                    }
                )
                if step == period or step % media_every == 0 or step == steps:
                    media = _forecast_media(
                        log, data, model, step, max(settings["horizon_panel"]), "validation"
                    )
            log.log(step, values, media=media)
        if step % period == 0 or step == until:
            _atomic_torch(
                last,
                dict(
                    signature=signature,
                    step=step,
                    model=_weights(model),
                    optimizer=opt.state_dict(),
                    rng=[r.get_state() for r in streams],
                    best_model=best_weights,
                    best_score=best,
                    best_step=best_at,
                    curve=curve,
                    elapsed=elapsed + time.monotonic() - then,
                ),
            )
    if until < steps:
        return None
    if best_weights is None:
        raise FloatingPointError("no finite validation checkpoint")
    model.load_state_dict(best_weights)
    return dict(
        selected_update=best_at,
        best_validation_loss=best,
        validation_curve=curve,
        optimization_wall_seconds=elapsed + time.monotonic() - then,
    )


def _physical_jacobians(data, model, number, device):
    if data.task != "pendulum_recovery":
        return dict(
            status="not_measured", reason="contact simulator requires verified branch derivatives"
        )
    # Oracle derivatives are never training signals or model-selection data.
    cases = [(eid, t) for eid in data.split["validation"] for t in data.model_times(eid, 4)]
    picks = np.linspace(0, len(cases) - 1, min(len(cases), number), dtype=int)
    rows = []
    for i in picks:
        eid, t = cases[i]
        h = data.history(eid, t)
        for j in (1, 4):
            cmds = data.norm.action(data.episode(eid).actions[t : t + j])
            h_tensor = torch.as_tensor(h, dtype=torch.float64, device=device)

            def model_end(a):
                return _path(model, h_tensor, a)[-1]

            learned = (
                torch.func.jacfwd(model_end)(h_tensor.new_tensor(cmds))
                .detach()
                .cpu()
                .numpy()
                .reshape(3, j)
            )

            def physical_end(a):
                state = data.ep_state(eid, t)
                for command in data.norm.decode_action(a):
                    prev = state
                    state = pendulum_step(state, command)
                return np.r_[data.norm.obs(prev[:1]), data.norm.obs(state[:1]), a[-1]]

            shifts = np.eye(j).reshape(j, j, 1) * 1e-5
            exact_fd = np.stack(
                [(physical_end(cmds + du) - physical_end(cmds - du)) / (2e-5) for du in shifts], -1
            )
            rows.append(
                dict(
                    episode_id=eid,
                    t=t,
                    horizon=j,
                    frobenius_error=float(np.linalg.norm(learned - exact_fd)),
                    physical_jacobian_norm=float(np.linalg.norm(exact_fd)),
                )
            )
    return dict(
        status="measured_post_selection",
        split="validation",
        source="independent central differences of native simulator",
        coordinates="normalized full terminal history wrt normalized commands",
        finite_difference_step=1e-5,
        rows=rows,
    )


def _forecast_diagnostics(data, model, settings, device):
    model = model.to(device=device, dtype=torch.float64).eval().requires_grad_(False)
    rows = []
    with torch.no_grad():
        for horizon in settings["horizon_panel"]:
            h, a, target, ids = _windows(data, "validation", horizon)
            parts = []
            for starts, actions in zip(h.split(256), a.split(256), strict=True):
                pred = _path(
                    model,
                    starts.to(device=device, dtype=torch.float64),
                    actions.to(device=device, dtype=torch.float64),
                )
                parts.append(pred[:, -1].cpu().numpy())
            forecast = np.concatenate(parts)
            truth = target[:, -1].numpy()
            encoded = forecast[:, model.d : 2 * model.d]
            native, real = data.norm.decode_obs(encoded), data.norm.decode_obs(truth)
            errors = {"normalized_observation_rms": np.sqrt(((encoded - truth) ** 2).mean(axis=-1))}
            if data.task == "pusht":
                da = native[:, 4] - real[:, 4]
                errors.update(
                    pusher_px=np.linalg.norm(native[:, :2] - real[:, :2], axis=1),
                    block_px=np.linalg.norm(native[:, 2:4] - real[:, 2:4], axis=1),
                    angle_deg=np.abs(np.rad2deg(np.arctan2(np.sin(da), np.cos(da)))),
                )
            else:
                previous = data.norm.decode_obs(forecast[:, :1])[:, 0]
                omega = (native[:, 0] - previous) / data.spec.dt
                actual = np.array([data.ep_state(e, t + horizon)[1] for e, t in ids])
                errors.update(
                    angle_rad=np.abs(native[:, 0] - real[:, 0]), omega_rad_s=np.abs(omega - actual)
                )
            rows.append(
                dict(
                    horizon=horizon,
                    windows=len(ids),
                    sources=digest(ids),
                    mean={k: float(v.mean()) for k, v in errors.items()},
                    p95={k: float(np.quantile(v, 0.95)) for k, v in errors.items()},
                )
            )
    return dict(
        split="validation",
        origin="original_demonstration_commands",
        forecasts=rows,
        action_jacobian=_physical_jacobians(data, model, settings["jacobian_cases"], device),
    )


def fit_model(data, kind, config, seed, out, device="cpu", *, stop_after=None):
    """Fit/select using original data; stop_after is an optimizer-boundary resume hook."""
    if type(data) is not Data:
        raise TypeError("world models require canonical original geometric data")
    data.check_lineage()
    settings = _settings(data, kind, config, seed)
    signature = digest(settings)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    checkpoint, receipt = out / "model.pt", out / "manifest.json"
    if receipt.exists():
        old = read(receipt)
        if (
            old["signature"] != signature
            or old["checkpoint_hash"] != file_hash(checkpoint)
            or old["diagnostics_hash"] != file_hash(out / "diagnostics.json")
        ):
            raise ValueError("completed world model inputs, settings or outputs changed")
        return checkpoint
    with _tracker(out, settings, signature) as log:
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(
                int(np.random.SeedSequence([seed, 17071]).generate_state(1)[0])
            )
            model = HistoryMap(data, kind, settings["width"])
        train = [_windows(data, "train", j) for j in (1, 4)]
        val = [_windows(data, "validation", j) for j in (1, 4)]
        fit = {}
        if kind == "neural":
            fit = _fit_network(
                data, model, train, val, settings, signature, device, out, stop_after, log
            )
            if fit is None:
                log.status("interrupted")
                return out / "last.pt"
        elif kind == "structured":
            fit["design"] = _structured(data, model)
        pools = {
            split: {
                str(j): dict(count=len(p[-1]), source_hash=digest(p[-1]))
                for j, p in zip((1, 4), pools_, strict=True)
            }
            for split, pools_ in (("train", train), ("validation", val))
        }
        diagnostics = _forecast_diagnostics(data, model, settings, device)
        write_json(out / "diagnostics.json", diagnostics)
        _atomic_torch(
            checkpoint, dict(settings=settings, signature=signature, weights=_weights(model))
        )
        record = dict(
            signature=signature,
            **settings,
            **fit,
            pools=pools,
            checkpoint_hash=file_hash(checkpoint),
            diagnostics_hash=file_hash(out / "diagnostics.json"),
            model_source={
                "oracle": "known_plant",
                "structured": "fitted_original_demonstrations",
                "neural": "fitted_original_demonstrations",
            }[kind],
            support_required=kind != "oracle",
            status="completed",
            device=str(device),
            training_dtype="float32" if kind == "neural" else "float64",
            evaluation_dtype="float64",
            loss="0.5*one-step normalized observation MSE + 0.5*complete four-step mean normalized observation MSE"
            if kind == "neural"
            else None,
            selection="lowest original-validation training-form loss, earliest exact tie"
            if kind == "neural"
            else None,
            training_episode_ids=data.split["train"] if kind != "oracle" else [],
            validation_episode_ids=data.split["validation"],
            torch_version=str(torch.__version__),
        )
        write_json(receipt, record)
        _log_selected(log, data, model, record, diagnostics)
        return checkpoint


def load_model(data, path, device="cpu", dtype=torch.float64):
    path = Path(path)
    if path.is_dir():
        path = path / "model.pt"
    record = read(path.parent / "manifest.json")
    if record.get("status") != "completed" or record["checkpoint_hash"] != file_hash(path):
        raise ValueError("invalid or unverified geometric world model checkpoint")
    weights = torch.load(path, map_location="cpu", weights_only=True)
    cfg = weights["settings"]
    if (
        digest(cfg) != weights["signature"]
        or record["signature"] != weights["signature"]
        or cfg["task"] != data.task
        or any(cfg[k] != v or record[k] != v for k, v in data.ids.items())
    ):
        raise ValueError("world model task, coordinates or dataset lineage mismatch")
    with torch.random.fork_rng(devices=[]):
        module = HistoryMap(data, cfg["kind"], cfg["width"]).to(dtype=dtype)
    module.load_state_dict(weights["weights"])
    module.checkpoint_hash = record["checkpoint_hash"]
    return module.to(device=device).eval().requires_grad_(False)


def log_saved_model(data, path, *, device="cpu"):
    """Mirror original fit measurements and selected-checkpoint validation predictions."""
    path = Path(path)
    if path.is_dir():
        path = path / "model.pt"
    model = load_model(data, path, device)
    out = path.parent
    record = read(out / "manifest.json")
    if file_hash(out / "diagnostics.json") != record["diagnostics_hash"]:
        raise ValueError("world model diagnostics changed since fitting")
    settings = torch.load(path, map_location="cpu", weights_only=True)["settings"]
    with _tracker(out, settings, record["signature"]) as log:
        _replay_curve(log, record.get("validation_curve", []))
        _log_selected(log, data, model, record, read(out / "diagnostics.json"))
    return path
