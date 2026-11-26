"""Fit only on complete training episodes. All validation cohorts are fixed at launch."""

import os
from pathlib import Path
import signal
import tempfile
import time

import numpy as np
import torch
from torch.nn import functional as F

from rechunk.artifacts import digest, file_hash, read, write_json
from rechunk.data import Dataset
from .dynamics import LinearToy, Reference, StateMLP, rollout, tensor
from .visual import DINO_ID, DINO_REV, VisualPredictor, sigreg


def lineage(ds):
    return {
        "dataset_hash": ds.dataset_hash,
        "split_hash": ds.split_hash,
        "normalizer_hash": ds.norm_hash,
    }


def check_original(ds):
    if not isinstance(ds, Dataset) or ds.meta["source_kind"] != "original_demonstrations":
        raise ValueError("a canonical original demonstration dataset is required")


def configure(cfg):
    defaults = dict(
        family="state",
        L=2,
        width=256,
        latent_dim=64,
        rollout=2,
        warmup_steps=0,
        seed=19,
        steps=20000,
        batch_size=256,
        lr=0.0003,
        val_every=500,
        val_cases=128,
        val_horizon=10,
        device="cpu",
        patience=0,
        min_steps=0,
        sigreg_projections=128,
        sigreg_weight=0.09,
        probabilistic=False,
    )
    return {**defaults, **cfg}


def make_model(task, cfg):
    family = cfg["family"]
    if family == "linear":
        if task == "pusht":
            raise ValueError("linear baseline is a toy-specific reference")
        return LinearToy(task, cfg["L"])
    if family in ("lewm", "dino"):
        return VisualPredictor(task, cfg["L"], cfg["width"], cfg["latent_dim"], family)
    if family in ("ensemble", "state", "state_mlp", "state_ensemble"):
        return StateMLP(task, cfg["L"], cfg["width"], cfg["probabilistic"])
    raise ValueError(f"unknown world-model family {family}")


def atomic_torch(path, record):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        torch.save(record, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(f.name, path)


class Windows:
    """Aggregate arrays once. The last eligible anchor always has a measured successor."""

    def __init__(self, ds, ids, L, horizon, *, fitting):
        self.episodes = []
        tables = []
        for eid in ids:
            if fitting:
                ds.require_train(eid)
            ep = ds.episode(eid)
            first = len(self.episodes)
            self.episodes.append(ep)
            if len(ep.obs) > horizon:
                times = np.arange(len(ep.obs) - horizon)
                tables.append(np.column_stack((np.full_like(times, first), times)))
        if not tables:
            raise ValueError(f"no complete {horizon}-step windows")
        self.table = np.concatenate(tables)
        self.norm = ds.norm
        self.L = L
        self.horizon = horizon
        pairs = np.cumsum([0] + [len(e.obs) for e in self.episodes[:-1]])
        self.index = pairs[self.table[:, 0]] + self.table[:, 1]
        self.obs = np.concatenate([self.norm.obs(e.obs).astype("float32") for e in self.episodes])
        self.action = np.concatenate(
            [self.norm.action(e.actions).astype("float32") for e in self.episodes]
        )
        self.ctx = self.table[:, 1, None] + np.arange(1 - L, 1)
        self.real = self.ctx >= 0
        self.ctx = self.ctx.clip(min=0) + pairs[self.table[:, 0], None]

    def batch(self, selections, horizon, model, visual):
        start = self.index[selections]
        context = self.ctx[selections]
        h = np.concatenate(
            (
                self.obs[context].reshape(len(start), -1),
                (self.action[context[:, :-1]] * self.real[selections, :-1, None]).reshape(
                    len(start), -1
                ),
            ),
            1,
        )
        times = start[:, None] + np.arange(horizon)
        images = None
        if visual:
            samples = self.table[selections]
            images = np.stack(
                [
                    self.episodes[i].images[np.arange(t - self.L + 1, t + horizon + 1).clip(min=0)]
                    for i, t in samples
                ]
            )
        return (
            tensor(h, model.origin),
            tensor(self.action[times], model.origin),
            tensor(self.obs[times + 1], model.origin),
            images,
        )


def _prediction_loss(model, h, a, y, images):
    """Mean native-step predictive objective, before auxiliary losses or regularization."""
    if isinstance(model, VisualPredictor):
        # Reference latents are computed per frame. Only initial frames and issued
        # commands enter the predictor, including when its rollout is scored on validation.
        z_all = model.encode(images)
        z = z_all[:, : model.L]
        prev = h[..., model.d * model.L :]
        preds = []
        for cmd in a.unbind(1):
            zn = model.predict_z(z, prev, cmd)
            preds.append(zn)
            z = torch.cat((z[:, 1:], zn[:, None]), 1)
            prev = torch.cat((prev, cmd), -1)[..., 2:] if model.L > 1 else prev
        return F.mse_loss(torch.stack(preds, 1), z_all[:, model.L :]), z_all

    ctx = model.start(h)
    losses = []
    for j, cmd in enumerate(a.unbind(1)):
        loss, ctx = model.loss_and_advance(ctx, cmd, y[:, j])
        losses.append(loss)
    return torch.stack(losses).mean(), None


def _train_step(model, h, a, y, images, cfg):
    prediction_loss, z_all = _prediction_loss(model, h, a, y, images)
    if z_all is None:
        return prediction_loss, {}
    reg = (
        sigreg(z_all, cfg["sigreg_projections"])
        if model.family == "lewm"
        else prediction_loss.new_zeros(())
    )
    # This separate readout objective cannot update the image encoder or dynamics.
    target = torch.cat((h[:, : model.d * model.L].reshape(len(h), model.L, model.d), y), 1)
    probe_loss = F.mse_loss(model.decode(z_all.detach()), target)
    return prediction_loss + cfg["sigreg_weight"] * reg + probe_loss, {
        "latent_mse": float(prediction_loss.detach()),
        "sigreg": float(reg.detach()),
        "real_frame_readout_loss": float(probe_loss.detach()),
        "embedding_std": float(z_all.detach().std(0, unbiased=False).mean()),
    }


@torch.no_grad()
def _matching_validation_loss(model, windows, selected, cfg, horizon):
    # The selection cohort is fixed. If configured supervision extends beyond its
    # forecast horizon, retain only anchors with measured successors through that horizon.
    if horizon > windows.horizon:
        selected = [
            i
            for i in selected
            if windows.table[i, 1] + horizon < len(windows.episodes[windows.table[i, 0]].obs)
        ]
    n = len(selected)
    total = 0.0
    batch_size = min(64, cfg["batch_size"])
    for begin in range(0, n, batch_size):
        ids = selected[begin : begin + batch_size]
        inputs = windows.batch(ids, horizon, model, isinstance(model, VisualPredictor))
        loss, _ = _prediction_loss(model, *inputs)
        total += float(loss) * len(ids)
    return {
        "validation_prediction_loss": total / n if n else None,
        "validation_prediction_windows": n,
        "validation_prediction_transitions": n * horizon,
    }


@torch.no_grad()
def validate(model, windows, selected, cfg, *, prediction_horizon=None):
    model.eval()
    hzn = windows.horizon
    rows = []
    pose_squared_sum = 0.0
    for ids in np.array_split(
        selected, max(1, int(np.ceil(len(selected) / min(64, cfg["batch_size"]))))
    ):
        h, a, y, img = windows.batch(ids, hzn, model, isinstance(model, VisualPredictor))
        ctx = model.start(h, None if img is None else img[:, : model.L])
        traj = rollout(model, ctx, a)
        preds = torch.stack([model.current(c.h) for c in traj], 1)
        squared = (y - preds).square().mean(-1)
        errors = squared.sqrt()
        if prediction_horizon is not None:
            pose_squared_sum += float(squared.sum(dtype=torch.float64))
        rows.extend(errors.cpu().numpy().tolist())
    avg = np.asarray(rows).mean(0)
    result = {
        "terminal_rms": float(avg[-1]),
        "rms_by_horizon": avg.tolist(),
        "score": float(avg.mean()),
    }
    if prediction_horizon is not None:
        result.update(
            _matching_validation_loss(model, windows, selected, cfg, prediction_horizon),
            validation_pose_mse=pose_squared_sum / (len(selected) * hzn),
            validation_pose_horizon=hzn,
            validation_pose_windows=len(selected),
        )
    return result


def diagnostic_model(ds, name, L=2):
    check_original(ds)
    if name != "linear":
        if name not in ("velocity", "exact", "persistence") or (
            ds.task == "pusht" and name == "exact"
        ):
            raise ValueError("invalid reference")
        return Reference(ds, name, L).eval()
    model = LinearToy(ds.task, L)
    if ds.task == "pusht":
        raise ValueError("linear reference available for toy only")
    design, delta = [], []
    for eid in ds.split["train"]:
        ds.require_train(eid)
        ep = ds.episode(eid)
        o = ds.norm.obs(ep.obs.astype(np.float64))
        a = ds.norm.action(ep.actions[:-1].astype(np.float64))
        design.append(np.column_stack((o[:-1], a, np.ones(len(a)))))
        delta.append(np.diff(o, axis=0))
    X = np.vstack(design)
    beta, resid, rank, s = np.linalg.lstsq(X, np.vstack(delta), rcond=None)
    model.coef.copy_(tensor(beta))
    model.fit_report = {
        "rank": int(rank),
        "features": X.shape[1],
        "condition": float(s[0] / s[-1]),
        "singular_values": s.tolist(),
        "rows": len(X),
    }
    model.lineage = lineage(ds)
    return model


def train(ds, cfg, out_dir):
    check_original(ds)
    cfg = dict(cfg)
    tracking = cfg.pop("wandb", None)
    cfg = configure(cfg)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    signature = digest({"config": cfg, **lineage(ds)})
    manifest = out / "training.json"
    if manifest.exists():
        done = read(manifest)
        if done["signature"] != signature:
            raise ValueError("a different world model already occupies this path")
        if done["status"] == "completed":
            if file_hash(out / "selected.pt") != done["checkpoint_hash"]:
                raise ValueError("completed world-model checkpoint checksum mismatch")
            return out / "selected.pt"
    base = {
        "config": cfg,
        "config_hash": digest(cfg),
        "signature": signature,
        "task": ds.task,
        **lineage(ds),
    }
    write_json(manifest, {**base, "status": "running"})
    started = time.perf_counter()
    if cfg["family"] in ("ensemble", "state_ensemble"):
        members = []
        for m in range(5):
            sub = {**cfg, "family": "state", "seed": cfg["seed"] + m, "bootstrap": True}
            if tracking is not None:
                sub["wandb"] = tracking
            path = train(ds, sub, out / f"member_{m}")
            run = read(path.parent / "training.json")
            members.append(
                {
                    "path": str(path.relative_to(out)),
                    "hash": file_hash(path),
                    "score": run["best_score"],
                }
            )
        winner = min(range(5), key=lambda i: members[i]["score"])
        atomic_torch(out / "selected.pt", {**base, "members": members, "selected": winner})
        result = {
            "members": members,
            "selected_member": winner,
            "best_score": members[winner]["score"],
        }
    elif cfg["family"] == "linear":
        m = diagnostic_model(ds, "linear", cfg["L"])
        atomic_torch(out / "selected.pt", {**base, "model": m.state_dict()})
        result = m.fit_report
    else:
        from .wandb_tracking import track_world_model

        with track_world_model(ds, cfg, out, signature, tracking) as tracker:
            result = _fit(ds, cfg, out, base, tracker)
            if tracker is not None:
                tracker.finish_metrics(result)
    write_json(
        manifest,
        {
            **base,
            **result,
            "status": "completed",
            "wall_seconds": time.perf_counter() - started,
            "checkpoint_hash": file_hash(out / "selected.pt"),
        },
    )
    return out / "selected.pt"


def _log_validation(tracker, step, row, model):
    # Media rendering or SDK code can sample torch RNG. Keep the update stream
    # identical on either side of the checkpoint boundary, including after resume.
    devices = [model.origin.device] if model.origin.is_cuda else []
    with torch.no_grad(), torch.random.fork_rng(devices=devices):
        model.eval()
        tracker.log_validation(step, row, model)


def _fit(ds, cfg, out, base, tracker=None):
    torch.manual_seed(cfg["seed"])
    rng = np.random.default_rng(cfg["seed"])
    ids = list(ds.split["train"])
    if cfg.get("bootstrap"):
        ids = rng.choice(ids, len(ids), replace=True).tolist()
    model = make_model(ds.task, cfg).to(cfg["device"])
    windows = Windows(ds, ids, cfg["L"], cfg["rollout"], fitting=True)
    val = Windows(ds, ds.split["validation"], cfg["L"], cfg["val_horizon"], fitting=False)
    selected = np.random.default_rng(774).choice(
        len(val.table), min(cfg["val_cases"], len(val.table)), replace=False
    )
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=cfg["lr"])
    best = float("inf")
    start = 0
    log = []
    selected_step = 0
    last = out / "resume.pt"
    if last.exists():
        weights = torch.load(last, weights_only=False, map_location="cpu")
        if weights["signature"] != base["signature"] or weights["episode_sample"] != ids:
            raise ValueError("resume configuration or training-episode sample changed")
        model.load_state_dict(weights["model"])
        optimizer.load_state_dict(weights["optimizer"])
        rng.bit_generator.state = weights["rng"]
        torch.set_rng_state(weights["torch_rng"])
        if weights["cuda_rng"] is not None:
            torch.cuda.set_rng_state_all(weights["cuda_rng"])
        start, best, selected_step, log = (
            weights[k] for k in ("step", "best_score", "selected_step", "curve")
        )
    stop_requested = []

    def stop(*_):
        stop_requested.append(True)

    old_handlers = {s: signal.signal(s, stop) for s in (signal.SIGTERM, signal.SIGUSR1)}
    visual = isinstance(model, VisualPredictor)

    def reached_patience(step):
        return bool(
            cfg["patience"] and step >= cfg["min_steps"] and step - selected_step >= cfg["patience"]
        )

    try:
        if tracker is not None and log and "train_prediction_loss" in log[-1]:
            _log_validation(tracker, start, log[-1], model)
        # A failed upload or termination can interrupt a durable early-stop step.
        last_step = start if start and reached_patience(start) else cfg["steps"]
        for step in range(start + 1, last_step + 1):
            model.train()
            sample = rng.integers(len(windows.table), size=cfg["batch_size"])
            hzn = 1 if step <= cfg["warmup_steps"] else cfg["rollout"]
            h, a, y, images = windows.batch(sample, hzn, model, visual)
            loss, metrics = _train_step(model, h, a, y, images, cfg)
            if not torch.isfinite(loss):
                raise ValueError(f"non-finite training objective at {step}")
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            if (
                step in (1, cfg["steps"], max(1, cfg["steps"] // 2))
                or step % cfg["val_every"] == 0
                or stop_requested
            ):
                val_metrics = validate(
                    model,
                    val,
                    selected,
                    cfg,
                    prediction_horizon=hzn if tracker is not None else None,
                )
                row = {"step": step, "loss": float(loss.detach()), **metrics, **val_metrics}
                if tracker is not None:
                    kind = (
                        "latent_mse"
                        if visual
                        else (
                            "state_nll_without_constants"
                            if model.probabilistic
                            else "normalized_pose_mse"
                        )
                    )
                    row.update(
                        prediction_loss_kind=kind,
                        train_prediction_loss=row["latent_mse"] if visual else row["loss"],
                        prediction_horizon=hzn,
                        train_prediction_windows=len(h),
                        train_prediction_transitions=len(h) * hzn,
                    )
                    if visual:
                        row["sigreg_weighted"] = cfg["sigreg_weight"] * row["sigreg"]
                log.append(row)
                snap = {**base, "model": model.state_dict(), "step": step}
                if val_metrics["score"] < best:
                    best = val_metrics["score"]
                    selected_step = step
                    atomic_torch(out / "selected.pt", snap)
                if step in (1, max(1, cfg["steps"] // 2)):
                    atomic_torch(out / f"step_{step}.pt", snap)
                atomic_torch(
                    last,
                    {
                        **snap,
                        "optimizer": optimizer.state_dict(),
                        "scheduler": None,
                        "ema": None,
                        "targets": step * cfg["batch_size"],
                        "episode_sample": ids,
                        "rng": rng.bit_generator.state,
                        "torch_rng": torch.get_rng_state(),
                        "cuda_rng": torch.cuda.get_rng_state_all()
                        if model.origin.is_cuda
                        else None,
                        "best_score": best,
                        "selected_step": selected_step,
                        "curve": log,
                    },
                )
                write_json(out / "curve.json", log)
                if tracker is not None:
                    _log_validation(tracker, step, row, model)
                if stop_requested:
                    raise SystemExit(
                        "world model saved at optimizer boundary; rerun identical stage to resume"
                    )
                if reached_patience(step):
                    break
    finally:
        for sig, old in old_handlers.items():
            signal.signal(sig, old)
    return {
        "selected_step": selected_step,
        "best_score": best,
        "final_step": log[-1]["step"],
        "episode_sample": ids,
        "validation_cases": val.table[selected].tolist(),
        "validation_episode_index": list(ds.split["validation"]),
        "encoder": (
            {"model": DINO_ID, "revision": DINO_REV, "pretraining": "generic DINOv2 LVD-142M"}
            if cfg["family"] == "dino"
            else "scratch"
        ),
    }


def load_predictor(path, device="cpu"):
    path = Path(path)
    record = torch.load(path, map_location="cpu", weights_only=False)
    if "members" in record:
        members = []
        for entry in record["members"]:
            p = path.parent / entry["path"]
            if file_hash(p) != entry["hash"]:
                raise ValueError("ensemble member checksum mismatch")
            members.append(load_predictor(p, device))
        model = members[record["selected"]]
        # A regular list avoids registering the model itself as a child module.
        model.ensemble_members = members
        model.member_checkpoint_hash = model.checkpoint_hash
    else:
        model = make_model(record["task"], record["config"])
        model.load_state_dict(record["model"])
    model.checkpoint_hash = file_hash(path)
    model.training_config = record["config"]
    model.lineage = {k: record[k] for k in ("dataset_hash", "split_hash", "normalizer_hash")}
    return model.to(device).requires_grad_(False).eval()
