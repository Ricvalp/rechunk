import copy
import hashlib
import json
import os
import platform
import random
import signal
import subprocess
import threading
import time
from pathlib import Path

import numpy as np
import torch

from .network import TemporalUNet, train_loss
from .records import (
    Anchors,
    data_ids,
    file_digest,
    load_labels,
    make_batch,
    reject_evaluation_path,
    require_original,
    verify_ids,
)
from .sampling import FrozenPolicy, build_chains, model_digest, read_completed, write_json


DEFAULTS = dict(
    method="W0",
    H=16,
    K=4,
    L=2,
    M=8,
    seed=0,
    steps=10000,
    batch_size=64,
    width=64,
    device="cpu",
    lr=0.0003,
    ema_decay=0.995,
    weight_decay=1e-6,
    sigma_c=0.1,
    synthetic_fraction=0.25,
    bank_refresh=1000,
    bank_batch=64,
    checkpoint_interval=500,
    diffusion_steps=100,
    clip_grad=5.0,
)


def resolved(cfg):
    cfg = {**DEFAULTS, **cfg}
    if cfg["method"] not in ("W0", "F", "R", "F+C", "R+C", "R+E", "DP"):
        raise ValueError("unknown policy method")
    positive = (
        "H",
        "K",
        "L",
        "M",
        "steps",
        "width",
        "batch_size",
        "bank_refresh",
        "bank_batch",
        "checkpoint_interval",
        "diffusion_steps",
    )
    if any(type(cfg[k]) is not int or cfg[k] < 1 for k in positive):
        raise ValueError("horizons, widths and training counts must be positive integers")
    if (
        cfg["H"] <= cfg["K"]
        or not 0 < cfg["synthetic_fraction"] < 1
        or not 0 <= cfg["ema_decay"] < 1
    ):
        raise ValueError("invalid policy horizon, synthetic fraction, or EMA decay")
    if cfg["method"] == "DP" and cfg["M"] > cfg["diffusion_steps"]:
        raise ValueError("too many DDIM evaluations")
    return cfg


def revision():
    def git(*args):
        return subprocess.check_output(["git", *args], stderr=subprocess.DEVNULL, text=True).strip()

    try:
        return {
            "git_revision": git("rev-parse", "HEAD"),
            "git_dirty": bool(git("status", "--porcelain")),
        }
    except (OSError, subprocess.CalledProcessError):
        return {"git_revision": None, "git_dirty": None}


def torch_save(path, obj):
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    try:
        with tmp.open("wb") as f:
            torch.save(obj, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _observe(callback, device, ema, **event):
    """Evaluation and logging can consume randomness without perturbing the student."""
    py_rng, np_rng = random.getstate(), np.random.get_state()
    training_flags = [(module, module.training) for module in ema.modules()]
    try:
        with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
            with torch.inference_mode():
                callback(ema=ema, **event)
    finally:
        random.setstate(py_rng)
        np.random.set_state(np_rng)
        for module, training in training_flags:
            module.training = training


def read_warm_start(checkpoint, ds, cfg):
    """Load a verified W0 snapshot compatible with the resolved student's configuration."""
    reject_evaluation_path(checkpoint)
    warm, manifest = read_completed(checkpoint, ds)
    if warm["cfg"]["method"] != "W0" or any(
        warm["cfg"][key] != cfg[key] for key in ("seed", "H", "K", "L", "width")
    ):
        raise ValueError("incompatible shared W0 checkpoint")
    return warm, manifest


def train_policy(
    ds, cfg, out, *, warm_start=None, labels=None, resume=False, stop_after=None, observer=None
):
    """Fit a policy stage, returning its full recovery checkpoint.

    An optional observer provides positive log_every/eval_every/checkpoint_every intervals.
    on_start(start, ema, curve) reconciles previously saved work, including a completed
    resume. on_update(step, loss, ema, completed) gets keyword arguments at the first
    update, at the union of those intervals, at completion and on interruption. Evaluation
    and checkpoint callbacks see the matching durable state at last.pt. Log-only callbacks
    receive the live EMA.
    stop_after simulates an interruption after the specified optimizer update.
    """
    require_original(ds)
    cfg = resolved(cfg)
    if observer is not None:
        intervals = (observer.log_every, observer.eval_every, observer.checkpoint_every)
        if any(type(n) is not int or n < 1 for n in intervals):
            raise ValueError("observer intervals must be positive integers")
    method, seed = cfg["method"], cfg["seed"]
    revised = method in ("R", "R+C", "R+E")
    augmented = method in ("F+C", "R+C", "R+E")
    if (warm_start is None) != (method in ("W0", "DP")):
        raise ValueError("every post-warm-start flow policy requires the shared W0")
    if augmented != (labels is not None):
        raise ValueError("corrective mixture requires exactly one explicit accepted dataset")
    synthetic = load_labels(labels, ds, cfg) if augmented else None
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    ckpt = out / "checkpoint.pt"
    if ckpt.exists() and not resume:
        raise FileExistsError(f"checkpoint already exists; explicitly resume {ckpt}")
    anchors = Anchors.recorded(ds, ds.split["train"], cfg["L"], cfg["H"], cfg["K"])
    device = torch.device(cfg["device"])
    torch.manual_seed(seed)
    random.seed(seed)
    sampling = np.random.default_rng(np.random.SeedSequence([seed, 1]))
    label_sampling = np.random.default_rng(np.random.SeedSequence([seed, 2]))
    flow_rng = torch.Generator(device=device).manual_seed(seed)
    net = TemporalUNet(anchors.histories.shape[1], cfg["width"]).to(device)
    parent_hash = None
    inherited_targets = 0
    if warm_start is not None:
        warm, warm_meta = read_warm_start(warm_start, ds, cfg)
        net.load_state_dict(warm["ema"])
        parent_hash = warm_meta["checkpoint_hash"]
        inherited_targets = warm_meta["stage_targets"]
    ema = copy.deepcopy(net).requires_grad_(False).eval()
    optimizer = torch.optim.AdamW(net.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 1.0)
    label_id = synthetic["manifest_hash"] if augmented else None
    cfg_hash = hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()
    base = {
        **data_ids(ds),
        "cfg": cfg,
        "config_hash": cfg_hash,
        "warm_start_hash": parent_hash,
        "label_manifest_hash": label_id,
        "task": ds.task,
    }
    meta = {
        **revision(),
        **base,
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "numpy": np.__version__,
        "device_name": torch.cuda.get_device_name(device)
        if device.type == "cuda"
        else platform.processor(),
        "precision": "float32",
        "history_dim": anchors.histories.shape[1],
        "train_episode_ids": [int(e) for e in ds.split["train"]],
        "original_anchor_count": len(anchors.ids),
        "parameters": sum(p.numel() for p in net.parameters()),
        "inherited_targets": inherited_targets,
        "learning_rate_schedule": "constant",
        "selection": "prespecified last-step EMA",
        "action_units": "absolute pusher target" if ds.task == "pusht" else "acceleration",
        "projection": "per-axis native box [0,512]"
        if ds.task == "pusht"
        else "Euclidean ball radius 2.5",
        "command_interval_seconds": 0.1,
    }
    bank = None
    bank_history, curve = [], []
    label_counts = np.zeros(len(synthetic["rows"]) if augmented else 0, dtype=np.int64)
    start = 0
    wall_before = 0.0
    trace = "0" * 64
    if resume:
        if not ckpt.is_file():
            raise FileNotFoundError(ckpt)
        state = torch.load(ckpt, map_location="cpu", weights_only=True)
        verify_ids(state, ds)
        if any(
            state[k] != base[k] for k in ("config_hash", "warm_start_hash", "label_manifest_hash")
        ):
            raise ValueError("resume parent or run configuration mismatch")
        net.load_state_dict(state["model"])
        ema.load_state_dict(state["ema"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        flow_rng.set_state(state["flow_rng"])
        torch.set_rng_state(state["torch_rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(state["cuda_rng"], device)
        random.setstate(state["python_rng"])
        sampling.bit_generator.state = state["sampling_rng"]
        label_sampling.bit_generator.state = state["label_rng"]
        start, wall_before, trace = state["step"], state["wall_seconds"], state["sampling_trace"]
        bank_history, curve = state["bank_history"], state["curve"]
        bank = None if state["bank"] is None else state["bank"].numpy()
        label_counts = state["label_counts"].numpy().copy()
    started = time.perf_counter()

    def save(step, status):
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed = wall_before + time.perf_counter() - started
        state = {
            **base,
            "history_dim": anchors.histories.shape[1],
            "model": net.state_dict(),
            "ema": ema.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "step": step,
            "curve": curve,
            "flow_rng": flow_rng.get_state(),
            "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
            "sampling_rng": sampling.bit_generator.state,
            "label_rng": label_sampling.bit_generator.state,
            "python_rng": random.getstate(),
            "bank": torch.from_numpy(bank) if bank is not None else None,
            "bank_history": bank_history,
            "label_counts": torch.from_numpy(label_counts),
            "wall_seconds": elapsed,
            "sampling_trace": trace,
            "stage_targets": step * cfg["batch_size"],
        }
        torch_save(ckpt, state)
        publish_manifest(step, status, elapsed)

    def publish_manifest(step, status, elapsed):
        seen_labels = np.flatnonzero(label_counts)
        episodes = (
            set(synthetic["rows"][i]["episode_id"] for i in seen_labels) if augmented else set()
        )
        info = {
            **meta,
            "checkpoint_hash": file_digest(ckpt),
            "status": status,
            "completed_updates": step,
            "stage_targets": step * cfg["batch_size"],
            "original_targets": step * cfg["batch_size"] - int(label_counts.sum()),
            "synthetic_targets": int(label_counts.sum()),
            "unique_synthetic_examples_seen": len(seen_labels),
            "unique_synthetic_episodes_seen": len(episodes),
            "accepted_example_count": len(label_counts),
            "sampling_trace": trace,
            "bank_history": bank_history,
            "wall_seconds": elapsed,
            "gpu_hours": elapsed / 3600 if device.type == "cuda" else 0.0,
            "loss_curve": curve,
            "label_draw_counts": {
                synthetic["rows"][i]["example_id"]: int(label_counts[i]) for i in seen_labels
            },
        }
        write_json(manifest_path, info)

    manifest_path = out / "manifest.json"

    pending = []

    def stop(sig, frame):
        pending.append(sig)

    previous = {}
    if threading.current_thread() is threading.main_thread():
        signals = (signal.SIGTERM, signal.SIGUSR1)
        if observer is not None:
            signals += (signal.SIGINT,)
        for sig in signals:
            previous[sig] = signal.signal(sig, stop)
    try:
        if resume and (observer is not None or start == cfg["steps"]):
            # The checkpoint rename can complete just before process termination. Keep
            # those exact bytes when reconciling the adjacent manifest on restart.
            status = "completed" if start == cfg["steps"] else "running"
            try:
                manifest = json.loads(manifest_path.read_text())
            except (FileNotFoundError, json.JSONDecodeError):
                manifest = {}
            if (manifest.get("checkpoint_hash"), manifest.get("status")) != (
                file_digest(ckpt),
                status,
            ):
                publish_manifest(start, status, wall_before)
        if observer is not None:
            if not resume:
                save(0, "running")
            last = out / "last.pt"
            if not last.is_symlink():
                last.symlink_to(ckpt.name)
            elif last.resolve() != ckpt.resolve():
                raise ValueError("last.pt does not point to the stage recovery checkpoint")
            _observe(observer.on_start, device, ema, start=start, curve=copy.deepcopy(curve))
            if pending and start < cfg["steps"]:
                raise SystemExit(75)
        for step in range(start, cfg["steps"]):
            if revised and (bank is None or step % cfg["bank_refresh"] == 0):
                producer = FrozenPolicy(ema, ds, cfg, device)
                bank_seed = int(np.random.SeedSequence([seed, step, 3]).generate_state(1)[0])
                bank_started = time.perf_counter()
                bank, _ = build_chains(producer, anchors, bank_seed)
                bank_history.append(
                    dict(
                        step=step,
                        ema_hash=model_digest(ema),
                        seed=bank_seed,
                        bank_hash=hashlib.sha256(bank.tobytes()).hexdigest(),
                        seconds=time.perf_counter() - bank_started,
                    )
                )
            total = (step + 1) * cfg["batch_size"]
            # Cumulative floors also give exact run-level counts for fractions that
            # are not integral in a single batch. Independent streams pair F+C/R+C.
            n_synth = (
                int(total * cfg["synthetic_fraction"]) - int(label_counts.sum()) if augmented else 0
            )
            orig = sampling.integers(len(anchors.ids), size=cfg["batch_size"] - n_synth)
            syn = (
                label_sampling.integers(len(label_counts), size=n_synth)
                if n_synth
                else np.array([], dtype=int)
            )
            batch = make_batch(anchors, bank, synthetic, orig, syn, cfg)
            loss = train_loss(
                net, cfg, *(torch.as_tensor(a, device=device) for a in batch), flow_rng
            )
            if not torch.isfinite(loss):
                # Keep the preceding durable optimizer/RNG/cache boundary for restart.
                raise FloatingPointError(f"nonfinite policy training loss at update {step + 1}")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                net.parameters(), cfg["clip_grad"], error_if_nonfinite=True
            )
            optimizer.step()
            scheduler.step()
            with torch.no_grad():
                # Short runs need bias control: EMA starts averaging from the first update.
                decay = min(cfg["ema_decay"], step / (step + 1))
                torch._foreach_lerp_(list(ema.parameters()), list(net.parameters()), 1 - decay)
            np.add.at(label_counts, syn, 1)
            trace = hashlib.sha256(
                bytes.fromhex(trace) + orig.astype("<i8").tobytes() + syn.astype("<i8").tobytes()
            ).hexdigest()
            completed = step + 1
            final = completed == cfg["steps"]
            observer_save = observer is not None and (
                completed % observer.eval_every == 0 or completed % observer.checkpoint_every == 0
            )
            stopping = final or bool(pending) or stop_after == completed
            checkpoint_due = (
                stopping or observer_save or completed % cfg["checkpoint_interval"] == 0
            )
            notify = observer is not None and (
                completed == 1 or stopping or observer_save or completed % observer.log_every == 0
            )
            if completed <= 10 or completed % max(1, cfg["steps"] // 100) == 0 or final or notify:
                curve.append(
                    {"step": completed, "targets": total, "loss": float(loss.detach().cpu())}
                )
            if checkpoint_due:
                save(completed, "completed" if final else "running")
            if notify:
                _observe(
                    observer.on_update,
                    device,
                    ema,
                    step=completed,
                    loss=curve[-1]["loss"],
                    completed=final,
                )
            if pending and not final:
                if not checkpoint_due:
                    save(completed, "running")
                raise SystemExit(75)
            if stop_after == completed:
                break
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)
    return ckpt
