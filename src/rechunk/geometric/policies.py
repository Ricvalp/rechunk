"""Ordinary action-only conditional FM and diffusion students for the geometric study."""

from __future__ import annotations

import copy
import hashlib
import re
import signal
import threading
import time
from pathlib import Path

import numpy as np
import torch

from rechunk.artifacts import digest, file_hash, read, write_json
from rechunk.policies.network import TemporalUNet, sample_normalized, train_loss
from rechunk.policies.records import NoAcceptedLabels
from rechunk.policies.sampling import model_digest
from rechunk.policies.training import torch_save
from .policy_logging import policy_summary, policy_tracker
from .protocol import policy_source_hash


def _seed(seed, family, role):
    return int(digest([int(seed), family, role])[:15], 16)


def _settings(data, family, cfg):
    if family not in ("fm", "dp"):
        raise ValueError(f"unknown geometric policy family {family!r}")
    c = dict(
        family=family,
        revision=False,
        H=cfg["H"],
        K=cfg["K"],
        M=cfg["M"],
        steps=cfg[f"{family}_steps"],
        width=cfg["policy_width"],
        batch=cfg["policy_batch"],
        diffusion_steps=cfg.get("diffusion_steps", 100),
        fraction=cfg["synthetic_fraction"],
        lr=cfg.get("policy_lr", 3e-4),
        ema_decay=cfg.get("policy_ema", 0.995),
        weight_decay=cfg.get("policy_weight_decay", 1e-6),
        clip_grad=cfg.get("policy_clip_grad", 5.0),
        history_dim=data.spec.history_dim,
        action_dim=data.spec.action_dim,
        use_mask=data.task == "pusht",
        checkpoint_every=cfg.get("policy_checkpoint_every", 500),
    )
    for k in ("H", "K", "M", "steps", "width", "batch", "diffusion_steps", "checkpoint_every"):
        if type(c[k]) is not int or c[k] < 1:
            raise ValueError(f"invalid policy setting {k}")
    if not (
        c["K"] < c["H"]
        and 0 < c["fraction"] < 1
        and 0 <= c["ema_decay"] < 1
        and c["lr"] > 0
        and c["weight_decay"] >= 0
        and c["clip_grad"] > 0
    ):
        raise ValueError("invalid policy hyperparameters")
    if family == "dp" and c["M"] > c["diffusion_steps"]:
        raise ValueError("inference evaluations exceed training noise levels")
    return c


def _source(data, c, split="train"):
    if split not in ("train", "validation"):
        raise ValueError(f"Unknown policy fitting split {split!r}")
    histories, targets, weights, ids = [], [], [], []
    eps = list(data.split[split])
    for eid in eps:
        ep = data.episode(int(eid))
        starts = list(range(0 if c["use_mask"] else c["K"], len(ep.actions) - c["H"] + 1, c["K"]))
        if not c["use_mask"] and len(ep.actions) >= c["H"] + 1:
            starts = [1, *[i for i in starts if i != 1]]
        # Equal probability per source episode, then per nonempty elapsed-time
        # third, then uniformly over eligible decision times inside that third.
        bins = np.minimum(2, np.asarray(starts, dtype=int) * 3 // max(len(ep.actions), 1))
        phases, counts = np.unique(bins, return_counts=True)
        for t, phase in zip(starts, bins):
            h = data.policy_history(eid, t) if c["use_mask"] else data.history(eid, t)
            histories.append(h)
            targets.append(data.norm.action(ep.actions[t : t + c["H"]]))
            ids.append((int(eid), t))
            weights.append(1.0 / (len(phases) * counts[phases == phase][0]))
    if not histories:
        raise ValueError("no complete demonstration action chunks")
    weights = np.asarray(weights, dtype=np.float64)
    return (
        np.asarray(histories, np.float32),
        np.asarray(targets, np.float32),
        weights / weights.sum(),
        ids,
    )


def _validation_probe(data, c, seed, device):
    # Fixed original-validation windows and a dedicated velocity/noise stream
    # keep the stochastic objective comparable over updates and paired students.
    h, y, weights, _ = _source(data, c, "validation")
    rng = np.random.default_rng(_seed(seed, c["family"], "validation_windows"))
    rows = rng.choice(len(h), size=min(128, len(h)), p=weights, replace=True)
    return (
        torch.as_tensor(h[rows], device=device),
        torch.as_tensor(y[rows], device=device),
        _seed(seed, c["family"], "validation_loss"),
    )


@torch.inference_mode()
def _validation_loss(ema, c, probe):
    histories, targets, seed = probe
    generator = torch.Generator(device=histories.device).manual_seed(seed)
    total = 0.0
    for h, y in zip(histories.split(64), targets.split(64), strict=True):
        total += len(h) * float(train_loss(ema, c, h, None, None, y, generator).item())
    return total / len(histories)


def _labels(data, c, rows):
    if rows is None:
        return None
    if not len(rows):
        raise NoAcceptedLabels()
    ids = set()
    histories, targets = [], []
    source = None
    for r in rows:
        if (
            r["source_split"] != "train"
            or r["data_ids"] != data.ids
            or r["episode_id"] not in data.split["train"]
            or r.get("evaluation_only", False)
            or r.get("accepted", True) is not True
            or r.get("source_kind") != "model_generated_training_target"
            or any(k in r for k in ("simulator_outcome", "audit_result", "physical_errors"))
        ):
            raise ValueError("incompatible augmentation provenance")
        parent = {
            k: r.get(k)
            for k in (
                "model_kind",
                "model_hash",
                "augmentation",
                "proposer_family",
                "proposer_hash",
            )
        }
        if (
            parent["proposer_family"] not in ("fm", "dp")
            or any(
                not isinstance(parent[k], str) or not parent[k].strip()
                for k in ("model_kind", "augmentation")
            )
            or any(
                not isinstance(parent[k], str) or not re.fullmatch(r"[a-f0-9]{64}", parent[k])
                for k in ("model_hash", "proposer_hash")
            )
        ):
            raise ValueError("invalid augmentation teacher, model or proposer parent")
        if source is not None and parent != source:
            raise ValueError(
                "a synthetic dataset cannot mix augmentation teachers or generation parents"
            )
        source = parent
        if not isinstance(r.get("id"), str) or not r["id"] or r["id"] in ids:
            raise ValueError("missing or duplicate accepted example ID")
        ids.add(r["id"])
        h = np.asarray(r["history"], np.float64)
        u = np.asarray(r["target"], np.float64)
        if (
            h.shape != (c["history_dim"],)
            or u.shape != (c["H"], c["action_dim"])
            or not np.isfinite(h).all()
            or not np.isfinite(u).all()
            or not np.allclose(data.project(u), u, rtol=0, atol=1e-8)
        ):
            raise ValueError("invalid augmented history or illegal action target")
        histories.append(np.r_[h, np.ones(3)] if c["use_mask"] else h)
        targets.append(data.norm.action(u))
    return np.asarray(histories, np.float32), np.asarray(targets, np.float32), source


def _net(c, seed, device):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        net = TemporalUNet(
            c["history_dim"] + 3 * int(c["use_mask"]), c["width"], c["action_dim"], revision=False
        )
    return net.to(device)


class Policy:
    def __init__(self, data, c, net, device, checksum, manifest):
        self.data, self.cfg, self.net, self.device = (
            data,
            c,
            net.eval().requires_grad_(False),
            device,
        )
        self.checkpoint_hash, self.manifest = checksum, manifest

    @torch.inference_mode()
    def sample(self, h, seed, *, mask=None):
        """Return the raw intended native chunk and its legally applied projection."""
        c = self.cfg
        h = np.asarray(h, np.float32)
        d = c["history_dim"]
        if h.shape == (d + 3,):
            if mask is not None:
                raise ValueError("provide validity flags only once")
            h, mask = h[:d], h[d:]
        if h.shape != (d,) or not np.isfinite(h).all():
            raise ValueError("expected one finite normalized history")
        mask = np.ones(3) if mask is None else np.asarray(mask)
        if (
            mask.shape != (3,)
            or not np.isin(mask, [0, 1]).all()
            or (not c["use_mask"] and not mask.all())
        ):
            raise ValueError("invalid policy history mask")
        features = np.r_[h, mask] if c["use_mask"] else h
        history = torch.as_tensor(features, dtype=torch.float32, device=self.device)[None]
        # Draw on CPU for portable replay of the exact stochastic input.
        noise = np.random.default_rng(int(seed)).standard_normal(
            (1, c["H"], c["action_dim"]), dtype=np.float32
        )
        norm = sample_normalized(
            self.net, c, history, None, None, torch.from_numpy(noise).to(self.device), c["M"]
        )
        raw = self.data.norm.decode_action(norm[0].cpu().numpy())
        if not np.isfinite(raw).all():
            raise FloatingPointError("nonfinite policy sample")
        return raw, self.data.project(raw)


def load_policy(data, path, device="cpu"):
    data.check_lineage()
    p = Path(path)
    if p.is_dir():
        p = p / "policy.pt"
    meta = read(p.parent / "manifest.json")
    if (
        meta["status"] != "completed"
        or meta["data_ids"] != data.ids
        or meta["sha256"] != file_hash(p)
    ):
        raise ValueError("incomplete or incompatible geometric policy")
    state = torch.load(p, map_location="cpu", weights_only=True)
    if (
        state["signature"] != meta["signature"]
        or state["data_ids"] != data.ids
        or state.get("label_source") != meta.get("label_source")
    ):
        raise ValueError("policy checkpoint lineage mismatch")
    c = state["settings"]
    net = _net(c, 0, device)
    net.load_state_dict(state["ema"])
    return Policy(data, c, net, device, meta["sha256"], meta)


def fit_policy(data, family, config, seed, out, device, *, labels=None, stop_after=None):
    """Fit from the same family/seed initialization and resume at completed optimizer updates."""
    data.check_lineage()
    c = _settings(data, family, config)
    if labels is not None:
        labels = sorted(labels, key=lambda r: r["id"])
    synth = _labels(data, c, labels)
    label_source = synth[2] if synth is not None else None
    code = digest(
        [
            policy_source_hash(file_hash(Path(__file__))),
            file_hash(Path(__file__).parents[1] / "policies" / "network.py"),
        ]
    )
    signature = digest([c, data.ids, int(seed), str(device), digest(labels), code])
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    path, ckpt, manifest = out / "policy.pt", out / "resume.pt", out / "manifest.json"
    if manifest.exists():
        m = read(manifest)
        if m["signature"] != signature:
            raise ValueError("student settings or augmentation parents changed")
        if m["status"] == "completed":
            if m["sha256"] != file_hash(path):
                raise ValueError("completed policy checksum mismatch")
            return path
    orig_h, orig_y, prob, ids = _source(data, c)
    streams = {
        r: _seed(seed, family, r)
        for r in ("initialization", "original_rows", "augmentation_rows", "generative_loss")
    }
    net = _net(c, streams["initialization"], device)
    initial = model_digest(net)
    ema = copy.deepcopy(net).eval().requires_grad_(False)
    opt = torch.optim.AdamW(net.parameters(), lr=c["lr"], weight_decay=c["weight_decay"])
    orig_rng = np.random.default_rng(streams["original_rows"])
    label_rng = np.random.default_rng(streams["augmentation_rows"])
    noise_rng = torch.Generator(device=device).manual_seed(streams["generative_loss"])
    counts = np.zeros(len(labels) if labels is not None else 0, dtype=np.int64)
    order = "0" * 64
    step = 0
    elapsed = 0.0
    loss_curve = []
    if ckpt.exists():
        state = torch.load(ckpt, map_location="cpu", weights_only=True)
        if state["signature"] != signature:
            raise ValueError("incompatible policy recovery parent")
        net.load_state_dict(state["net"])
        ema.load_state_dict(state["ema"])
        opt.load_state_dict(state["optimizer"])
        orig_rng.bit_generator.state = state["orig_rng"]
        label_rng.bit_generator.state = state["label_rng"]
        noise_rng.set_state(state["noise_rng"])
        counts = state["label_counts"].numpy().copy()
        step, order, elapsed, loss_curve = (
            state["step"],
            state["order"],
            state["elapsed"],
            state["loss_curve"],
        )
        del state
    began = time.monotonic()

    def summary(status):
        selected = np.flatnonzero(counts)
        return dict(
            schema=1,
            signature=signature,
            data_ids=data.ids,
            task=data.task,
            family=family,
            settings=c,
            training_data="original_only" if labels is None else "original_plus_augmentation",
            source_split="train",
            seed=int(seed),
            status=status,
            steps=step,
            completed_updates=step,
            original_targets=int(step * c["batch"] - counts.sum()),
            synthetic_targets=int(counts.sum()),
            inherited_updates=0,
            inference_evaluations=c["M"],
            diffusion_training_levels=c["diffusion_steps"] if family == "dp" else None,
            accepted_labels=len(counts),
            unique_labels_seen=len(selected),
            unique_source_episodes_seen=len({labels[i]["episode_id"] for i in selected}),
            label_draw_counts={labels[i]["id"]: int(counts[i]) for i in selected},
            label_set_hash=digest(labels),
            model_kind=None if label_source is None else label_source["model_kind"],
            label_source=label_source,
            order_digest=order,
            initialization_hash=initial,
            original_anchors=len(ids),
            source_rule="equal episode, equal nonempty elapsed-time third, uniform decision anchor",
            selection="prespecified last update EMA",
            streams=streams,
            loss_curve=loss_curve,
            code_hash=code,
            torch_version=str(torch.__version__),
            device=str(device),
            training_seconds=elapsed + time.monotonic() - began,
        )

    def save():
        s = summary("running")
        torch_save(
            ckpt,
            dict(
                signature=signature,
                net=net.state_dict(),
                ema=ema.state_dict(),
                optimizer=opt.state_dict(),
                noise_rng=noise_rng.get_state(),
                orig_rng=orig_rng.bit_generator.state,
                label_rng=label_rng.bit_generator.state,
                label_counts=torch.from_numpy(counts),
                step=step,
                elapsed=s["training_seconds"],
                order=order,
                loss_curve=loss_curve,
            ),
        )
        write_json(manifest, s)

    with policy_tracker(
        out,
        settings=c,
        task=data.task,
        seed=seed,
        data_ids=data.ids,
        label_source=label_source,
        signature=signature,
    ) as tracker:
        # A partial fit created before telemetry still contains sparse, observed
        # batch losses. Publish them before newly observed updates on resume.
        for point in loss_curve:
            tracker.log(point["step"], {"train/loss": point["loss"]})
        validation = _validation_probe(data, c, seed, device)
        pending = []
        handlers = {}
        if threading.current_thread() is threading.main_thread():
            for sig in (signal.SIGTERM, signal.SIGUSR1, signal.SIGINT):
                handlers[sig] = signal.signal(sig, lambda s, _frame: pending.append(s))
        try:
            if not ckpt.exists():
                save()
            while step < c["steps"]:
                n = (
                    int((step + 1) * c["batch"] * c["fraction"]) - int(counts.sum())
                    if synth is not None
                    else 0
                )
                # Reserve all original slots so paired augmented/demo fits draw the
                # same possible original rows at each optimizer step.
                ix = orig_rng.choice(len(prob), size=c["batch"], p=prob)[: c["batch"] - n]
                iy = label_rng.integers(len(counts), size=n) if n else np.empty(0, np.int64)
                h, y = orig_h[ix], orig_y[ix]
                if n:
                    h = np.concatenate([h, synth[0][iy]])
                    y = np.concatenate([y, synth[1][iy]])
                h = torch.as_tensor(h, device=device)
                y = torch.as_tensor(y, device=device)
                loss = train_loss(net, c, h, None, None, y, noise_rng)
                if not torch.isfinite(loss):
                    raise FloatingPointError("nonfinite policy loss")
                opt.zero_grad(set_to_none=True)
                loss.backward()
                preclip_grad_norm = torch.nn.utils.clip_grad_norm_(
                    net.parameters(), c["clip_grad"], error_if_nonfinite=True
                )
                opt.step()
                with torch.no_grad():
                    decay = min(c["ema_decay"], step / (step + 1))
                    torch._foreach_lerp_(list(ema.parameters()), list(net.parameters()), 1 - decay)
                step += 1
                np.add.at(counts, iy, 1)
                order = hashlib.sha256(
                    bytes.fromhex(order) + ix.astype("<i8").tobytes() + iy.astype("<i8").tobytes()
                ).hexdigest()
                validate = step in (1, c["steps"]) or step % 250 == 0
                if tracker.due(step) or validate:
                    metrics = {
                        "train/loss": float(loss.detach().item()),
                        "optimizer/preclip_gradient_norm": float(preclip_grad_norm.item()),
                        "optimizer/learning_rate": opt.param_groups[0]["lr"],
                        "optimizer/ema_decay": decay,
                        "train/original_presentations": int(step * c["batch"] - counts.sum()),
                        "train/synthetic_presentations": int(counts.sum()),
                        "train/distinct_labels_seen": int(np.count_nonzero(counts)),
                    }
                    if validate:
                        metrics["validation/ema_loss"] = _validation_loss(ema, c, validation)
                        metrics["validation/examples"] = len(validation[0])
                    tracker.log(step, metrics)
                if step == 1 or step % c["checkpoint_every"] == 0 or step == c["steps"]:
                    loss_curve.append({"step": step, "loss": float(loss.detach().cpu())})
                if (
                    step % c["checkpoint_every"] == 0
                    or step == c["steps"]
                    or pending
                    or stop_after == step
                ):
                    save()
                if pending:
                    tracker.status("interrupted")
                    raise SystemExit(75)
                if stop_after == step and step < c["steps"]:
                    tracker.status("interrupted")
                    return ckpt
        finally:
            for sig, original in handlers.items():
                signal.signal(sig, original)
        torch_save(
            path,
            dict(
                signature=signature,
                data_ids=data.ids,
                settings=c,
                label_source=label_source,
                ema=ema.state_dict(),
            ),
        )
        complete = {**summary("completed"), "sha256": file_hash(path)}
        write_json(manifest, complete)
        tracker.summary(policy_summary(complete))
        return path
