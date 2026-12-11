"""One-demo ordinary FM policies. Dynamics episodes are never policy targets."""

import copy
from pathlib import Path

import numpy as np
import torch

from rechunk.artifacts import digest, file_hash, write_json
from rechunk.geometric.policies import Policy, _net
from rechunk.geometric.protocol import checked, once, signed
from rechunk.geometric.tracking import track_fit
from rechunk.policies.network import train_loss
from rechunk.policies.sampling import model_digest
from rechunk.policies.training import torch_save


def student_dir(run, diagnostic):
    return Path(run) / ("diagnostic" if diagnostic else "production")


def settings(c):
    params = dict(
        family="fm",
        revision=False,
        H=c["H"],
        K=c["K"],
        M=c["M"],
        width=c.get("policy_width", 64),
        steps=c.get("policy_steps", 5000),
        batch=c.get("policy_batch", 64),
        fraction=c.get("synthetic_fraction", 0.25),
        lr=c.get("policy_lr", 3e-4),
        ema=c.get("policy_ema", 0.995),
        weight_decay=c.get("policy_weight_decay", 1e-6),
        clip_grad=c.get("policy_clip_grad", 5.0),
        checkpoint_every=c.get("policy_checkpoint_every", 250),
        action_dim=2,
        history_dim=14,
        use_mask=True,
    )
    if any(
        type(params[key]) is not int or params[key] < 1
        for key in ("H", "K", "M", "width", "steps", "batch", "checkpoint_every")
    ):
        raise ValueError("Invalid one-demo FM training budget")
    if not (
        params["K"] <= params["H"]
        and 0 < params["fraction"] < 1
        and 0 < params["lr"]
        and 0 <= params["ema"] < 1
        and params["clip_grad"] > 0
    ):
        raise ValueError("Invalid one-demo policy settings")
    return params


def demo_identity(pool, demo):
    if demo is pool or demo.split["train"] != [pool.demo_id]:
        raise ValueError("Policy supervision requires the one-demo view")
    episode = demo.episode(pool.demo_id)
    return dict(
        demo_checksum=pool.demo_manifest["checksum"],
        episode_id=pool.demo_id,
        pool_ids=pool.ids,
        observations_actions=digest([episode.obs, episode.actions]),
    )


def original_windows(pool, demo, H):
    identity = demo_identity(pool, demo)
    ep = demo.episode(identity["episode_id"])
    starts = range(len(ep.actions) - H + 1)
    if not starts:
        raise ValueError("Demonstration has no complete H-command target")
    # Include every valid stride-one window; the genuine partial history at t=0
    # is represented with the same mask used by the deployed policy.
    h = np.stack([demo.policy_history(pool.demo_id, t) for t in starts]).astype(np.float32)
    y = np.stack([demo.norm.action(ep.actions[t : t + H]) for t in starts]).astype(np.float32)
    return h, y


def _fit(
    pool, demo, config, seed, out, device, condition, labels, parent, diagnostic, stop_after=None
):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    identity = demo_identity(pool, demo)
    cfg = settings(config)
    orig_h, orig_y = original_windows(pool, demo, cfg["H"])
    labels = sorted(labels, key=lambda x: x["id"])
    if (condition == "fm_single_demo") != (not labels):
        raise ValueError("Empty augmentation or augmented demonstration-only fit")
    if len({r["id"] for r in labels}) != len(labels):
        raise ValueError("Duplicate augmentation ID")
    for r in labels:
        target = np.asarray(r["target"])
        h = np.asarray(r["history"])
        if (
            r["episode_id"] != pool.demo_id
            or h.shape != (14,)
            or target.shape != (cfg["H"], 2)
            or not np.isfinite(h).all()
            or not np.isfinite(target).all()
            or not np.array_equal(target, np.clip(target, 0, 512))
        ):
            raise ValueError("Invalid single-demo augmentation")
    if labels:
        aug_h = np.c_[np.asarray([r["history"] for r in labels]), np.ones((len(labels), 3))].astype(
            np.float32
        )
        aug_y = demo.norm.action(np.asarray([r["target"] for r in labels])).astype(np.float32)
    source = digest(
        [
            file_hash(Path(__file__)),
            file_hash(Path(__file__).parents[1] / "policies/network.py"),
            file_hash(Path(__file__).parents[1] / "geometric/policies.py"),
        ]
    )
    signature = digest(
        [cfg, identity, seed, str(device), condition, labels, parent, diagnostic, source]
    )
    checkpoint = out / "policy.pt"
    meta = out / "manifest.json"
    if meta.exists():
        record = checked(meta)
        if record["signature"] != signature or record["checkpoint_hash"] != file_hash(checkpoint):
            raise ValueError("Policy inputs or checkpoint changed")
        return checkpoint
    init_seed, draw_seed, label_seed, loss_seed = [
        int(digest(["single-demo-fm", seed, key])[:15], 16)
        for key in ("initialization", "original", "augmentation", "velocity_objective")
    ]
    net = _net(cfg, init_seed, device)
    initial = model_digest(net)
    ema = copy.deepcopy(net).eval().requires_grad_(False)
    opt = torch.optim.AdamW(net.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    orig_rng, aug_rng = np.random.default_rng(draw_seed), np.random.default_rng(label_seed)
    noise = torch.Generator(device=device).manual_seed(loss_seed)
    recovery = out / "resume.pt"
    start, counts, curve = 0, np.zeros(len(labels), dtype=np.int64), []
    if recovery.exists():
        state = torch.load(recovery, map_location="cpu", weights_only=True)
        if state["signature"] != signature:
            raise ValueError("Policy resume differs from original data/model/recipe")
        start, curve = state["step"], state["curve"]
        net.load_state_dict(state["net"])
        ema.load_state_dict(state["ema"])
        opt.load_state_dict(state["optimizer"])
        orig_rng.bit_generator.state, aug_rng.bit_generator.state = (
            state["orig_rng"],
            state["aug_rng"],
        )
        noise.set_state(state["noise"])
        counts = state["counts"].numpy().copy()
    until = min(cfg["steps"], stop_after if stop_after is not None else cfg["steps"])
    with track_fit(
        out,
        job_type="single-demo-policy",
        name=f"{condition}-s{seed}",
        total=cfg["steps"],
        signature=signature,
        config=dict(
            **cfg,
            **identity,
            seed=seed,
            condition=condition,
            diagnostic=diagnostic,
            label_bank=parent,
        ),
    ) as log:
        for step in range(start + 1, until + 1):
            n = int(step * cfg["batch"] * cfg["fraction"]) - int(counts.sum()) if labels else 0
            idx = orig_rng.integers(len(orig_h), size=cfg["batch"])[: cfg["batch"] - n]
            h, y = orig_h[idx], orig_y[idx]
            if n:
                iy = aug_rng.integers(len(labels), size=n)
                h, y = np.concatenate([h, aug_h[iy]]), np.concatenate([y, aug_y[iy]])
                np.add.at(counts, iy, 1)
            loss = train_loss(
                net,
                cfg,
                torch.as_tensor(h, device=device),
                None,
                None,
                torch.as_tensor(y, device=device),
                noise,
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            grad = torch.nn.utils.clip_grad_norm_(
                net.parameters(), cfg["clip_grad"], error_if_nonfinite=True
            )
            opt.step()
            with torch.no_grad():
                decay = min(cfg["ema"], (step - 1) / step)
                torch._foreach_lerp_(list(ema.parameters()), list(net.parameters()), 1 - decay)
            if step == 1 or log.due(step) or step % cfg["checkpoint_every"] == 0 or step == until:
                metrics = {
                    "train/loss": float(loss.detach()),
                    "train/gradient_norm": float(grad),
                    "train/original_presentations": step * cfg["batch"] - int(counts.sum()),
                    "train/synthetic_presentations": int(counts.sum()),
                    "train/learning_rate": cfg["lr"],
                }
                # Fixed within-demonstration diagnostic. A second demonstration never
                # supplies a policy validation target.
                fixed = np.linspace(0, len(orig_h) - 1, min(32, len(orig_h)), dtype=int)
                fixed_noise = torch.Generator(device=device).manual_seed(loss_seed + 1)
                with torch.no_grad():
                    metrics["diagnostic/original_demo_ema_loss"] = float(
                        train_loss(
                            ema,
                            cfg,
                            torch.as_tensor(orig_h[fixed], device=device),
                            None,
                            None,
                            torch.as_tensor(orig_y[fixed], device=device),
                            fixed_noise,
                        )
                    )
                log.log(step, metrics)
                curve.append(dict(step=step, **metrics))
            if step == until or step % cfg["checkpoint_every"] == 0:
                torch_save(
                    recovery,
                    dict(
                        signature=signature,
                        step=step,
                        curve=curve,
                        net=net.state_dict(),
                        ema=ema.state_dict(),
                        optimizer=opt.state_dict(),
                        orig_rng=orig_rng.bit_generator.state,
                        aug_rng=aug_rng.bit_generator.state,
                        noise=noise.get_state(),
                        counts=torch.from_numpy(counts),
                    ),
                )
        if until < cfg["steps"]:
            log.status("interrupted")
            return recovery
        torch_save(
            checkpoint,
            dict(signature=signature, ema=ema.state_dict(), settings=cfg, identity=identity),
        )
        record = signed(
            dict(
                signature=signature,
                condition=condition,
                seed=seed,
                status="completed",
                identity=identity,
                checkpoint_hash=file_hash(checkpoint),
                settings=cfg,
                initialization_hash=initial,
                parameter_source="random initialization",
                selection="last EMA",
                completed_updates=cfg["steps"],
                original_windows=len(orig_h),
                labels=len(labels),
                unique_labels_seen=int((counts > 0).sum()),
                original_presentations=cfg["steps"] * cfg["batch"] - int(counts.sum()),
                synthetic_presentations=int(counts.sum()),
                label_bank=parent,
                label_ids_hash=digest([r["id"] for r in labels]),
                diagnostic=diagnostic,
                curve=curve,
            )
        )
        write_json(meta, record)
        log.summary(
            {
                k: record[k]
                for k in (
                    "original_presentations",
                    "synthetic_presentations",
                    "unique_labels_seen",
                    "checkpoint_hash",
                )
            }
        )
    return checkpoint


def fit_proposer(run_dir, pool, demo, config, device="cpu"):
    return _fit(
        pool,
        demo,
        config,
        config["seed"],
        Path(run_dir) / "proposer",
        device,
        "fm_single_demo",
        [],
        None,
        False,
    )


def load_student(pool, demo, checkpoint, device="cpu"):
    checkpoint = Path(checkpoint)
    m = checked(checkpoint.parent / "manifest.json")
    if m["identity"] != demo_identity(pool, demo) or file_hash(checkpoint) != m["checkpoint_hash"]:
        raise ValueError("Policy checkpoint or single-demo contract changed")
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if state["signature"] != m["signature"] or state["settings"] != m["settings"]:
        raise ValueError("Model and policy manifest disagree")
    net = _net(m["settings"], 0, device)
    net.load_state_dict(state["ema"])
    return Policy(demo, m["settings"], net, device, m["checkpoint_hash"], m)


def fit_students(run_dir, pool, demo, config, device="cpu", *, diagnostic=False):
    from .teacher import validate_label_bank

    run = Path(run_dir)
    bank = validate_label_bank(run, pool, demo, config, diagnostic)
    rows = []
    out = run / "diagnostic" / "students" if diagnostic else run / "students"
    for seed in config["student_seeds"]:
        for name, labels in {"fm_single_demo": [], **bank["datasets"]}.items():
            if name != "fm_single_demo" and not labels:
                rows.append(
                    dict(
                        condition=name,
                        seed=seed,
                        status="unavailable",
                        reason="no accepted labels",
                        labels=0,
                        diagnostic=diagnostic,
                    )
                )
                continue
            if name == "fm_single_demo" and seed == config["seed"]:
                path = fit_proposer(run, pool, demo, config, device)
            else:
                path = _fit(
                    pool,
                    demo,
                    config,
                    seed,
                    out / str(seed) / name,
                    device,
                    name,
                    labels,
                    bank["checksum"] if labels else None,
                    diagnostic,
                )
            record = checked(path.parent / "manifest.json")
            rows.append(
                dict(
                    condition=name,
                    seed=seed,
                    status="completed",
                    checkpoint=str(path.relative_to(run)),
                    labels=len(labels),
                    checkpoint_hash=record["checkpoint_hash"],
                    initialization_hash=record["initialization_hash"],
                    diagnostic=diagnostic,
                    original_presentations=record["original_presentations"],
                    synthetic_presentations=record["synthetic_presentations"],
                )
            )
        inits = {
            r["initialization_hash"]
            for r in rows
            if r["seed"] == seed and r["status"] == "completed"
        }
        if len(inits) != 1:
            raise RuntimeError("Matched policy initializations differ")
    index = out / "index.json"
    once(
        index,
        signed(dict(diagnostic=diagnostic, label_bank_hash=bank["checksum"], conditions=rows)),
    )
    return index
