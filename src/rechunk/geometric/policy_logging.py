"""Observational metrics for ordinary geometric policy fits and physical evaluations."""

from pathlib import Path

from rechunk.artifacts import file_hash, read
from .tracking import track_fit

_OBJECTIVES = {"fm": "flow_velocity_mse", "dp": "diffusion_v_prediction_mse"}


def policy_tracker(out, *, settings, task, seed, data_ids, label_source, signature):
    family = settings["family"]
    condition = "demo" if label_source is None else Path(out).name
    kind = label_source["model_kind"] if label_source else "original"
    config = dict(
        **settings,
        task=task,
        seed=int(seed),
        data_ids=data_ids,
        condition=condition,
        label_source=label_source,
        objective=_OBJECTIVES[family],
        checkpoint_selection="prespecified_last_update_ema",
    )
    return track_fit(
        out,
        job_type="policy",
        name=f"{task}-{family}-{kind}-{condition}-s{seed}",
        config=config,
        total=settings["steps"],
        signature=signature,
    )


def policy_summary(record):
    return {
        "train/updates": record["completed_updates"],
        "train/original_presentations": record["original_targets"],
        "train/synthetic_presentations": record["synthetic_targets"],
        "train/accepted_labels": record["accepted_labels"],
        "train/distinct_labels_seen": record["unique_labels_seen"],
        "train/distinct_label_source_episodes": record["unique_source_episodes_seen"],
        "train/seconds": record["training_seconds"],
        "checkpoint/selected_update": record["steps"],
        "checkpoint/sha256": record["sha256"],
    }


def _selected_validation(out, record, data):
    # Import locally because the training loop itself uses this telemetry module.
    from .policies import _seed, _validation_loss, _validation_probe, load_policy

    p = load_policy(data, out, device="cpu")
    if (
        data.task != record["task"]
        or p.cfg != record["settings"]
        or p.cfg["family"] != record["family"]
    ):
        raise ValueError(f"Selected policy task, family or settings differ from manifest at {out}")
    family, seed = p.cfg["family"], record["seed"]
    probe = _validation_probe(data, p.cfg, seed, "cpu")
    return {
        "validation/selected_ema_loss_cpu": _validation_loss(p.net, p.cfg, probe),
        "validation/selected_ema_examples": len(probe[0]),
        "validation/selected_ema_family": family,
        "validation/selected_ema_objective": _OBJECTIVES[family],
        "validation/selected_ema_probe": (
            "Post-training measurement on the original validation split. Fixed weighted draws "
            "with replacement, equal weight per eligible episode and nonempty time third. "
            "Independent fixed noise and time draws on CPU."
        ),
        # Preserve these 60-bit RNG seeds exactly in browser/JSON clients.
        "validation/selected_ema_window_seed": str(_seed(seed, family, "validation_windows")),
        "validation/selected_ema_noise_seed": str(probe[2]),
    }


def log_saved_policy(out, *, data=None):
    """Replay observed losses and optionally measure the selected EMA on original validation."""
    out = Path(out)
    record = read(out / "manifest.json")
    if record["status"] != "completed" or record["sha256"] != file_hash(out / "policy.pt"):
        raise ValueError(f"Incomplete or corrupt policy fit at {out}")
    selected = _selected_validation(out, record, data) if data is not None else {}
    with policy_tracker(
        out,
        settings=record["settings"],
        task=record["task"],
        seed=record["seed"],
        data_ids=record["data_ids"],
        label_source=record.get("label_source"),
        signature=record["signature"],
    ) as tracker:
        for point in record["loss_curve"]:
            tracker.log(point["step"], {"train/loss": point["loss"]})
        tracker.summary({**policy_summary(record), **selected})


def log_saved_evaluation(out):
    """Publish the same denominator-aware metrics used by the local scientific report."""
    from .report import _rollout_tables

    out = Path(out)
    record = read(out / "evaluation.json")
    task, seed, split = record["task"], record["seed"], record["split"]
    # A physical rollout row carries its training metadata. Older evaluation files
    # keep the pipeline seed on the evaluation envelope.
    performance, _ = _rollout_tables([{**r, "seed": seed} for r in record["rollouts"]])
    metrics = {
        "eval/rollout_cases": len(record["rollouts"]),
        "eval/teacher_audit_attempts": len(record["audits"]),
        "eval/teacher_audit_available": sum(r["physical_available"] for r in record["audits"]),
        "eval/matched_prefixes": len(record["matched_prefixes"]),
    }
    for row in performance:
        group = f"eval/{row['family']}/{row['model_kind']}/{row['condition']}/{row['mode']}"
        for key, value in row.items():
            if (
                key not in ("seed", "family", "model_kind", "condition", "mode")
                and value is not None
            ):
                metrics[f"{group}/{key}"] = value
    with track_fit(
        out,
        job_type="physical-evaluation",
        name=f"{task}-{split}-physical-s{seed}",
        config=dict(
            task=task, seed=seed, scope=record["scope"], split=split, data_ids=record["data_ids"]
        ),
        signature=record["parent_signature"],
        total=1,
        step_metric="evaluation_pass",
    ) as tracker:
        tracker.log(1, metrics)
        tracker.summary(metrics)
