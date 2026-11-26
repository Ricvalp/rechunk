"""W&B metrics and fixed validation forecasts for an individual world-model fit."""

from contextlib import contextmanager
import os
from uuid import uuid4

from rechunk.artifacts import read, write_json

DEFAULT_PROJECT = "rechunk-world-model-forecasts-20261126"


class WorldModelRun:
    def __init__(self, run, ds, out, cases, horizon):
        self.run = run
        self.ds = ds
        self.out = out
        self.cases = cases
        self.horizon = horizon
        run.define_metric("optimizer_step")
        run.define_metric("*", step_metric="optimizer_step", step_sync=False)

    def log_validation(self, step, row, model):
        from wandb import Video
        from .forecast_gif import render_forecast_gif

        if step < self.run.step or "validation_prediction_loss" not in row:
            return

        metrics = {
            "optimizer_step": step,
            "train/prediction_loss": row["train_prediction_loss"],
            "validation/prediction_loss": row["validation_prediction_loss"],
            "train/total_loss": row["loss"],
            "prediction_horizon": row["prediction_horizon"],
            "validation/pose_mse": row["validation_pose_mse"],
            "validation/mean_pose_rms": row["score"],
            "validation/terminal_pose_rms": row["terminal_rms"],
            "train/prediction_windows": row["train_prediction_windows"],
            "validation/prediction_windows": row["validation_prediction_windows"],
        }
        for i, rms in enumerate(row["rms_by_horizon"], 1):
            metrics[f"validation/pose_rms_h{i:02d}"] = rms
        for name in ("sigreg", "sigreg_weighted", "real_frame_readout_loss", "embedding_std"):
            if name in row:
                metrics[f"train/{name}"] = row[name]
        self.run.summary["prediction_loss_kind"] = row["prediction_loss_kind"]
        for eid, t in self.cases:
            case = f"ep{eid:03d}-t{t:04d}"
            path = self.out / "forecasts" / f"step-{step:06d}" / f"{case}.gif"
            if model is not None:
                render_forecast_gif(
                    self.ds, {"Prediction": model}, (eid, t), path, horizon=self.horizon, step=step
                )
            if not path.is_file():
                raise FileNotFoundError(
                    f"Missing saved validation forecast for step {step}: {path}"
                )
            metrics[f"forecasts/{case}"] = Video(
                str(path),
                format="gif",
                caption=f"{self.ds.task} · validation episode {eid}, t={t} · {self.horizon} commands · update {step}",
            )
        self.run.log(metrics, step=step, commit=True)

    def finish_metrics(self, result):
        self.run.summary.update(
            {
                "selected_step": result["selected_step"],
                "final_step": result["final_step"],
                "best_validation_mean_pose_rms": result["best_score"],
            }
        )


@contextmanager
def track_world_model(ds, cfg, out, signature, tracking):
    options = {} if isinstance(tracking, bool) or tracking is None else dict(tracking)
    mode = options.get("mode") or os.environ.get("WANDB_MODE", "online")
    if tracking is False or tracking is None or mode == "disabled":
        yield None
        return
    if mode not in ("online", "offline"):
        raise ValueError("world-model W&B mode must be online, offline or disabled")

    import wandb
    from .forecast_gif import validation_forecast_cases

    project = options.get("project") or DEFAULT_PROJECT
    entity = options.get("entity") or os.environ.get("WANDB_ENTITY")
    horizon = options.get("gif_horizon", 16)
    count = options.get("gif_cases", 1)
    cases = validation_forecast_cases(ds, horizon=horizon, count=count)
    identity = {
        "project": project,
        "model_signature": signature,
        "gif_horizon": horizon,
        "validation_cases": [list(case) for case in cases],
    }
    record = out / "wandb-run.json"
    if record.exists():
        saved = read(record)
        if any(saved.get(key) != value for key, value in identity.items()):
            raise ValueError(f"Tracking project, model, or validation cases changed in {out}")
        if entity and saved.get("entity") and entity != saved["entity"]:
            raise ValueError(f"Tracking entity changed in {out}")
        entity = entity or saved.get("entity")
        run_id = saved["id"]
    else:
        run_id = uuid4().hex[:12]
        write_json(record, {**identity, "id": run_id, "entity": entity})

    member = out.name if cfg.get("bootstrap") else None
    name = f"{ds.task}-{cfg['family']}-s{cfg['seed']}"
    if member:
        name += f"-{member}"
    run = wandb.init(
        project=project,
        entity=entity,
        name=name,
        id=run_id,
        dir=str(out.resolve()),
        group=out.parent.name if member else None,
        job_type="world-model-fit",
        mode=mode,
        resume="allow" if mode == "online" else None,
        reinit="create_new",
        config={
            **cfg,
            "task": ds.task,
            "dataset_hash": ds.dataset_hash,
            "split_hash": ds.split_hash,
            "normalizer_hash": ds.norm_hash,
            "train_episodes": len(ds.split["train"]),
            "validation_episodes": len(ds.split["validation"]),
            **identity,
        },
        save_code=False,
        settings=wandb.Settings(disable_git=True, console="off"),
    )
    try:
        write_json(
            record,
            {
                **identity,
                "id": run.id,
                "entity": run.entity or entity,
                "mode": mode,
                "url": run.url if mode == "online" else None,
                "files_dir": str(run.dir),
            },
        )
        tracker = WorldModelRun(run, ds, out, cases, horizon)
        # The offline SDK starts a new history segment on resume. Replay earlier saved
        # rows and GIFs so the latest offline directory can be synced on its own.
        # The restored checkpoint supplies the final row's model to the trainer hook.
        curve = out / "curve.json"
        if curve.exists():
            for row in read(curve)[:-1]:
                tracker.log_validation(row["step"], row, model=None)
        yield tracker
    except BaseException:
        run.finish(exit_code=1)
        raise
    else:
        run.finish()
