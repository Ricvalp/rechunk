"""Publish the finished whole-trajectory evaluation as one W&B run."""

import fcntl
import os
from pathlib import Path

from rechunk.artifacts import digest, file_hash, read, write_json
from rechunk.models.wandb_tracking import DEFAULT_PROJECT

PUBLICATION_SCHEMA = 2


def _table(wandb, rows, columns):
    """Keep denominators, units and any additional reporter metrics in the table."""
    fields = list(columns)
    fields.extend(sorted({key for row in rows for key in row}.difference(fields)))
    return wandb.Table(
        columns=fields, data=[[row.get(key) for key in fields] for row in rows]
    )


def publish_trajectory_run(report, manifest, directory, mode):
    """Return the receipt, including the remote run URL for a completed online upload."""
    if mode not in {"disabled", "offline", "online"}:
        raise ValueError("W&B mode must be disabled, offline or online")
    out = Path(directory).resolve()
    out.mkdir(parents=True, exist_ok=True)
    receipt_path = out / "wandb-run.json"
    receipt = {
        "status": "disabled" if mode == "disabled" else "completed",
        "mode": mode,
        "project": DEFAULT_PROJECT,
        "entity": os.environ.get("WANDB_ENTITY"),
        "evaluation_id": manifest["evaluation_id"],
        "run_id": None,
        "url": None,
    }
    if mode == "disabled":
        if not receipt_path.exists():
            write_json(receipt_path, receipt)
        return receipt

    import wandb

    paths = {
        k: Path(report[k])
        for k in ("summary", "curves", "episodes", "plot", "endpoint_plot")
    }
    gifs = {int(eid): Path(path) for eid, path in report["gifs"].items()}
    cohort = {e["episode_id"]: e["steps"] for e in manifest["episodes"]}
    if set(gifs) != set(cohort) or len(cohort) != len(manifest["episodes"]):
        raise ValueError(
            "The forecast GIFs must match the complete declared episode cohort"
        )
    content = digest(
        {
            "evaluation_id": manifest["evaluation_id"],
            "files": {k: file_hash(p) for k, p in paths.items()},
            "gifs": {str(eid): file_hash(p) for eid, p in gifs.items()},
        }
    )
    run_id = "traj-" + content[:20]
    receipt.update(
        run_id=run_id, content_sha256=content, publication_schema=PUBLICATION_SCHEMA
    )
    with (out / "wandb-publish.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if receipt_path.exists():
            previous = read(receipt_path)
            if (
                previous.get("status"),
                previous.get("mode"),
                previous.get("run_id"),
                previous.get("publication_schema"),
            ) == ("completed", mode, run_id, PUBLICATION_SCHEMA) and (
                not receipt["entity"] or receipt["entity"] == previous.get("entity")
            ):
                return previous

        summary = read(paths["summary"])
        curves = read(paths["curves"])
        episodes = read(paths["episodes"])
        config = {**manifest, "publication_content_sha256": content}
        run_name = f"{manifest['task']} {manifest['split']} whole-trajectory forecasts"
        ensemble = manifest.get("models", {}).get("ensemble", {})
        if ensemble.get("source_run"):
            run_name += f" · member {ensemble['selected_member']} · update {ensemble['selected_update']}"
        with wandb.init(
            project=DEFAULT_PROJECT,
            entity=receipt["entity"],
            id=run_id,
            name=run_name,
            job_type="world-model-evaluation",
            group=f"{manifest['task']}-{manifest['split']}",
            tags=["whole-trajectory", manifest["split"]],
            dir=str(out),
            mode=mode,
            resume="allow" if mode == "online" else None,
            config=config,
            save_code=False,
            settings=wandb.Settings(disable_git=True),
        ) as run:
            metric_cols = ["model", "metric", "unit"]
            means = [
                "eligible_episodes",
                "open_loop_n",
                "teacher_forced_n",
                "paired_n",
                "open_loop_mean",
                "teacher_forced_mean",
                "paired_delta_mean",
            ]
            media = {
                "metrics/forecast_curves": _table(
                    wandb, curves, ["horizon", "seconds", *metric_cols, *means]
                ),
                "metrics/endpoint_summary": _table(
                    wandb, summary["endpoints"], [*metric_cols, *means]
                ),
                "metrics/trajectory_means": _table(
                    wandb, summary["trajectory_means"], [*metric_cols, *means]
                ),
                "metrics/episode_endpoints": _table(
                    wandb,
                    episodes,
                    [
                        "episode_id",
                        "horizon",
                        *metric_cols,
                        "open_loop",
                        "teacher_forced",
                        "paired_delta",
                    ],
                ),
                "figures/forecast_errors": wandb.Image(
                    str(paths["plot"]), caption="Error by forecast lead"
                ),
                "figures/paired_endpoints": wandb.Image(
                    str(paths["endpoint_plot"]), caption="Paired episode endpoints"
                ),
            }
            for eid, steps in cohort.items():
                media[f"forecasts/episode-{eid}"] = wandb.Video(
                    str(gifs[eid]),
                    format="gif",
                    caption=f"{manifest['task']} {manifest['split']} episode {eid}, {steps} native commands",
                )
            run.log(media)
            run.summary["evaluation_id"] = manifest["evaluation_id"]
            run.summary["episode_count"] = len(cohort)
            run.summary["native_commands"] = sum(cohort.values())
            receipt.update(
                entity=run.entity or receipt["entity"],
                url=run.url if mode == "online" else None,
                files_dir=str(run.dir),
            )
        write_json(receipt_path, receipt)
    return receipt
