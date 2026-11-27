"""Durable policy-fit metrics with independent training and closed-loop checkpoint axes."""

from contextlib import contextmanager
import fcntl
import json
import math
import os
from pathlib import Path
import sqlite3
import threading
from uuid import uuid4
import warnings

from rechunk.artifacts import digest, file_hash, read, serial, write_json


DEFAULT_PROJECT = "rechunk-pusht-policy-training"
TRAIN_AXIS = "train/update"
EVAL_AXIS = "closed_loop/checkpoint_update"


class PolicyRun:
    def __init__(self, out, database, run, config):
        self.out = out
        self.database = database
        self.run = run
        self.config = config
        self.lock = threading.RLock()
        # The server's next history step is the first event requiring delivery.
        # Offline runs instead replay the journal into a self-contained new segment.
        self.next_event = int(run.step) if run is not None else 0
        if run is not None:
            run.define_metric(TRAIN_AXIS)
            run.define_metric(EVAL_AXIS)
            for key in ("flow_loss", "supervised_targets"):
                run.define_metric(f"train/{key}", step_metric=TRAIN_AXIS, step_sync=False)
            run.define_metric("closed_loop/*", step_metric=EVAL_AXIS, step_sync=False)
        available = database.execute("SELECT count(*) FROM event").fetchone()[0]
        if self.next_event > available:
            raise ValueError("W&B history is ahead of this stage's durable event journal")

    def _deliver(self):
        if self.run is None:
            return
        for seq, body in self.database.execute(
            "SELECT seq, body FROM event WHERE seq > ? ORDER BY seq", (self.next_event,)
        ):
            event = json.loads(body)
            values = event["metrics"]
            if "media" in event:
                from wandb import Video

                media = event["media"]
                path = self.out / media["path"]
                if not path.is_file():
                    warnings.warn(
                        f"Rollout GIF is unavailable at {path}; logging its evaluation metrics",
                        RuntimeWarning,
                    )
                elif file_hash(path) != media["sha256"]:
                    raise ValueError(f"Changed closed-loop rollout GIF: {path}")
                else:
                    values["closed_loop/rollout"] = Video(
                        str(path),
                        format="gif",
                        caption=f"Fixed reset at checkpoint {values[EVAL_AXIS]}",
                    )
            self.run.log(values, step=seq - 1, commit=True)
            self.next_event = seq

    def _record(self, kind, update, event):
        """A SQLite commit precedes every SDK call, including the first delivery attempt."""
        body = json.dumps(serial(event), sort_keys=True, allow_nan=False, separators=(",", ":"))
        with self.lock:
            row = self.database.execute(
                "SELECT body FROM event WHERE kind=? AND update_step=?", (kind, update)
            ).fetchone()
            if row is None:
                self.database.execute(
                    "INSERT INTO event(kind, update_step, body) VALUES (?, ?, ?)",
                    (kind, update, body),
                )
                self.database.commit()
            elif row[0] != body and kind != "train":
                previous = json.loads(row[0])
                old_media = previous.pop("media", None)
                current = dict(event)
                new_media = current.pop("media", None)
                if previous != current or (old_media and new_media and old_media != new_media):
                    raise ValueError(
                        f"Conflicting closed-loop outcome for checkpoint update {update}"
                    )
                # A resumed worker can make the optional GIF available after the
                # scientific metrics have already been committed to W&B.
                if new_media and not old_media and kind == "eval":
                    self._record(
                        "media", update, {"metrics": {EVAL_AXIS: update}, "media": new_media}
                    )
            elif row[0] != body:
                previous = json.loads(row[0])["metrics"]
                if previous.get("train/supervised_targets") != event["metrics"].get(
                    "train/supervised_targets"
                ):
                    raise ValueError(
                        f"Different supervised target count at optimizer update {update}"
                    )
                if not math.isclose(
                    previous["train/flow_loss"],
                    event["metrics"]["train/flow_loss"],
                    rel_tol=1e-5,
                    abs_tol=1e-7,
                ):
                    warnings.warn(
                        f"Recomputed training loss differs at update {update}; retaining its first observation",
                        RuntimeWarning,
                        stacklevel=3,
                    )
            self._deliver()

    def log_training(self, step, loss, *, targets=None):
        """Record the conditional flow-matching MSE of this optimizer update."""
        if isinstance(step, bool) or int(step) != step or step < 1 or not math.isfinite(loss):
            raise ValueError("Expected a positive optimizer update and finite flow loss")
        metrics = {TRAIN_AXIS: int(step), "train/flow_loss": float(loss)}
        if targets is not None:
            if isinstance(targets, bool) or int(targets) != targets or targets < 0:
                raise ValueError(
                    "The cumulative number of supervised targets must be a nonnegative integer"
                )
            metrics["train/supervised_targets"] = int(targets)
        self._record("train", int(step), {"metrics": metrics})

    def log_evaluation(self, result):
        """Log a completed fixed-reset rollout evaluation, even if training advanced meanwhile."""
        step = int(result["step"])
        if (
            isinstance(result["step"], bool)
            or step != result["step"]
            or step < 1
            or not result["checkpoint_hash"]
        ):
            raise ValueError(
                "The closed-loop result must identify its evaluated weights and update"
            )
        n, successes = result["episodes"], result["successes"]
        if n < 1 or int(n) != n or not 0 <= successes <= n or int(successes) != successes:
            raise ValueError("Invalid closed-loop episode counts")
        if not math.isclose(result["success_rate"], successes / n):
            raise ValueError("Closed-loop success fraction disagrees with the fixed-reset counts")
        metrics = {
            EVAL_AXIS: step,
            "closed_loop/checkpoint_hash": result["checkpoint_hash"],
            "closed_loop/episodes": int(n),
            "closed_loop/successes": int(successes),
            "closed_loop/success_rate": result["success_rate"],
        }
        for key in (
            "mean_final_overlap",
            "mean_max_overlap",
            "mean_final_position_error",
            "native_steps",
        ):
            value = result.get(key)
            if value is None:
                continue
            if not math.isfinite(value):
                raise ValueError(f"Invalid closed-loop {key}")
            metrics[f"closed_loop/{key}"] = value
        event = {"metrics": metrics}
        if "rollouts" in result:
            if len(result["rollouts"]) != n:
                raise ValueError("The fixed-reset case count differs from the evaluation summary")
            event["rollouts_sha256"] = digest(result["rollouts"])
        if result.get("rollout_gif"):
            path = (self.out / result["rollout_gif"]).resolve()
            if not path.is_relative_to(self.out) or path.suffix.lower() != ".gif":
                raise ValueError("A rollout GIF must be inside its policy stage directory")
            if path.is_file():
                event["media"] = {
                    "path": str(path.relative_to(self.out)),
                    "sha256": file_hash(path),
                }
        self._record("eval", step, event)

    def finish_metrics(
        self, last_step, best_step=None, best_checkpoint_hash=None, last_checkpoint_hash=None
    ):
        """Persist the checkpoint selector's final decision and the last observed metrics."""
        with self.lock:
            policy = self.config.get("policy", self.config)
            summary = {
                "last_training_update": int(last_step),
                "policy_stage": policy.get("method", self.out.name),
                "warm_start_hash": self.config.get("warm_start_hash"),
            }
            for kind, prefix in (("train", "last_train"), ("eval", "last_closed_loop")):
                row = self.database.execute(
                    "SELECT body FROM event WHERE kind=? ORDER BY update_step DESC LIMIT 1", (kind,)
                ).fetchone()
                if row:
                    summary.update(
                        {
                            f"{prefix}_{name.split('/', 1)[1]}": val
                            for name, val in json.loads(row[0])["metrics"].items()
                        }
                    )
            if (
                last_checkpoint_hash is not None
                and summary.get("last_closed_loop_checkpoint_update") == int(last_step)
                and summary["last_closed_loop_checkpoint_hash"] != last_checkpoint_hash
            ):
                raise ValueError("Last checkpoint differs from its final closed-loop evaluation")
            if best_step is not None:
                row = self.database.execute(
                    "SELECT body FROM event WHERE kind='eval' AND update_step=?", (int(best_step),)
                ).fetchone()
                if row is None:
                    raise ValueError("Selected checkpoint has no recorded closed-loop evaluation")
                best = json.loads(row[0])["metrics"]
                if (
                    best_checkpoint_hash is not None
                    and best["closed_loop/checkpoint_hash"] != best_checkpoint_hash
                ):
                    raise ValueError("Selected checkpoint differs from the evaluated weights")
                summary.update(
                    {f"best_closed_loop_{name.split('/', 1)[1]}": val for name, val in best.items()}
                )
            summary.update(
                best_step=best_step,
                best_checkpoint_hash=best_checkpoint_hash,
                last_checkpoint_hash=last_checkpoint_hash,
            )
            # The summary remains recoverable even if run.finish or the SDK interrupts.
            write_json(self.out / "wandb-summary.json", summary)
            self._deliver()
            if self.run is not None:
                self.run.summary.update(summary)


@contextmanager
def track_policy_run(
    out, *, config, signature, project=DEFAULT_PROJECT, mode="online", group=None, entity=None
):
    """Open one stable W&B run per stage. Disabled mode keeps the same local journal."""
    if mode not in ("online", "offline", "disabled"):
        raise ValueError("Policy tracking mode must be online, offline or disabled")
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    record = out / "wandb-run.json"
    journal = out / "wandb-events.sqlite3"
    identity = {"project": project, "signature": signature, "group": group}
    entity = entity or os.getenv("WANDB_ENTITY")
    with (out / "wandb-tracking.lock").open("a") as writer:
        fcntl.flock(writer, fcntl.LOCK_EX)
        if record.exists():
            receipt = read(record)
            if any(receipt.get(k) != v for k, v in identity.items()):
                raise ValueError("Policy W&B stage signature, group or project changed")
            if entity and receipt.get("entity") and entity != receipt["entity"]:
                raise ValueError("Policy W&B entity changed")
            entity = entity or receipt.get("entity")
        else:
            if journal.exists():
                raise ValueError("Policy tracking journal has lost its W&B run identity")
            receipt = {
                **identity,
                "id": uuid4().hex[:16],
                "entity": entity,
                "url": None,
                "segments": [],
            }
            write_json(record, receipt)
        db = sqlite3.connect(journal, check_same_thread=False)
        run = None
        try:
            db.execute(
                "CREATE TABLE IF NOT EXISTS event (seq INTEGER PRIMARY KEY, kind TEXT NOT NULL, "
                "update_step INTEGER NOT NULL, body TEXT NOT NULL, UNIQUE(kind, update_step))"
            )
            if mode != "disabled":
                import wandb

                # Separate session directories also work for two resumes in the same second.
                session = out / "wandb-segments" / uuid4().hex[:12]
                session.mkdir(parents=True)
                policy = config.get("policy", config)
                run = wandb.init(
                    project=project,
                    entity=entity,
                    id=receipt["id"],
                    group=group,
                    name=f"{config.get('task', 'pusht')}-{policy.get('method', out.name)}-s{policy.get('seed', 0)}",
                    dir=str(session),
                    mode=mode,
                    resume="allow" if mode == "online" else None,
                    config=serial({**config, "stage_signature": signature}),
                    job_type="policy-fit",
                    reinit="create_new",
                    save_code=False,
                    settings=wandb.Settings(disable_git=True, console="off"),
                )
                receipt.update(entity=run.entity or entity, files_dir=str(run.dir))
                if mode == "online":
                    receipt["url"] = run.url
                receipt["segments"].append({"mode": mode, "files_dir": str(run.dir)})
            receipt.update(mode=mode, status="running")
            write_json(record, receipt)
            tracker = PolicyRun(out, db, run, config)
            tracker._deliver()
            old_summary = out / "wandb-summary.json"
            if run is not None and old_summary.exists():
                run.summary.update(read(old_summary))
            yield tracker
            tracker._deliver()
        except BaseException:
            receipt["status"] = "interrupted"
            write_json(record, receipt)
            if run is not None:
                run.finish(exit_code=1)
            raise
        else:
            if run is not None:
                run.finish()
            receipt["status"] = "completed" if (out / "wandb-summary.json").exists() else "closed"
            write_json(record, receipt)
        finally:
            db.close()
