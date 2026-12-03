"""Console progress and durable, optional W&B telemetry for geometric experiments."""

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
import fcntl
import json
import os
from pathlib import Path
import shutil
import sqlite3
import time
from uuid import uuid4

from rechunk.artifacts import digest, file_hash, read, serial, write_json

DEFAULT_PROJECT = "rechunk-geometric-corrections"
DEFAULT_LOG_EVERY = 50
_OPTIONS = ContextVar("geometric_tracking", default=None)


@dataclass(frozen=True)
class TrackingOptions:
    mode: str
    project: str
    entity: str | None
    log_every: int


def _options(mode=None, project=None, entity=None, log_every=None):
    mode = mode or os.environ.get("WANDB_MODE", "disabled")
    project = project or os.environ.get("RECHUNK_GEOMETRIC_WANDB_PROJECT") or DEFAULT_PROJECT
    entity = entity or os.environ.get("WANDB_ENTITY")
    if mode not in ("online", "offline", "disabled"):
        raise ValueError("Geometric W&B mode must be online, offline or disabled")
    if log_every is None:
        log_every = int(os.environ.get("RECHUNK_GEOMETRIC_LOG_EVERY", DEFAULT_LOG_EVERY))
    if type(log_every) is not int or log_every < 1:
        raise ValueError("log_every must be a positive update count")
    return TrackingOptions(mode, project, entity, log_every)


@contextmanager
def tracking_options(*, mode=None, project=None, entity=None, log_every=None):
    """Set runtime telemetry for a graph or individual fits, independently of scientific settings."""
    options = _options(mode, project, entity, log_every)
    token = _OPTIONS.set(options)
    try:
        yield options
    finally:
        _OPTIONS.reset(token)


def _location(out, job_type):
    out = Path(out).resolve()
    for path in (out, *out.parents):
        if (path / "plan.json").is_file():
            plan = read(path / "plan.json")
            job = out.relative_to(path) if out != path else Path(job_type)
            return path / "telemetry" / job, path.name, plan.get("checksum")
    return out.parent / ".geometric-telemetry" / out.name, out.name, None


def _media(directory, mapping):
    """Archive immutable bytes for a later offline sync or resumed online delivery."""
    attachments = {}
    for key, raw in (mapping or {}).items():
        source = Path(raw)
        suffix = source.suffix.lower()
        if suffix not in (".gif", ".mp4", ".png", ".jpg", ".jpeg"):
            raise ValueError(f"Unsupported geometric telemetry media {source}")
        sha = file_hash(source)
        target = directory / "attachments" / (sha + suffix)
        if not target.is_file() or file_hash(target) != sha:
            target.parent.mkdir(parents=True, exist_ok=True)
            temp = target.with_suffix(".tmp")
            shutil.copyfile(source, temp)
            temp.replace(target)
        attachments[key] = str(target.relative_to(directory))
    return attachments


def _values(directory, event):
    values = event["metrics"].copy()
    if event["media"]:
        import wandb

        for key, relative in event["media"].items():
            path = directory / relative
            if file_hash(path) != path.stem:
                raise ValueError(f"Changed geometric telemetry media {path}")
            if path.suffix in (".gif", ".mp4"):
                values[key] = wandb.Video(str(path), format=path.suffix[1:])
            else:
                values[key] = wandb.Image(str(path))
    return values


def _duration(seconds):
    seconds = max(0, int(seconds))
    return f"{seconds // 3600:02d}:{(seconds // 60) % 60:02d}:{seconds % 60:02d}"


class FitLog:
    def __init__(self, directory, name, total, options, db, run, step_metric):
        self.directory, self.name, self.total = directory, name, total
        self.options, self.db, self.run = options, db, run
        self.wandb_enabled = run is not None
        self.step_metric = step_metric
        self.started = time.monotonic()
        self.state = "completed"
        self.last = db.execute("SELECT max(step) FROM event").fetchone()[0]
        self.start_step = self.last or 0
        self.summary_path = directory / "summary.json"
        if run is not None:
            run.define_metric(step_metric)
            run.define_metric("*", step_metric=step_metric, step_sync=False)
            # For an online resume the server exposes the first uncommitted step.
            # Offline segments start empty, even when they share the same logical run ID.
            remote_next = int(run.step) if options.mode == "online" else 0
            if remote_next > (self.last + 1 if self.last is not None else 0):
                raise ValueError("Remote W&B history is ahead of the local geometric journal")
            for step, body in db.execute(
                "SELECT step, body FROM event WHERE step>=? ORDER BY step", (remote_next,)
            ):
                run.log(_values(directory, json.loads(body)), step=step, commit=True)
            if self.summary_path.exists():
                run.summary.update(_values(directory, read(self.summary_path)))

    def due(self, step):
        return step in (0, 1, self.total) or step % self.options.log_every == 0

    def log(self, step, metrics, *, media=None):
        """One immutable observation per recorded optimizer update; persist before delivery."""
        if type(step) is not int or step < 0 or (self.total is not None and step > self.total):
            raise ValueError(f"Invalid {self.step_metric} {step} for {self.total} planned steps")
        if self.last is not None and step <= self.last:
            # Training can repeat updates since the previous optimizer checkpoint.
            return
        if self.step_metric in metrics and metrics[self.step_metric] != step:
            raise ValueError("Metrics disagree with the recorded update")
        values = serial({**metrics, self.step_metric: step})
        event = {"metrics": values, "media": _media(self.directory, media)}
        with self.db:
            self.db.execute(
                "INSERT INTO event(step, body) VALUES(?, ?)",
                (step, json.dumps(event, allow_nan=False, separators=(",", ":"))),
            )
        self.last = step
        if self.run is not None:
            self.run.log(_values(self.directory, event), step=step, commit=True)
        elapsed = time.monotonic() - self.started
        if self.total is None:
            print(
                f"[{self.name}] {self.step_metric} {step}, elapsed {_duration(elapsed)}", flush=True
            )
            return
        advanced = step - self.start_step
        eta = _duration(elapsed / advanced * (self.total - step)) if advanced > 0 else "—"
        # Include the observed train and validation values in headless/slurm logs too.
        fields = [
            f"{k}={v:.5g}"
            for k, v in values.items()
            if isinstance(v, (int, float)) and "loss" in k.lower()
        ]
        percent = 100 * step / self.total if self.total else 100
        filled = int(percent / 5)
        bar = "#" * filled + "-" * (20 - filled)
        print(
            f"[{self.name}] [{bar}] {step}/{self.total} ({percent:.1f}%) "
            f"elapsed {_duration(elapsed)} ETA {eta} {' '.join(fields)}".rstrip(),
            flush=True,
        )

    def summary(self, mapping, *, media=None):
        previous = (
            read(self.summary_path) if self.summary_path.exists() else {"metrics": {}, "media": {}}
        )
        event = dict(
            metrics=serial({**previous["metrics"], **mapping}),
            media={**previous["media"], **_media(self.directory, media)},
        )
        write_json(self.summary_path, event)
        if self.run is not None:
            self.run.summary.update(_values(self.directory, event))

    def status(self, status):
        self.state = status


@contextmanager
def track_fit(out, *, job_type, name, config, total, signature=None, step_metric="optimizer_step"):
    """Track one fit using an independent W&B run and a journal outside all stage receipts."""
    if total is not None and (type(total) is not int or total < 0):
        raise ValueError("total must be a nonnegative update count")
    options = _OPTIONS.get() or _options()
    directory, group, plan_checksum = _location(out, job_type)
    directory.mkdir(parents=True, exist_ok=True)
    identity = dict(
        job_type=job_type,
        signature=signature or digest(config),
        total=total,
        step_metric=step_metric,
        plan_checksum=plan_checksum,
    )
    receipt_file = directory / "run.json"
    with (directory / "writer.lock").open("a") as lock:
        # Never wait behind a running trainer trying to backfill its in-flight journal.
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"A tracker is already active for {name} in {directory}") from exc
        if receipt_file.is_file():
            info = read(receipt_file)
            if any(info[k] != v for k, v in identity.items()):
                raise ValueError(
                    f"Geometric telemetry identity or scientific parents changed at {directory}"
                )
        else:
            if (directory / "metrics.sqlite3").exists():
                raise ValueError(
                    f"Geometric tracking journal is missing its identity at {directory}"
                )
            info = {**identity, "id": uuid4().hex[:16], "segments": []}
        if options.mode != "disabled" and info["segments"]:
            if options.project != info["project"] or (
                options.entity and info.get("entity") and info["entity"] != options.entity
            ):
                raise ValueError(
                    f"Requested W&B destination differs from existing telemetry at {directory}"
                )
        info.update(mode=options.mode, status="running", name=name)
        write_json(receipt_file, info)
        units = f"{total} planned updates" if total is not None else f"tracking {step_metric}"
        print(f"[{name}] {units} | metrics {directory}", flush=True)
        db = sqlite3.connect(directory / "metrics.sqlite3")
        run = None
        try:
            db.execute(
                "CREATE TABLE IF NOT EXISTS event(step INTEGER PRIMARY KEY, body TEXT NOT NULL)"
            )
            if options.mode != "disabled":
                import wandb

                segment = directory / "sessions" / uuid4().hex[:12]
                segment.mkdir(parents=True)
                entity = options.entity or info.get("entity")
                try:
                    run = wandb.init(
                        project=options.project,
                        entity=entity,
                        group=group,
                        job_type=job_type,
                        id=info["id"],
                        name=name,
                        dir=str(segment),
                        mode=options.mode,
                        resume="allow" if options.mode == "online" else None,
                        config=serial(
                            {
                                **config,
                                "geometric_fit_signature": identity["signature"],
                                "geometric_plan_checksum": plan_checksum,
                            }
                        ),
                        reinit="create_new",
                        save_code=False,
                        settings=wandb.Settings(disable_git=True, console="off"),
                    )
                except Exception as exc:
                    raise RuntimeError(
                        f"W&B {options.mode} initialization failed for {options.project}. "
                        "For online tracking run 'wandb login' or configure WANDB_API_KEY; "
                        "offline tracking saves a local segment for later 'wandb sync'."
                    ) from exc
                info["project"] = options.project
                info["entity"] = run.entity or entity
                info["segments"].append(dict(mode=options.mode, dir=str(Path(run.dir).parent)))
                if options.mode == "online":
                    info["url"] = run.url
                write_json(receipt_file, info)
                destination = run.url if options.mode == "online" else info["segments"][-1]["dir"]
                print(f"[{name}] W&B {options.mode} {options.project}: {destination}", flush=True)
            tracker = FitLog(directory, name, total, options, db, run, step_metric)
            yield tracker
            if run is not None:
                run.summary["tracking_status"] = tracker.state
                run.finish(exit_code=0 if tracker.state == "completed" else 1)
            info["status"] = tracker.state
        except BaseException as exc:
            interrupted = isinstance(exc, KeyboardInterrupt) or (
                isinstance(exc, SystemExit) and exc.code == 75
            )
            info["status"] = "interrupted" if interrupted else "failed"
            if run is not None:
                try:
                    run.finish(exit_code=1)
                except Exception as finish_error:
                    exc.add_note(f"W&B session finalization also failed: {finish_error}")
            raise
        finally:
            write_json(receipt_file, info)
            db.close()
