"""Geometric telemetry is resumable and independent of the scientific stage outputs."""

import json
from pathlib import Path
import sqlite3
import sys
from types import SimpleNamespace

from PIL import Image
import pytest

from rechunk.artifacts import file_hash, read, write_json
from rechunk.geometric.tracking import DEFAULT_PROJECT, track_fit, tracking_options


def stage(tmp_path):
    root = tmp_path / "pilot"
    write_json(root / "plan.json", {"checksum": "fixed-scientific-plan"})
    out = root / "seeds/17/fit/neural"
    out.mkdir(parents=True)
    return out, root / "telemetry/seeds/17/fit/neural"


def tracker(out, **changes):
    kwargs = dict(
        job_type="world-model",
        name="pendulum-neural",
        config={"width": 8},
        total=8,
        signature="scientific-fit",
    )
    return track_fit(out, **{**kwargs, **changes})


class FakeOnline:
    """A W&B server records exactly the explicit history steps emitted by each session."""

    def __init__(self):
        self.steps = {}
        self.sessions = []
        self.Settings = lambda **kwargs: kwargs

    def init(self, **opts):
        self.sessions.append(opts)
        state = self.steps.setdefault(opts["id"], {})
        run = SimpleNamespace(
            step=(max(state) + 1 if state else 0),
            entity=opts.get("entity") or "geometric-tests",
            dir=str(Path(opts["dir"]) / "files"),
            url="https://test.invalid/offline-fake",
            define_metric=lambda *args, **kwargs: None,
            summary={},
            finish=lambda **kwargs: None,
        )

        def log(values, step, commit):
            assert commit and step >= run.step and step not in state
            state[step] = dict(values)
            run.step = step + 1

        run.log = log
        return run


def test_local_history_online_backfill_and_remote_resume(tmp_path, monkeypatch, capsys):
    service = FakeOnline()
    monkeypatch.setitem(sys.modules, "wandb", service)
    out, directory = stage(tmp_path)
    with tracking_options(mode="disabled", log_every=3), tracker(out) as log:
        assert log.directory == directory and not log.wandb_enabled
        assert [i for i in range(1, 9) if log.due(i)] == [1, 3, 6, 8]
        log.log(1, {"train/loss": 0.7})
        log.log(3, {"train/loss": 0.6, "validation/loss": 0.8})
        log.summary({"selection/best_update": 3})
        log.status("paused")
        with pytest.raises(RuntimeError, match="already active"):
            with tracker(out):
                pass
    assert "3/8" in capsys.readouterr().out and read(directory / "run.json")["status"] == "paused"
    assert not list(out.iterdir()) and not service.sessions
    with tracking_options(mode="online"), tracker(out) as log:
        assert log.wandb_enabled
        # A sparse backfill must never replace a previously observed validation value.
        log.log(3, {"train/loss": 99})
        log.log(6, {"train/loss": 0.2})
        log.summary({"selection/best_update": 6})
    with tracking_options(mode="online"), tracker(out) as log:
        log.log(6, {"train/loss": 994})
        log.log(8, {"train/loss": 0.1})
    r = read(directory / "run.json")
    assert len(service.sessions) == 2 and len(service.steps) == 1
    assert all(
        v["id"] == r["id"] and v["project"] == DEFAULT_PROJECT and v["resume"] == "allow"
        for v in service.sessions
    )
    assert list(service.steps[r["id"]]) == [1, 3, 6, 8]
    assert service.steps[r["id"]][3]["validation/loss"] == 0.8
    assert service.steps[r["id"]][6]["train/loss"] == 0.2
    assert read(directory / "summary.json")["metrics"]["selection/best_update"] == 6
    with pytest.raises(ValueError, match="scientific parents"), tracking_options(mode="disabled"):
        with tracker(out, signature="other-model"):
            pass
    with (
        pytest.raises(ValueError, match="destination"),
        tracking_options(mode="online", project="changed"),
    ):
        with tracker(out):
            pass


def test_real_offline_run_with_media_and_independent_resume_segment(tmp_path, monkeypatch):
    monkeypatch.setenv("WANDB_SILENT", "true")
    monkeypatch.setenv("WANDB_MODE", "offline")
    out, directory = stage(tmp_path)
    gif = tmp_path / "forecast.gif"
    Image.new("RGB", (24, 24), "black").save(
        gif,
        save_all=True,
        append_images=[Image.new("RGB", (24, 24), "white")],
        duration=100,
        loop=0,
    )
    sha = file_hash(gif)
    with tracker(out) as log:
        log.log(1, {"train/loss": 0.25}, media={"validation/forecast": gif})
        log.summary({"validation/best": 0.25}, media={"selected/forecast": gif})
        log.status("paused")
    gif.unlink()
    with tracker(out) as log:
        log.log(1, {"train/loss": 17.0})
        log.log(8, {"train/loss": 0.02})
    receipt = read(directory / "run.json")
    assert receipt["status"] == "completed" and receipt["mode"] == "offline"
    assert receipt["segments"][0]["dir"] != receipt["segments"][1]["dir"]
    for entry in receipt["segments"]:
        assert list(Path(entry["dir"]).glob("*.wandb"))
        assert list(Path(entry["dir"]).rglob("*.gif"))
    assert file_hash(directory / "attachments" / (sha + ".gif")) == sha
    with sqlite3.connect(directory / "metrics.sqlite3") as db:
        events = list(db.execute("select step, body from event order by step"))
    assert [step for step, _ in events] == [1, 8]
    assert json.loads(events[0][1])["metrics"]["train/loss"] == 0.25
    assert not list(out.iterdir())


def test_initialization_failure_explicit_and_retryable(tmp_path, monkeypatch):
    out, directory = stage(tmp_path)
    service = FakeOnline()
    monkeypatch.setitem(sys.modules, "wandb", service)

    def denied(**kwargs):
        raise RuntimeError("test authentication error")

    monkeypatch.setattr(service, "init", denied)
    with pytest.raises(RuntimeError, match="wandb login"), tracking_options(mode="online"):
        with tracker(out):
            pass
    assert read(directory / "run.json")["status"] == "failed"
    with tracking_options(mode="disabled"), tracker(out) as log:
        log.log(1, {"train/loss": 1.0})


def test_checkpoint_boundary_exit_marked_interrupted(tmp_path):
    out, directory = stage(tmp_path)
    with pytest.raises(SystemExit) as exc, tracking_options(mode="disabled"):
        with tracker(out) as log:
            log.log(3, {"train/loss": 0.71})
            raise SystemExit(75)
    assert exc.value.code == 75 and read(directory / "run.json")["status"] == "interrupted"
