"""Offline policy tracking, including delayed simulation results and process restarts."""

from pathlib import Path
import sqlite3
from types import SimpleNamespace

import pytest
from PIL import Image

from rechunk.artifacts import read
from rechunk.policies.wandb_tracking import (
    DEFAULT_PROJECT,
    EVAL_AXIS,
    TRAIN_AXIS,
    track_policy_run,
)


@pytest.fixture(autouse=True)
def isolated_entity(monkeypatch):
    monkeypatch.delenv("WANDB_ENTITY", raising=False)


def track(out, mode):
    config = {"task": "pusht", "policy": {"method": "R", "seed": 13}, "warm_start_hash": "warm"}
    return track_policy_run(out, config=config, signature="stage-signature", mode=mode, group="s13")


def outcome(step=10):
    return dict(
        step=step,
        checkpoint_hash=f"weight-{step}",
        episodes=2,
        successes=1,
        success_rate=0.5,
        mean_final_overlap=0.67,
        mean_max_overlap=0.73,
        mean_final_position_error=None,
        native_steps=11,
        rollouts=[{"seed": 10, "success": True}, {"seed": 11, "success": False}],
    )


def test_offline_delayed_rollout_and_complete_resumed_segment(tmp_path, monkeypatch):
    import wandb

    data = []
    sdk_log = wandb.Run.log

    def log(run, values, *args, **kwargs):
        data.append((kwargs["step"], values.copy()))
        return sdk_log(run, values, *args, **kwargs)

    monkeypatch.setattr(wandb.Run, "log", log)
    path = tmp_path / "rollout.gif"
    a, b = [Image.new("RGB", (20, 20), color) for color in ("green", "black")]
    a.save(path, append_images=[b], save_all=True, duration=100, loop=0)
    early = {**outcome(), "rollout_gif": str(path.relative_to(tmp_path))}
    with track(tmp_path, "offline") as tracker:
        tracker.log_training(10, 0.6, targets=80)
        tracker.log_training(20, 0.4, targets=160)
        # The worker can finish the checkpoint-10 simulation after update 20.
        tracker.log_evaluation(early)
        tracker.log_evaluation(early)
    progress = read(tmp_path / "wandb-run.json")
    assert progress["project"] == DEFAULT_PROJECT and progress["url"] is None
    assert progress["status"] == "closed"
    assert [step for step, _ in data] == [0, 1, 2]
    assert [d[TRAIN_AXIS] for _, d in data[:2]] == [10, 20]
    assert data[2][1][EVAL_AXIS] == 10 and isinstance(
        data[2][1]["closed_loop/rollout"], wandb.Video
    )
    data.clear()
    with track(tmp_path, "offline") as tracker:
        tracker.log_training(20, 0.4, targets=160)
        tracker.log_evaluation(early)
        tracker.log_evaluation(outcome(20))
        tracker.finish_metrics(
            last_step=20,
            best_step=10,
            best_checkpoint_hash="weight-10",
            last_checkpoint_hash="weight-20",
        )
    receipt = read(tmp_path / "wandb-run.json")
    assert receipt["status"] == "completed" and receipt["id"] == progress["id"]
    assert [step for step, _ in data] == [0, 1, 2, 3]
    assert data[3][1]["closed_loop/episodes"] == 2
    assert data[3][1]["closed_loop/mean_max_overlap"] == 0.73
    assert len(receipt["segments"]) == 2
    for segment in receipt["segments"]:
        media = list((Path(segment["files_dir"]) / "media").rglob("*.gif"))
        assert len(media) == 1
        with Image.open(media[0]) as gif:
            assert gif.n_frames == 2 and gif.info["duration"] == 100
    summary = read(tmp_path / "wandb-summary.json")
    assert summary["best_closed_loop_checkpoint_update"] == 10
    assert summary["last_closed_loop_checkpoint_update"] == 20
    assert summary["last_train_flow_loss"] == 0.4
    assert summary["best_checkpoint_hash"] == "weight-10" and summary["policy_stage"] == "R"
    assert summary["warm_start_hash"] == "warm"


def test_online_protocol_recovers_unacknowledged_journal_without_network(tmp_path, monkeypatch):
    import wandb

    remote = []
    definitions = []
    fail = True

    def sdk_init(**opts):
        def log(data, *, step, commit):
            nonlocal fail
            assert step == len(remote) and commit
            if fail and step == 1:
                fail = False
                raise RuntimeError("simulated SDK interruption")
            remote.append(data.copy())

        assert opts["resume"] == "allow" and opts["mode"] == "online"
        return SimpleNamespace(
            step=len(remote),
            dir=str(tmp_path),
            entity="test",
            url="mock-url",
            define_metric=lambda name, **kw: definitions.append((name, kw)),
            log=log,
            summary={},
            finish=lambda **kw: None,
        )

    monkeypatch.setattr(wandb, "init", sdk_init)
    with pytest.raises(RuntimeError, match="interruption"):
        with track(tmp_path, "online") as tracker:
            tracker.log_training(5, 1.2)
            tracker.log_evaluation(outcome())
    assert read(tmp_path / "wandb-run.json")["status"] == "interrupted"
    with track(tmp_path, "online") as tracker:
        assert len(remote) == 2  # The previous SDK failure persisted the full evaluation locally.
        tracker.log_evaluation(outcome())
        tracker.log_training(20, 0.2)
        tracker.finish_metrics(20, best_step=10)
    assert len(remote) == 3 and remote[1][EVAL_AXIS] == 10
    assert ("train/flow_loss", {"step_metric": TRAIN_AXIS, "step_sync": False}) in definitions
    assert ("closed_loop/*", {"step_metric": EVAL_AXIS, "step_sync": False}) in definitions


def test_disabled_preserves_first_training_observation_and_detects_conflicting_eval(tmp_path):
    with track(tmp_path, "disabled") as tracker:
        tracker.log_training(1, 0.25, targets=8)
        with pytest.warns(RuntimeWarning, match="retaining"):
            tracker.log_training(1, 0.3, targets=8)
        tracker.log_evaluation(outcome())
        # Swapping the two fixed-reset outcomes would leave the scalar success rate unchanged.
        with pytest.raises(ValueError, match="Conflicting"):
            tracker.log_evaluation(
                {
                    **outcome(),
                    "rollouts": [{"seed": 10, "success": False}, {"seed": 11, "success": True}],
                }
            )
        with pytest.raises(ValueError, match="evaluated weights"):
            tracker.finish_metrics(10, best_step=10, best_checkpoint_hash="wrong-model")
        tracker.finish_metrics(10)
    receipt = read(tmp_path / "wandb-run.json")
    assert receipt["segments"] == [] and receipt["mode"] == "disabled"
    assert read(tmp_path / "wandb-summary.json")["last_train_flow_loss"] == 0.25
    with sqlite3.connect(tmp_path / "wandb-events.sqlite3") as db:
        assert db.execute("SELECT count(*) FROM event").fetchone() == (2,)
    with pytest.raises(ValueError, match="stage signature"):
        with track_policy_run(tmp_path, config={}, signature="other", mode="disabled", group="s13"):
            pytest.fail("a different training stage reused the event journal")


def test_late_optional_media_adds_one_event_without_duplicating_rollout_metrics(tmp_path):
    result = {**outcome(), "rollout_gif": "first.gif"}
    with track(tmp_path, "disabled") as tracker:
        tracker.log_evaluation(result)
        Image.new("RGB", (12, 8), "navy").save(tmp_path / "first.gif", format="GIF")
        tracker.log_evaluation(result)
        tracker.log_evaluation(result)
    with sqlite3.connect(tmp_path / "wandb-events.sqlite3") as db:
        rows = db.execute("SELECT kind, update_step FROM event ORDER BY seq").fetchall()
        assert rows == [("eval", 10), ("media", 10)]
