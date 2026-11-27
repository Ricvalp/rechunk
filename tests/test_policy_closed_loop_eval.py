"""Development simulation queue tests use independent temporary data and checkpoints."""

import numpy as np
import pytest
import torch
from PIL import Image

from rechunk.artifacts import file_hash, read, write_json
from rechunk.data import Dataset
from rechunk.data.prepare import _finish
from rechunk.policies import closed_loop_eval as evaluation
from rechunk.policies.network import TemporalUNet
from rechunk.policies.records import data_ids
from rechunk.policies.training import resolved


def fixture_dataset(root, task):
    directory = root / "original_data" / task
    directory.mkdir(parents=True)
    rng = np.random.default_rng(84)
    dims = 5 if task == "pusht" else 4
    np.save(directory / "obs.npy", rng.normal(size=(60, dims)))
    commands = rng.normal(size=(60, 2))
    if task == "pusht":
        commands = commands * 25 + 256
    np.save(directory / "actions.npy", commands)
    _finish(root, task, directory, [6] * 10, ("obs", "actions"), {})
    return Dataset.open(root, task)


def snapshot(stage, ds, step, net):
    cfg = resolved({"method": "R", "seed": 123, "H": 6, "K": 2, "M": 1, "width": 8})
    checkpoint = stage / "snapshots" / f"step-{step:06d}" / "checkpoint.pt"
    checkpoint.parent.mkdir(parents=True)
    torch.save(
        dict(
            **data_ids(ds),
            task=ds.task,
            cfg=cfg,
            ema=net.state_dict(),
            step=step,
            history_dim=17 if ds.task == "pusht" else 13,
        ),
        checkpoint,
    )
    write_json(
        checkpoint.with_name("manifest.json"),
        dict(
            **data_ids(ds),
            task=ds.task,
            cfg=cfg,
            completed_updates=step,
            status="completed",
            source_training_status="partial",
            checkpoint_hash=file_hash(checkpoint),
        ),
    )
    return checkpoint


@pytest.mark.parametrize(
    "task,metric",
    [
        ("single_route", "mean_final_position_error"),
        ("pusht", "mean_final_overlap"),
    ],
)
def test_native_rollouts_and_recovery(tmp_path, monkeypatch, task, metric):
    ds = fixture_dataset(tmp_path / "data", task)
    stage = tmp_path / "stage"
    options = {
        "total_steps": 3,
        "eval_every": 2,
        "episodes": 2,
        "episode_steps": 5,
        "cpu_threads": 1,
    }
    plan = read(evaluation.initialize_queue(stage, ds, **options))
    assert plan["steps"] == [2, 3] and plan["seeds"] == [81000, 81001]
    with pytest.raises(ValueError, match="conflicting"):
        evaluation.initialize_queue(stage, ds, **{**options, "episode_steps": 3})

    net = TemporalUNet(17 if task == "pusht" else 13, 8)
    first = snapshot(stage, ds, 2, net)
    evaluation.enqueue_snapshot(stage, 2)
    with pytest.raises(ValueError, match="missing scheduled"):
        evaluation.finish_queue(stage)
    assert evaluation.run_worker(stage, once=True) == "waiting_for_training"
    assert evaluation.selected_checkpoint(stage) == first
    # Simulate interruption after the last episode and before final result publication.
    result_path = stage / "closed_loop" / "results" / "00000002.json"
    result = read(result_path)
    assert result["native_steps"] == 10 and result["episodes"] == 2
    assert result[metric] is not None and result["device"] == "cpu"
    assert [r["seed"] for r in result["rollouts"]] == plan["seeds"]
    assert all(r["policy_calls"] == 3 for r in result["rollouts"])
    assert all(r["calls_with_retained_cache"] == 2 for r in result["rollouts"])
    assert all(r["generation_evaluations"] == 3 for r in result["rollouts"])
    with Image.open(stage / result["rollout_gif"]) as gif:
        assert gif.n_frames == 6 and gif.info["duration"] == 100
    result_path.unlink()
    with monkeypatch.context() as context:

        def forbid_rollout(*args, **kwargs):
            pytest.fail("previously completed physical episode rerun")

        context.setattr("rechunk.evaluation.policy.rollout", forbid_rollout)
        evaluation.run_worker(stage, once=True)
    assert read(result_path) == result

    # An archive without its request is recovered at finish. Identical weights and
    # paired resets give identical endpoints, so the earliest update wins.
    snapshot(stage, ds, 3, net)
    evaluation.finish_queue(stage)
    if task == "single_route":
        # The standalone child must find the right Python/data, drain and terminate.
        child = evaluation.start_worker(stage)
        try:
            assert child.wait(timeout=45) == 0, (stage / "closed_loop" / "worker.log").read_text()
        finally:
            if child.poll() is None:
                child.kill()
                child.wait()
    else:
        assert evaluation.run_worker(stage, once=True) == "completed"
    next_result = read(result_path.with_name("00000003.json"))
    assert next_result[metric] == result[metric]
    assert (stage / "best.pt").resolve() == first and read(stage / "best.json")["best_step"] == 2
    assert read(stage / "closed_loop" / "worker.json")["evaluated_steps"] == [2, 3]
    assert evaluation.selected_checkpoint(stage) == first
    first.write_bytes(b"tampered")
    with pytest.raises(ValueError, match="immutable snapshot"):
        evaluation.selected_checkpoint(stage)


def test_rank_preserves_success_priority_then_task_specific_tie_break():
    rank = evaluation._result_rank
    base = {"task": "pusht", "success_rate": 0.5, "step": 2, "mean_final_overlap": 0.4}
    assert rank({**base, "success_rate": 0.6, "mean_final_overlap": 0.1}) > rank(base)
    assert rank({**base, "mean_final_overlap": 0.6, "step": 9}) > rank(base)
    assert rank({**base, "step": 1}) > rank(base)
    assert rank(base) > rank({**base, "mean_final_overlap": None})
    toy = {"task": "two_routes", "success_rate": 0, "step": 3, "mean_final_position_error": 0.8}
    assert rank({**toy, "mean_final_position_error": 0.7, "step": 20}) > rank(toy)


def test_reject_frozen_resets_and_snapshot_lineage(tmp_path):
    ds = fixture_dataset(tmp_path / "data", "single_route")
    stage = tmp_path / "stage"
    with pytest.raises(ValueError, match="overlap"):
        evaluation.initialize_queue(stage, ds, total_steps=1, eval_every=1, seed_base=96999)
    evaluation.initialize_queue(stage, ds, total_steps=1, eval_every=2)
    checkpoint = snapshot(stage, ds, 1, TemporalUNet(13, 8))
    receipt = checkpoint.with_name("manifest.json")
    write_json(receipt, {**read(receipt), "split_hash": "unrelated"})
    with pytest.raises(ValueError, match="invalid immutable snapshot"):
        evaluation.enqueue_snapshot(stage, 1)
    with pytest.raises(ValueError, match="outside"):
        evaluation.enqueue_snapshot(stage, 2)


def test_worker_lock_leaves_publication_available_and_orphan_drains(tmp_path):
    import fcntl

    ds = fixture_dataset(tmp_path / "data", "single_route")
    stage = tmp_path / "stage"
    evaluation.initialize_queue(
        stage, ds, total_steps=4, eval_every=2, episodes=1, episode_steps=4, cpu_threads=1
    )
    snapshot(stage, ds, 2, TemporalUNet(13, 8))
    queue = stage / "closed_loop"
    # Hold exactly the exclusive lock taken during long-running simulation.
    with (queue / "worker.lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        evaluation.enqueue_snapshot(stage, 2)
    assert evaluation.run_worker(stage, parent_pid=-1) == "waiting_for_training"
    assert read(queue / "worker.json")["evaluated_steps"] == [2]
    assert not (queue / "finished.json").exists()
