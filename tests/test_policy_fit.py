"""Standalone fit publication and parent selection at real optimizer boundaries."""

from types import SimpleNamespace

import pytest
import torch

from rechunk.artifacts import file_hash, read
from rechunk.policies import closed_loop_eval
from rechunk.policies.fit import StageObserver, archive_snapshot
from rechunk.policies.training import read_warm_start, resolved, train_policy
from test_policy import TinyData


class TrainingLog:
    def __init__(self):
        self.steps = []

    def log_training(self, step, loss, *, targets):
        assert loss >= 0 and targets == 4 * step
        self.steps.append(step)


def test_fit_recovers_snapshot_publication_and_warm_starts_reviser(tmp_path, monkeypatch):
    ds = TinyData()
    ds.root = tmp_path
    warm = tmp_path / "W0"
    cfg = resolved(dict(method="W0", steps=5, batch_size=4, H=6, K=2, M=2, width=8, seed=3))
    args = SimpleNamespace(steps=5, batch_size=4, log_every=4, eval_every=2, checkpoint_every=3)
    closed_loop_eval.initialize_queue(warm, ds, total_steps=5, eval_every=2, episodes=1)
    first_log = TrainingLog()

    def interrupt_after_archiving(stage, step):
        assert step == 2
        assert (stage / "snapshots" / "step-000002" / "checkpoint.pt").is_file()
        raise RuntimeError("evaluation publication interrupted")

    torch.set_num_threads(1)
    with monkeypatch.context() as patch:
        patch.setattr(closed_loop_eval, "enqueue_snapshot", interrupt_after_archiving)
        with pytest.raises(RuntimeError, match="publication interrupted"):
            train_policy(ds, cfg, warm, observer=StageObserver(warm, first_log, args))
    assert first_log.steps == [1]
    assert read(warm / "manifest.json")["status"] == "running"
    last = warm / "last.pt"
    assert last.resolve() == warm / "checkpoint.pt"
    pinned = warm / "snapshots" / "step-000002" / "checkpoint.pt"
    checksum = file_hash(pinned)
    assert file_hash(last) == checksum
    revise_cfg = {**cfg, "method": "R"}
    with pytest.raises(ValueError, match="incomplete"):
        read_warm_start(last, ds, revise_cfg)

    # Reopening the saved boundary must repair a missed queue request and preserve
    # the exact pinned bytes, even if the adjacent recovery manifest was lost.
    (warm / "manifest.json").unlink()
    resumed_log = TrainingLog()
    train_policy(ds, cfg, warm, resume=True, observer=StageObserver(warm, resumed_log, args))
    closed_loop_eval.finish_queue(warm)
    assert resumed_log.steps == [1, 4, 5]
    assert read(warm / "manifest.json")["status"] == "completed"
    requests = sorted((warm / "closed_loop" / "requests").glob("*.json"))
    assert [read(path)["step"] for path in requests] == [2, 4, 5]
    for path in requests:
        req = read(path)
        assert file_hash(warm / req["checkpoint"]) == req["checkpoint_hash"]
    assert file_hash(pinned) == checksum != file_hash(last)
    assert sorted(p.name for p in (warm / "periodic").iterdir()) == ["step-000003.pt"]
    assert (warm / "periodic" / "step-000003.pt").resolve().parent.name == "step-000003"
    assert archive_snapshot(warm, 5).samefile(last)

    with pytest.raises(ValueError, match="incompatible shared W0"):
        read_warm_start(last, ds, {**revise_cfg, "width": 16})
    for name, parent, warm_updates in (("R-from-last", last, 5), ("R-from-snapshot", pinned, 2)):
        state, manifest = read_warm_start(parent, ds, revise_cfg)
        assert state["step"] == warm_updates
        train_policy(ds, {**revise_cfg, "steps": 1}, tmp_path / name, warm_start=parent)
        child = read(tmp_path / name / "manifest.json")
        assert child["warm_start_hash"] == manifest["checkpoint_hash"]
        assert child["inherited_targets"] == warm_updates * 4
        assert child["completed_updates"] == 1 and len(child["bank_history"]) == 1
