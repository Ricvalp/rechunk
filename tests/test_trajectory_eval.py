"""Full-episode collector tests with two original-data-shaped validation episodes."""

import numpy as np
import pytest
import torch

from rechunk.artifacts import file_hash, read, write_json
from rechunk.data import Dataset, Episode, Normalizer
from rechunk.models import trajectory_eval as evaluation
from rechunk.models.dynamics import StateMLP
from rechunk.models.training import lineage


class TinyDataset(Dataset):
    task = "single_route"
    split = {"validation": [12, 7], "train": [3], "test": [4]}
    meta = {"command_dt": 0.1, "source_kind": "original_demonstrations"}
    dataset_hash, split_hash, norm_hash = "fixture", "split", "normalizer"

    def __init__(self):
        self.norm = Normalizer(
            dict(
                task=self.task,
                obs_mean=[0] * 4,
                obs_std=[1] * 4,
                action_mean=[0] * 2,
                action_std=[1] * 2,
            )
        )
        self.recordings = {}
        for eid, length in ((12, 4), (7, 6)):
            times = np.arange(length, dtype=np.float32)
            obs = np.column_stack((eid + times, -times, times**2, times + 3))
            actions = np.column_stack((times + 1, -times))
            actions[-1] = np.nan
            self.recordings[eid] = Episode(obs, actions)

    def episode(self, eid):
        assert eid in self.split["validation"], "nonvalidation episode accessed"
        return self.recordings[eid]


def checkpoint_fixture(ds, root):
    """Two frozen additive state predictors; member 1 was selected on validation."""
    directory = root / "frozen"
    cfg = dict(family="state", seed=17, L=2, width=4, probabilistic=False)
    parents = dict(task=ds.task, **lineage(ds))
    members = []
    for i in range(2):
        path = directory / f"member_{i}" / "selected.pt"
        path.parent.mkdir(parents=True)
        with torch.random.fork_rng(), torch.no_grad():
            model = StateMLP(ds.task, L=2, width=4)
            for p in model.parameters():
                p.zero_()
            model.net[-1].bias[0] = 1 + i
        base = {**parents, "config": {**cfg, "seed": cfg["seed"] + i}}
        torch.save({**base, "model": model.state_dict()}, path)
        saved_hash = file_hash(path)
        write_json(
            path.parent / "training.json",
            dict(
                **base,
                status="completed",
                checkpoint_hash=saved_hash,
                selected_step=10 + i,
                final_step=20 + i,
            ),
        )
        members.append(dict(path=str(path.relative_to(directory)), hash=saved_hash))
    path = directory / "selected.pt"
    base = {**parents, "config": {**cfg, "family": "state_ensemble"}, "members": members}
    torch.save({**base, "selected": 1}, path)
    write_json(
        directory / "training.json",
        dict(**base, status="completed", selected_member=1, checkpoint_hash=file_hash(path)),
    )
    return path


def test_collect_indexing_selected_member_and_cache_reuse(tmp_path, monkeypatch):
    ds = TinyDataset()
    checkpoints = {"frozen": checkpoint_fixture(ds, tmp_path)}
    plan = evaluation.evaluation_plan(ds, tmp_path, checkpoints, ["persistence"], "cpu")
    assert plan["episodes"] == [{"episode_id": 12, "steps": 3}, {"episode_id": 7, "steps": 5}]
    assert (
        plan["split"] == "validation"
        and plan["simulation_steps"] == plan["new_training_updates"] == 0
    )
    assert plan["models"]["frozen"]["selected_member"] == 1
    assert plan["models"]["frozen"]["selected_update"] == 11
    assert plan["models"]["frozen"]["training_updates"] == 21
    assert plan["models"]["frozen"]["checkpoint_hash"] == file_hash(checkpoints["frozen"])
    assert plan == evaluation.evaluation_plan(ds, tmp_path, checkpoints, ["persistence"], "cpu")
    assert (
        plan["evaluation_id"]
        != evaluation.evaluation_plan(ds, tmp_path, {}, ["persistence"], "cpu")["evaluation_id"]
    )
    directory = tmp_path / "predictions"
    directory.mkdir()
    expected_records = evaluation.collect(ds, checkpoints, plan, directory)
    for record in expected_records:
        ep = ds.episode(record["episode_id"])
        assert record["t"] == 0
        np.testing.assert_array_equal(record["truth"], ep.obs)
        np.testing.assert_array_equal(record["commands"], ep.actions[:-1])
        steps = len(ep.obs) - 1
        for name, delta in (("persistence", 0), ("frozen", 2)):
            expected_open = np.repeat(ep.obs[:1], steps, axis=0)
            expected_open[:, 0] += delta * np.arange(1, steps + 1)
            expected_one = ep.obs[:-1].copy()
            expected_one[:, 0] += delta
            np.testing.assert_array_equal(record["models"][name]["open_loop"], expected_open)
            np.testing.assert_array_equal(record["models"][name]["teacher_forced"], expected_one)

    timestamps = {p: p.stat().st_mtime_ns for p in directory.iterdir()}
    for name in plan["models"]:
        assert read(directory / f"{name}.json") == dict(
            model=name,
            sha256=file_hash(directory / f"{name}.npz"),
            evaluation_id=plan["evaluation_id"],
        )

    def unexpected(*args, **kwargs):
        pytest.fail("cache hit attempted model construction or inference")

    for name in ("load_predictor", "diagnostic_model", "predict_episode"):
        monkeypatch.setattr(evaluation, name, unexpected)
    cached = evaluation.collect(ds, checkpoints, plan, directory)
    assert timestamps == {p: p.stat().st_mtime_ns for p in directory.iterdir()}
    for record, saved in zip(cached, expected_records, strict=True):
        assert record["episode_id"] == saved["episode_id"]
        for name in plan["models"]:
            for mode in ("open_loop", "teacher_forced"):
                np.testing.assert_array_equal(
                    record["models"][name][mode], saved["models"][name][mode]
                )


@pytest.mark.parametrize("damage", ["prediction_bytes", "receipt_model", "receipt_evaluation_id"])
def test_stale_cache_rejected_before_inference(tmp_path, monkeypatch, damage):
    ds = TinyDataset()
    plan = evaluation.evaluation_plan(ds, tmp_path, {}, ["persistence"], "cpu")
    evaluation.collect(ds, {}, plan, tmp_path)
    path = tmp_path / "persistence.npz"
    receipt_file = path.with_suffix(".json")
    if damage == "prediction_bytes":
        # A valid archive from a different writer is still a checksum mismatch.
        np.savez_compressed(path, open_loop_12=np.zeros((3, 4)))
    else:
        receipt = read(receipt_file)
        receipt[damage.removeprefix("receipt_")] = "stale"
        write_json(receipt_file, receipt)
    monkeypatch.setattr(evaluation, "predict_episode", lambda *a: pytest.fail("stale cache reused"))
    with pytest.raises(ValueError, match="checksum"):
        evaluation.collect(ds, {}, plan, tmp_path)


def test_manifest_rejects_stale_learned_parent(tmp_path):
    ds = TinyDataset()
    path = checkpoint_fixture(ds, tmp_path)
    with pytest.raises(ValueError, match="share a label"):
        evaluation.evaluation_plan(ds, tmp_path, {"persistence": path}, ["persistence"], "cpu")
    ds.norm_hash = "other-normalizer"
    with pytest.raises(ValueError, match="lineage"):
        evaluation.evaluation_plan(ds, tmp_path, {"frozen": path}, [], "cpu")
