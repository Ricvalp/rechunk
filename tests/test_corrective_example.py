"""Diagnostic horizons can exceed K while retaining the production target indexing."""

import numpy as np
import pytest
import torch

from rechunk.data import Dataset, Episode, Normalizer
from rechunk.models.dynamics import Predictor
from rechunk.models.training import lineage
from rechunk.teachers.visual_example import build_visual_example


class Recording(Dataset):
    task = "pusht"
    meta = {"source_kind": "original_demonstrations", "command_dt": 0.1}
    split = {"validation": [0], "train": [1], "test": [2]}
    dataset_hash, split_hash, norm_hash = "poses", "split", "norm"

    def __init__(self):
        self.norm = Normalizer(
            dict(
                task=self.task,
                obs_mean=[0] * 4,
                obs_std=[100] * 4,
                action_mean=[0] * 2,
                action_std=[100] * 2,
            )
        )
        t = np.arange(80, dtype=np.float32)
        xy = np.stack((200 + t, 210 - t), axis=1)
        self.recording = Episode(np.column_stack((xy, xy + 20, t * 0.01)), xy + [1.0, -1.0])

    def episode(self, episode_id):
        assert episode_id == 0
        return self.recording


class ActionFollower(Predictor):
    def next_obs(self, ctx, action):
        obs = self.current(ctx.h)
        delta = action - obs[:, :2]
        return torch.cat((action, obs[:, 2:4] + 0.2 * delta, obs[:, 4:]), dim=-1), None


def test_artificial_chunk_target_alignment_and_shared_prefix():
    ds = Recording()
    predictor = ActionFollower("pusht", 2).eval().requires_grad_(False)
    predictor.lineage = lineage(ds)
    predictor.checkpoint_hash = "test-weights"
    t, k = 4, 8
    q = t + k
    chunks = []
    for b, h in ((8, 32), (16, 32), (32, 64)):
        record = build_visual_example(
            ds, predictor, 0, t, H=h, B=b, K=k, optimizer_config={"iterations": 2, "restarts": 1}
        )
        cmd, poses = record["commands"], record["poses"]
        chunk = np.asarray(cmd["artificial_chunk"])
        target = np.asarray(cmd["target"])
        assert chunk.shape == target.shape == (h, 2)
        assert record["rejoin_step"] == q + b
        assert np.linalg.norm(chunk[:k] - ds.recording.actions[t:q]) > 0
        np.testing.assert_array_equal(target[b:], ds.recording.actions[q + b : q + h])
        np.testing.assert_array_equal(cmd["optimized"], np.concatenate((chunk[:k], target)))
        np.testing.assert_array_equal(
            np.asarray(cmd["uncorrected"])[k:], ds.recording.actions[q : q + h]
        )
        np.testing.assert_array_equal(
            np.asarray(poses["optimized"])[: k + 1], np.asarray(poses["uncorrected"])[: k + 1]
        )
        assert np.asarray(poses["optimized"]).shape == (k + h + 1, 5)
        assert len(poses["artificial_chunk"]) == h + 1
        assert record["objectives"]["final"]["J"] <= record["objectives"]["initial"]["J"] + 1e-7
        chunks.append(chunk)
    np.testing.assert_array_equal(chunks[0], chunks[1])
    np.testing.assert_array_equal(chunks[0], chunks[2][:32])
    with pytest.raises(ValueError):
        build_visual_example(ds, predictor, 0, 20, H=64, B=32, K=8)
