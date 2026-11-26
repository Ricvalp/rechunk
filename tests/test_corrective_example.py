"""Diagnostic horizons can exceed K while retaining the production target indexing."""

import re

import numpy as np
import pytest
import torch
from PIL import Image, ImageDraw

from rechunk.artifacts import read, write_json
from rechunk.data import Dataset, Episode, Normalizer
from rechunk.models.dynamics import Predictor
from rechunk.models.training import lineage
from rechunk.reporting.corrective_example import write_corrective_examples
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


def test_renderer_uses_prefix_relative_steps_and_preserves_demonstration_clocks(
    tmp_path, monkeypatch
):
    ds = Recording()
    model = ActionFollower("pusht", 2).eval().requires_grad_(False)
    model.lineage, model.checkpoint_hash = lineage(ds), "test-weights"
    t, k, b, h = 16, 3, 2, 6
    q = t + k
    record = build_visual_example(
        ds,
        model,
        0,
        t,
        K=k,
        B=b,
        H=h,
        optimizer_config={"iterations": 1, "restarts": 1},
    )
    source = write_json(tmp_path / "archived.json", record)
    original = source.read_bytes()

    # Inspect the actual text drawn into the GIF, independently of font or rasterizer.
    labels = []
    draw_text = ImageDraw.ImageDraw.text

    def capture(draw, position, text, *args, **kwargs):
        labels.append(text)
        return draw_text(draw, position, text, *args, **kwargs)

    monkeypatch.setattr(ImageDraw.ImageDraw, "text", capture)
    report = write_corrective_examples([source], tmp_path / "gallery")
    (case,) = report["cases"]
    assert {"prefix start 0", f"anchor {k}", f"target {k + b}", f"end {k + h}"} <= set(
        labels
    )
    frame_steps = [
        int(match[1])
        for label in labels
        if (match := re.match(r"Relative step (\d+)\b", label))
    ]
    assert frame_steps == list(range(k + h + 1))
    with Image.open(case["gif"]) as image:
        assert image.n_frames == len(frame_steps)

    target = read(case["target"])
    assert (
        target["relative_anchor_step"],
        target["relative_rejoin_target_step"],
        target["relative_end_observation_step"],
    ) == (k, k + b, k + h)
    assert (
        target["episode_prefix_start"],
        target["start"],
        target["rejoin_target_step"],
    ) == (t, q, q + b)
    rows = target["rows"]
    assert [r["relative_command_step"] for r in rows] == list(range(k, k + h))
    assert [r["demonstration_command_step"] for r in rows] == list(range(q, q + h))
    assert [r["command_step"] for r in rows] == list(range(q, q + h))
    assert [r["segment"] for r in rows] == ["optimized"] * b + ["expert_suffix"] * (
        h - b
    )
    np.testing.assert_array_equal(
        [r["command"] for r in rows], record["commands"]["target"]
    )
    np.testing.assert_array_equal(
        [r["expert"] for r in rows], ds.recording.actions[q : q + h]
    )

    # The replacement-command table displays the relative clock, including its copied suffix.
    html = case["html"].read_text()
    assert re.search(r"<th\b[^>]*>Relative step</th>", html)
    assert re.findall(
        r"<tr><td>(\d+)</td><td>(?:Optimized|Expert suffix)</td>", html
    ) == [str(i) for i in range(k, k + h)]
    assert source.read_bytes() == original
    assert read(case["record"]) == record
    assert record["observation_steps"] == list(range(t, q + h + 1))
    assert record["command_steps"] == list(range(t, q + h))
