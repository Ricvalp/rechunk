"""The validation media path must remain causal, deterministic and transparent to live training."""

import numpy as np
from PIL import Image
import pytest
import torch

from rechunk.artifacts import file_hash, read
from rechunk.data import Episode, Normalizer
from rechunk.models.dynamics import Predictor
from rechunk.models.forecast_gif import render_forecast_gif, validation_forecast_cases
from rechunk.models.visual import VisualPredictor


class MediaDataset:
    split = {"train": [2], "validation": [7, 5], "test": [9]}
    dataset_hash, split_hash, norm_hash = "fixture", "split", "norm"
    meta = {"command_dt": 0.1}

    def __init__(self, task):
        self.task = task
        self.norm = Normalizer(
            dict(
                task=task,
                obs_mean=[0] * 4,
                obs_std=[1] * 4,
                action_mean=[0] * 2,
                action_std=[1] * 2,
            )
        )
        self.episodes = {}
        for eid, n in [(7, 8), (5, 6)]:
            t = np.arange(n, dtype=np.float32)
            obs = np.stack((t / 10, -t / 20, t / 8, t / 15), axis=1)
            if task == "pusht":
                obs = np.column_stack((obs * 70 + 200, t / 10))
            images = (
                np.broadcast_to(
                    np.arange(n, dtype=np.uint8)[:, None, None, None], (n, 24, 24, 3)
                ).copy()
                if task == "pusht"
                else None
            )
            self.episodes[eid] = Episode(
                obs, np.stack((t + 0.1, -t + 0.2), axis=1) * 0.01, images=images
            )

    def episode(self, eid):
        assert eid in self.split["validation"], "training or test episode touched by media"
        return self.episodes[eid]


class Echo(Predictor):
    def __init__(self):
        super().__init__("single_route", 2)
        self.calls = []

    def next_obs(self, ctx, a):
        self.calls.append(a.detach().cpu().numpy().copy())
        old = self.current(ctx.h)
        return torch.cat((old[:, :2] + a, old[:, 2:]), axis=-1), None


def test_fixed_cases_and_native_time(tmp_path):
    ds = MediaDataset("single_route")
    cases = validation_forecast_cases(ds, horizon=3, count=6)
    assert len(set(cases)) == 6 and len({e for e, _ in cases[:2]}) == 2
    assert validation_forecast_cases(ds, horizon=3, count=6) == cases
    np.random.seed(500)
    assert validation_forecast_cases(ds, horizon=3, count=1) == cases[:1]
    with pytest.raises(ValueError, match="fewer"):
        validation_forecast_cases(ds, horizon=9)
    for bad in [(2, 0), (9, 0), (5, 3)]:
        with pytest.raises(ValueError):
            render_forecast_gif(ds, {"model": Echo()}, bad, tmp_path / "invalid.gif", horizon=3)
    first, second = Echo(), Echo()
    path = render_forecast_gif(
        ds, {"first": first, "second": second}, (7, 2), tmp_path / "trace.gif", horizon=3, step=5
    )
    saved = read(path.with_suffix(".json"))
    ep = ds.episode(7)
    issued = ep.actions[2:5]
    np.testing.assert_array_equal(saved["truth"], ep.obs[2:6])
    np.testing.assert_array_equal(saved["native_commands"], issued)
    for label, model in (("first", first), ("second", second)):
        np.testing.assert_array_equal(np.concatenate(model.calls), issued)
        expected = ep.obs[2, :2] + np.cumsum(issued, axis=0)
        np.testing.assert_allclose(
            np.array(saved["predictions"][label]["native"])[:, :2], expected, atol=1e-6
        )
    assert saved["gif_sha256"] == file_hash(path) and saved["native_times"] == [2, 3, 4, 5]
    with Image.open(path) as im:
        assert im.format == "GIF" and im.n_frames == 4
        for i in range(im.n_frames):
            im.seek(i)
            assert im.info["duration"] == 100
            im.load()


def test_visual_history_causality_and_live_training_state(tmp_path):
    ds = MediaDataset("pusht")
    torch.manual_seed(45)
    model = VisualPredictor(ds.task, 2, width=8, dim=8, family="lewm").train()
    model.encoder.eval()
    modes = [m.training for m in model.modules()]
    captures = []

    def observe(module, args):
        assert not model.training and not torch.is_grad_enabled()
        captures.append(args[0][:, 0, 0, 0].cpu().tolist())

    handle = model.encoder.register_forward_pre_hook(observe)
    rng = torch.get_rng_state().clone()
    try:
        a = render_forecast_gif(ds, {"wm": model}, (7, 1), tmp_path / "a.gif", horizon=2)
        # Keep initializing context fixed while replacing all future recorded images and poses.
        ds.episode(7).images[2:] = 255
        ds.episode(7).obs[2:, :2] += 150
        b = render_forecast_gif(ds, {"wm": model}, (7, 1), tmp_path / "b.gif", horizon=2)
    finally:
        handle.remove()
    aa, bb = [read(p.with_suffix(".json")) for p in (a, b)]
    np.testing.assert_array_equal(
        aa["predictions"]["wm"]["native"], bb["predictions"]["wm"]["native"]
    )
    assert aa["truth"] != bb["truth"]
    assert aa["predictions"]["wm"]["representation"] == "visual decoded pose"
    np.testing.assert_allclose(captures, [[0, 1 / 255], [0, 1 / 255]])
    assert [m.training for m in model.modules()] == modes
    assert torch.equal(torch.get_rng_state(), rng)
