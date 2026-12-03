"""Observability must describe real forecasts and retain training-time lineage."""

from contextlib import contextmanager
from pathlib import Path

import numpy as np
from PIL import Image
import pytest
import torch

from rechunk.artifacts import file_hash, read, write_json
from rechunk.geometric import models
from rechunk.geometric.data import prepare
from rechunk.geometric.forecast_media import render_validation_forecast


class RecordingTracker:
    wandb_enabled = True

    def __init__(self, path):
        self.directory = path
        self.rows = []
        self.final = {}

    def due(self, step):
        return True

    def log(self, step, metrics, *, media=None):
        self.rows.append((step, metrics, media or {}))

    def summary(self, metrics, *, media=None):
        self.final.update(metrics)
        self.media = media or {}


def test_world_metrics_live_and_original_fit_history_backfill(tmp_path, monkeypatch):
    data = prepare("pendulum_recovery", tmp_path / "original")
    cfg = dict(wm_steps=4, wm_width=8, wm_batch=5, wm_val_every=2, wm_jacobian_cases=1)
    trackers = []

    @contextmanager
    def tracked(out, **kw):
        t = RecordingTracker(tmp_path / "logging" / str(len(trackers)))
        trackers.append((kw, t))
        yield t

    monkeypatch.setattr(models, "track_fit", tracked)
    path = models.fit_model(data, "neural", cfg, 17, tmp_path / "fit")
    saved_sha = file_hash(path)
    config, live = trackers[-1]
    assert [s for s, *_ in live.rows] == [1, 2, 3, 4]
    for step, metrics, media in live.rows:
        assert metrics["train/loss"] == pytest.approx(
            0.5 * (metrics["train/one_step_mse"] + metrics["train/four_step_mse"])
        )
        if step in (2, 4):
            assert metrics["validation/loss"] == pytest.approx(
                0.5 * (metrics["validation/one_step_mse"] + metrics["validation/four_step_mse"])
            )
            assert list(media) == ["forecast/validation"]
        else:
            assert "validation/loss" not in metrics and not media
    assert live.final["selection/update"] in (2, 4)
    assert (
        live.final["forecast/mean/h16/angle_rad"]
        == read(path.parent / "diagnostics.json")["forecasts"][-1]["mean"]["angle_rad"]
    )
    assert live.final["jacobian/h1/mean_frobenius_error"] >= 0

    # Legacy checkpoints stored the combined losses only on validation updates.
    manifest = read(path.parent / "manifest.json")
    for row in manifest["validation_curve"]:
        for key in list(row):
            if key not in ("step", "loss", "validation"):
                del row[key]
    write_json(path.parent / "manifest.json", manifest)
    models.log_saved_model(data, path)
    replay_cfg, replay = trackers[-1]
    assert replay_cfg == config
    assert [s for s, *_ in replay.rows] == [2, 4]
    assert all("train/one_step_mse" not in m for _, m, _ in replay.rows)
    assert replay.rows[-1][1]["train/loss"] == live.rows[-1][1]["train/loss"]
    assert replay.final == live.final and file_hash(path) == saved_sha
    first = read(live.media["forecast/selected_validation"].with_suffix(".json"))
    again = read(replay.media["forecast/selected_validation"].with_suffix(".json"))
    assert first == again and first["checkpoint_hash"] == saved_sha


@pytest.mark.parametrize("task", ["pendulum_recovery", "pusht"])
def test_forecast_clip_is_causal_and_uses_recorded_native_actions(tmp_path, task):
    if task == "pusht" and not Path("artifacts/original_data/pusht/dataset.json").exists():
        pytest.skip("requires the prepared original Push-T corpus")
    data = prepare(task, tmp_path / "original")
    model = (
        models.HistoryMap(data, "oracle" if task == "pendulum_recovery" else "neural", 8)
        .double()
        .eval()
    )
    before = torch.random.get_rng_state().clone()
    dest = render_validation_forecast(data, model, tmp_path / "x.gif", horizon=4, step=5)
    assert torch.equal(before, torch.random.get_rng_state()) and not model.training
    row = read(dest.with_suffix(".json"))
    assert row["episode_id"] in data.split["validation"] and row["t"] > 0
    ep = data.episode(row["episode_id"])
    t = row["t"]
    np.testing.assert_equal(row["native_commands"], ep.actions[t : t + 4])
    np.testing.assert_equal(row["measured"], ep.obs[t : t + 5])
    np.testing.assert_allclose(row["predicted"][0], ep.obs[t], atol=1e-6)
    if task == "pendulum_recovery":
        np.testing.assert_allclose(row["predicted"], row["measured"], atol=1e-12)
        np.testing.assert_allclose(row["predicted_omega"], row["measured_omega"], atol=1e-12)
    with Image.open(dest) as clip:
        assert clip.n_frames == 5 and clip.info["duration"] == 100
        clip.seek(4)
        assert np.array(clip.convert("RGB")).std() > 15
