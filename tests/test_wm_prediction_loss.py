"""Training/held-out prediction units and durable tracking across a failed upload."""

from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from rechunk.artifacts import read
from rechunk.data import Episode, Normalizer, prepare_toy
from rechunk.models import training
from rechunk.models.dynamics import StateMLP
from rechunk.models.visual import VisualPredictor


@pytest.fixture(scope="module")
def toy(tmp_path_factory):
    return prepare_toy(tmp_path_factory.mktemp("tracking-toy"))


@pytest.mark.parametrize("probabilistic", [False, True])
def test_validation_uses_same_predictive_objective_and_reports_selection_rms(toy, probabilistic):
    model = StateMLP(toy.task, 2, width=8, probabilistic=probabilistic)
    with torch.no_grad():
        for p in model.parameters():
            p.zero_()
    # Zero increments give persistence. With zero log-variance the toy NLL
    # (constant omitted) is 1/2 the matching squared position/velocity residual.
    val = training.Windows(toy, toy.split["validation"], 2, 3, fitting=False)
    ids = np.array([1, 5, 7, 13, 24])
    cfg = {"batch_size": 2}
    result = training.validate(model, val, ids, cfg, prediction_horizon=2)
    h, _, target, _ = val.batch(ids, 3, model, False)
    squared = (model.current(h)[:, None] - target).square().mean(-1)
    expected = float(squared[:, :2].mean()) * (0.5 if probabilistic else 1.0)
    assert result["validation_prediction_loss"] == pytest.approx(expected)
    assert result["validation_prediction_windows"] == 5
    assert result["validation_prediction_transitions"] == 10
    assert result["validation_pose_mse"] == pytest.approx(float(squared.mean()))
    assert result["score"] == pytest.approx(float(squared.sqrt().mean()))

    # No matching long-horizon label at the last anchor of this episode.
    last = np.flatnonzero(val.table[:, 0] == 0)[-1]
    missing = training.validate(model, val, [last], cfg, prediction_horizon=5)
    assert (
        missing["validation_prediction_windows"]
        == missing["validation_prediction_transitions"]
        == 0
    )
    assert missing["validation_prediction_loss"] is None
    assert missing["validation_pose_windows"] == 1


def test_visual_validation_matches_latent_prediction_without_auxiliary_losses():
    rng = np.random.default_rng(71)
    rgb = rng.integers(0, 256, (15, 48, 48, 3), dtype=np.uint8)
    ep = Episode(rng.normal(size=(15, 5)), rng.normal(size=(15, 2)), images=rgb)
    norm = Normalizer(
        dict(
            task="pusht", obs_std=[1] * 4, obs_mean=[0] * 4, action_std=[1] * 2, action_mean=[0] * 2
        )
    )
    val = training.Windows(
        SimpleNamespace(episode=lambda _: ep, norm=norm), [0], 2, 3, fitting=False
    )
    model = VisualPredictor("pusht", 2, width=8, dim=8, family="lewm")
    ids = np.array([0, 2, 9])
    cfg = {"batch_size": 2, "sigreg_projections": 4, "sigreg_weight": 0.09}
    inputs = val.batch(ids, 2, model, True)
    total, supervised = training._train_step(model, *inputs, cfg)
    r = training.validate(model, val, ids, cfg, prediction_horizon=2)
    assert r["validation_prediction_loss"] == pytest.approx(supervised["latent_mse"], rel=2e-5)
    assert float(total.detach()) == pytest.approx(
        supervised["latent_mse"]
        + cfg["sigreg_weight"] * supervised["sigreg"]
        + supervised["real_frame_readout_loss"]
    )
    assert r["validation_prediction_transitions"] == len(ids) * 2
    assert r["validation_pose_horizon"] == 3


@pytest.mark.parametrize("early_stop", [False, True])
def test_tracker_is_optional_durable_and_resumes_same_model(toy, tmp_path, monkeypatch, early_stop):
    from rechunk.models import wandb_tracking

    base = dict(
        family="state",
        width=8,
        seed=11,
        rollout=2,
        warmup_steps=1,
        val_horizon=3,
        val_cases=5,
        batch_size=4,
        steps=4,
        val_every=1,
        patience=1 if early_stop else 0,
    )
    if early_stop:
        real_validate = training.validate

        def same_score(*args, **kw):
            row = real_validate(*args, **kw)
            row["score"] = 1.0
            return row

        monkeypatch.setattr(training, "validate", same_score)
    direct = tmp_path / "direct"
    watched = tmp_path / "watched"
    seen = []
    completed = []

    class Tracker:
        def log_validation(self, step, row, model):
            assert not model.training
            assert read(watched / "curve.json")[-1] == row
            saved = torch.load(watched / "resume.pt", map_location="cpu", weights_only=False)
            assert saved["step"] == row["step"] == step and saved["curve"][-1] == row
            seen.append(step)
            torch.rand(11)  # A monitor must not consume the training RNG stream.
            if seen == [1, 2]:
                raise RuntimeError("upload interrupted")

        def finish_metrics(self, result):
            completed.append(result)

    @contextmanager
    def track(ds, cfg, out, signature, options):
        assert "wandb" not in cfg
        if options is not None:
            assert out == watched and options == {"mode": "offline"}
        yield Tracker() if options is not None else None

    monkeypatch.setattr(wandb_tracking, "track_world_model", track)
    training.train(toy, base, direct)
    conf = {**base, "wandb": {"mode": "offline"}}
    with pytest.raises(RuntimeError, match="upload interrupted"):
        training.train(toy, conf, watched)
    training.train(toy, conf, watched)
    first = read(direct / "training.json")
    second = read(watched / "training.json")
    assert (
        first["signature"] == second["signature"] and first["config_hash"] == second["config_hash"]
    )
    assert first["selected_step"] == second["selected_step"]
    assert first["final_step"] == second["final_step"] == (2 if early_stop else 4)
    assert seen == ([1, 2, 2] if early_stop else [1, 2, 2, 3, 4])
    assert len(completed) == 1 and completed[0]["final_step"] == second["final_step"]
    for x, y in zip(read(direct / "curve.json"), read(watched / "curve.json")):
        assert all(y[k] == v for k, v in x.items())
        assert "train_prediction_loss" not in x and y["train_prediction_loss"] == y["loss"]
        horizon = 1 if y["step"] == 1 else 2
        assert (
            y["prediction_loss_kind"] == "normalized_pose_mse"
            and y["prediction_horizon"] == horizon
        )
        assert (
            y["train_prediction_windows"] == 4 and y["train_prediction_transitions"] == 4 * horizon
        )
        assert (
            y["validation_prediction_windows"] == 5
            and y["validation_prediction_transitions"] == 5 * horizon
        )
    for key in ("model", "torch_rng"):
        state1 = torch.load(direct / "resume.pt", map_location="cpu", weights_only=False)[key]
        state2 = torch.load(watched / "resume.pt", map_location="cpu", weights_only=False)[key]
        if key == "model":
            assert all(torch.equal(state1[k], state2[k]) for k in state1)
        else:
            assert torch.equal(state1, state2)


def test_offline_wandb_writes_losses_and_decodable_fixed_case_gifs(toy, tmp_path, monkeypatch):
    from PIL import Image
    import wandb

    logged = []
    original_log = wandb.Run.log

    def log(self, data, *args, **kwargs):
        logged.append((kwargs["step"], data.copy()))
        return original_log(self, data, *args, **kwargs)

    monkeypatch.setattr(wandb.Run, "log", log)
    cfg = dict(
        family="state",
        width=8,
        batch_size=4,
        steps=2,
        val_every=1,
        val_cases=5,
        val_horizon=3,
        wandb={"mode": "offline", "gif_horizon": 3},
    )
    training.train(toy, cfg, tmp_path)
    receipt = read(tmp_path / "wandb-run.json")
    assert receipt["mode"] == "offline"
    assert receipt["url"] is None
    curve = read(tmp_path / "curve.json")
    eid, t = receipt["validation_cases"][0]
    key = f"forecasts/ep{eid:03d}-t{t:04d}"
    for (step, scalars), row in zip(logged, curve, strict=True):
        assert step == scalars["optimizer_step"] == row["step"]
        assert scalars["train/prediction_loss"] == row["train_prediction_loss"]
        assert scalars["validation/prediction_loss"] == row["validation_prediction_loss"]
        assert isinstance(scalars[key], wandb.Video)
    gifs = list((Path(receipt["files_dir"]) / "media").rglob("*.gif"))
    assert len(gifs) == len(curve) == 2
    for gif in gifs:
        with Image.open(gif) as image:
            assert image.n_frames == 4 and image.info["duration"] == 100
