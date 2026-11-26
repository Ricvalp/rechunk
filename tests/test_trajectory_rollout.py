import numpy as np
import pytest
import torch

from rechunk.data import Episode, Normalizer, history
from rechunk.models.dynamics import Predictor, Reference, forecast
from rechunk.models.trajectory_rollout import predict_episode
from rechunk.models.visual import VisualPredictor


class Recorded:
    split = {"train": [1], "validation": [2], "test": [3]}
    meta = {"command_dt": 0.1}
    dataset_hash, split_hash, norm_hash = "dataset", "split", "norm"

    def __init__(self, task, episode):
        self.task, self.recording = task, episode
        self.norm = Normalizer(
            dict(
                task=task,
                obs_mean=[0.2, -0.5, 0.3, 0.9],
                obs_std=[1.5, 1.8, 0.7, 1.6],
                action_mean=[0.4, -0.2],
                action_std=[1.6, 0.8],
            )
        )

    def episode(self, eid):
        assert eid == 2, "nonvalidation episode accessed"
        return self.recording


def exact_recording(n=11):
    rng = np.random.default_rng(58)
    commands = rng.normal(size=(n, 2))
    commands[-1] = np.nan  # This final command lacks a measured successor.
    truth = [np.array([0.7, -0.6, 0.2, 0.1])]
    for action in commands[:-1]:
        state = truth[-1]
        velocity = 0.94 * state[2:] + 0.1 * action
        truth.append(np.concatenate((state[:2] + 0.1 * velocity, velocity)))
    return Recorded("single_route", Episode(np.array(truth), commands))


def test_perfect_toy_actions_and_native_timestamps():
    ds = exact_recording()
    result = predict_episode(ds, Reference(ds, "exact", L=4), 2, batch_size=3)
    truth, commands = ds.recording.obs, ds.recording.actions[:-1]
    assert result["source_split"] == "validation" and result["episode_id"] == 2
    assert result["dt_seconds"] == ds.meta["command_dt"]
    np.testing.assert_array_equal(result["truth"], truth)
    np.testing.assert_array_equal(result["commands"], commands)
    np.testing.assert_array_equal(result["observation_steps"], np.arange(len(truth)))
    np.testing.assert_array_equal(result["command_steps"], np.arange(len(commands)))
    np.testing.assert_allclose(result["time_seconds"], np.arange(len(truth)) / 10)
    for key in ["open_loop", "one_step"]:
        np.testing.assert_array_equal(result[key][0], truth[0])
        np.testing.assert_allclose(result[key], truth, atol=5e-7)
    np.testing.assert_array_equal(result["open_loop"][1], result["one_step"][1])


class Nonlinear(Predictor):
    """Depends on current state, preceding state, previous command and current command."""

    def next_obs(self, ctx, a):
        assert not self.training and not torch.is_grad_enabled()
        old = self.current(ctx.h)
        prev = ctx.h[:, (self.L - 2) * self.d : (self.L - 1) * self.d]
        p = old[:, :2] + 0.2 * old[:, :2].square() + 0.1 * prev[:, :2]
        p = p + 0.12 * a + 0.25 * ctx.h[:, -2:]
        return torch.cat((p, old[:, 2:]), dim=-1), None


def test_nonlinear_recursive_compounding_and_one_step_reanchoring():
    ds = exact_recording()
    model = Nonlinear(ds.task, L=3).train()
    first = predict_episode(ds, model, 2, batch_size=4)
    ep = ds.recording
    assert model.training
    # Independent native-time recurrence, including both training-mean command padding
    # and repeated initial state padding. Each one-step target uses the measured past.
    observed = ds.norm.obs(ep.obs)
    actions = ds.norm.action(ep.actions[:-1])
    recursive = [observed[0]]
    reanchored = [observed[0]]
    for t, action in enumerate(actions):
        previous_action = actions[t - 1] if t else np.zeros(2)
        for path, out in ((recursive, recursive), (observed, reanchored)):
            x = path[t]
            position = x[:2] + 0.2 * x[:2] ** 2 + 0.1 * path[max(t - 1, 0)][:2]
            out.append(np.r_[position + 0.12 * action + 0.25 * previous_action, x[2:]])
    np.testing.assert_allclose(
        first["open_loop"], ds.norm.decode_obs(np.array(recursive)), atol=1e-6
    )
    np.testing.assert_allclose(
        first["one_step"], ds.norm.decode_obs(np.array(reanchored)), atol=1e-6
    )
    assert not np.allclose(first["one_step"][-1], first["open_loop"][-1])

    ep.obs[3:] += 6
    perturbed = predict_episode(ds, model, 2, batch_size=1)
    np.testing.assert_array_equal(perturbed["open_loop"], first["open_loop"])
    np.testing.assert_array_equal(perturbed["one_step"][:4], first["one_step"][:4])
    assert not np.allclose(perturbed["one_step"][4:], first["one_step"][4:])


def test_visual_real_history_and_predicted_latent_recurrence():
    n = 7
    rng = np.random.default_rng(42)
    ep = Episode(
        rng.random((n, 5)).astype(np.float32),
        rng.random((n - 1, 2)).astype(np.float32),
        rng.integers(0, 256, (n, 24, 24, 3), dtype=np.uint8),
    )
    ds = Recorded("pusht", ep)
    with torch.random.fork_rng():
        torch.manual_seed(315)
        model = VisualPredictor("pusht", L=3, width=12, dim=8, family="lewm")
    model.train()
    model.encoder.eval()
    original_modes = [m.training for m in model.modules()]
    rng_state = torch.get_rng_state().clone()
    actual = predict_episode(ds, model, 2, batch_size=2)
    assert [m.training for m in model.modules()] == original_modes
    assert torch.equal(torch.get_rng_state(), rng_state)
    model.eval()
    independent = []
    for t in range(n - 1):
        h, _ = history(ep, t, model.L, ds.norm)
        images = ep.images[np.maximum(0, np.arange(t - model.L + 1, t + 1))]
        independent.append(forecast(ds, model, h, ep.actions[t : t + 1], images)["native"][0])
        if t == 0:
            open_path = forecast(ds, model, h, ep.actions, images)["native"]
    np.testing.assert_allclose(actual["one_step"][1:], independent, atol=2e-6)
    np.testing.assert_allclose(actual["open_loop"][1:], open_path, atol=2e-6)

    ep.images[2:] = 0
    ep.obs[2:] += 1
    changed = predict_episode(ds, model, 2, batch_size=2)
    np.testing.assert_array_equal(changed["open_loop"], actual["open_loop"])
    np.testing.assert_array_equal(changed["one_step"][:3], actual["one_step"][:3])
    assert not np.allclose(changed["one_step"][3:], actual["one_step"][3:])


def test_split_lineage_and_episode_without_a_measured_transition():
    ds = exact_recording(n=1)
    model = Reference(ds, "exact", L=4)
    for invalid_id in (1, 3, 2.0, True):
        with pytest.raises(ValueError, match="validation episode"):
            predict_episode(ds, model, invalid_id)
    for invalid_batch in (0, -1, 3.5, True):
        with pytest.raises(ValueError, match="positive integer"):
            predict_episode(ds, model, 2, batch_size=invalid_batch)
    model.lineage = {"split_hash": "different"}
    with pytest.raises(ValueError, match="lineage"):
        predict_episode(ds, model, 2)
    model.lineage = None
    result = predict_episode(ds, model, 2)
    assert result["commands"].shape == (0, 2)
    np.testing.assert_array_equal(result["open_loop"], ds.recording.obs)
    np.testing.assert_array_equal(result["one_step"], ds.recording.obs)


def test_nonfinite_recursive_tail_does_not_contaminate_measured_resets():
    class Unstable(Predictor):
        def next_obs(self, ctx, action):
            old = self.current(ctx.h)
            return torch.where(old.abs() > 5, torch.nan, old + 10), None

    ds = exact_recording()
    result = predict_episode(ds, Unstable(ds.task, L=2), 2)
    assert np.isfinite(result["open_loop"][:2]).all()
    assert np.isnan(result["open_loop"][2:]).all()
    assert np.isfinite(result["one_step"]).all()
