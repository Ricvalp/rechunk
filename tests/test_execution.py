"""Exercise feedback and disturbance clocks through normal rollout interfaces."""

from types import SimpleNamespace

import numpy as np
import pytest

from rechunk.accounting import physical_budget
from rechunk.data.core import Normalizer
from rechunk.environments import make_env
from rechunk.evaluation.policy import _run
from rechunk.planning import build
import yaml


def test_pulse_carries_across_calls_and_issued_command_is_next_history():
    class ContactFixture:
        max_steps = 10

        def reset(self, seed):
            self.t = 0
            return np.zeros(5)

        def project(self, u):
            return np.clip(u, 0, 512)

        def step(self, u):
            self.t += 1
            return (
                np.zeros(5),
                0.0,
                self.t == 10,
                dict(
                    n_contacts=int(self.t == 4),
                    success=False,
                    issued_action=u,
                    coverage=0.0,
                    termination="timeout" if self.t == 10 else None,
                ),
            )

    class Policy:
        cfg = {"method": "R"}

        def __init__(self):
            self.hs = []

        def sample(self, h, cache, noise, M):
            self.hs.append(h.copy())
            return np.full((8, 2), 256.0)

    norm = Normalizer(
        dict(
            task="pusht", obs_mean=[0] * 4, obs_std=[1] * 4, action_mean=[0] * 2, action_std=[1] * 2
        )
    )
    ds = SimpleNamespace(task="pusht", norm=norm)
    pi = Policy()
    cfg = dict(L=2, H=8, K=2, seed=43)
    row = _run(ds, ContactFixture(), pi, cfg, 91, 10, 2, "native")
    assert row["pulse_start"] == 4 and row["pulse_end"] == 8
    assert [c["t"] for c in row["calls"]] == [0, 2, 4, 6, 8]
    np.testing.assert_allclose(
        np.linalg.norm(row["actual_perturbations"], axis=-1), [0, 0, 0, 0, 10, 10, 10, 10, 0, 0]
    )
    # pi.hs[0] is the independent warm-up. The first post-trigger call
    # precedes the first perturbation; the call at t=6 sees the issued a_5.
    np.testing.assert_allclose(pi.hs[4][12:14], row["issued"][5])
    assert row["recovery_steps"] is None and row["post_pulse_observed_steps"] == 2


def test_native_command_budget_and_invalid_semantics():
    env = make_env("single_route", 14)
    with pytest.raises(RuntimeError, match="forbidden"):
        with physical_budget(0):
            env.step(np.zeros(2))
    assert env.steps == 0
    with physical_budget(1) as n:
        env.step(np.zeros(2))
        with pytest.raises(RuntimeError, match="budget"):
            env.step(np.zeros(2))
    assert n["steps"] == 1 and env.steps == 1
    from pathlib import Path

    c = yaml.safe_load(Path("configs/experiments/smoke.yaml").read_text())
    c["caps"]["training_runs"] = 1
    assert "training_runs" in build(c)["over_budget"]
    c["condition"]["K"] = c["condition"]["H"]
    with pytest.raises(ValueError):
        build(c)
