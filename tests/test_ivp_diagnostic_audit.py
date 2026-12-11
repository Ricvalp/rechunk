"""Audit clocks, physical branching and handling of failed numerical chunks."""

import numpy as np

from rechunk.environments.pusht import PushT
from rechunk.single_trajectory.ivp_diagnostic_audit import audit_and_plot


def simulate(commands):
    env = PushT(18)
    try:
        poses = [env.state.copy()]
        for u in commands:
            pose, _, done, _ = env.step(u)
            assert not done
            poses.append(pose.copy())
        return np.array(poses)
    finally:
        env.close()


def test_physical_audit_executes_exact_command_intervals(tmp_path):
    a, k, b, horizon = 2, 3, 4, 8
    q = a + k
    actions = np.tile([300.0, 330.0], (q + horizon, 1))
    truth = simulate(actions)
    prefix = actions[a:q] + [10, -5]
    repair = actions[q : q + b] + [-6, 4]
    expected = simulate(np.vstack((actions[:a], prefix, repair, actions[q + b :])))
    r = audit_and_plot(
        tmp_path,
        episode_id=6,
        reset_seed=18,
        anchor=a,
        states=truth,
        actions_abs=actions,
        altered_prefix=prefix,
        b=b,
        horizon=horizon,
        candidates={"local": repair, "dino": None},
        projected=True,
    )
    assert r["ticks"] == {"query": q, "rejoin": q + b, "tail": q + horizon}
    assert (
        set(r["branches"]) == {"expert", "unchanged", "local"}
        and "dino" in r["unavailable"]
    )
    np.testing.assert_array_equal(r["branches"]["local"]["obs"], expected)
    np.testing.assert_array_equal(r["branches"]["expert"]["obs"], truth)
    delta = np.linalg.norm(expected[q + b, :2] - truth[q + b, :2])
    np.testing.assert_allclose(r["comparisons"]["local"]["rejoin"]["pusher_px"], delta)
    assert r["comparisons"]["local"]["query"] == r["comparisons"]["unchanged"]["query"]
    projected = r["rendered_projection"]["comparisons"]
    assert projected["local"]["query"] == projected["unchanged"]["query"]
    assert projected["expert"]["rejoin"]["signed_difference"] == [0] * 5
    dx, dy = projected["local"]["rejoin"]["signed_difference"][:2]
    np.testing.assert_allclose(np.hypot(dx, dy), delta)
    assert r["native_steps"] == 3 * len(actions)
