"""Independent experiment clock, physical intervention, cohort, and provenance checks."""

from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from rechunk.environments.pusht import PushT
from rechunk.geometric.protocol import checked
from rechunk.single_trajectory.banks import contact_cohorts
from rechunk.single_trajectory.evaluation import eval_manifest, recovery, rollout
from rechunk.single_trajectory.protocol import PROFILES, config_at, immutable


def test_recovery_requires_future_contiguous_history_and_dwell():
    e = deepcopy(config_at(PROFILES / "smoke.yaml")["evaluation"])
    e.update(phase_window=1, dwell=3)
    ref = np.zeros((16, 5))
    ref[:, 0] = np.arange(16) * 20
    ref[:, 4] = np.arange(16) * 0.1
    e["caps"] = {k: 0.01 for k in e["caps"]}
    actual = ref.copy()
    actual[:, 4] += 2 * np.pi
    rec = recovery(actual, np.arange(16), ref, 7, e)
    assert (rec["entry_step"], rec["confirmed_step"], rec["recovery_steps"]) == (
        7,
        9,
        2,
    )
    assert not recovery(actual[:9], np.arange(9), ref, 7, e)["recovered"]
    assert not recovery(np.repeat(actual[5:6], 16, axis=0), np.arange(16), ref, 7, e)[
        "recovered"
    ]
    # Every current position is inside the neighborhood at entry, but recent motion is wrong.
    actual[6, 0] += 50
    assert recovery(actual, np.arange(16), ref, 7, e)["entry_step"] == 8


def test_cohort_clock_and_config_guards(tmp_path):
    poses = np.zeros((7, 5))
    poses[:, 4] = np.deg2rad([358, 359, 0, 1, 2, 3, 4])
    assert set(contact_cohorts(poses, [1, 1, 0, 0, 1, 1, 0])) == {
        "onset",
        "separation",
        "recontact",
        "rotation",
    }
    assert contact_cohorts(poses, [0, 0, -1, 0, 0, 0, 0]) == []
    c = config_at(PROFILES / "smoke.yaml")
    for patch in ({"B_panel": [17]}, {"K": 0}, {"edit_radius": 20}):
        f = tmp_path / "config.yaml"
        f.write_text(yaml.safe_dump({**c, **patch}))
        with pytest.raises(ValueError):
            config_at(f)
    f = tmp_path / "case.json"
    assert immutable(f, dict(x=1)) == checked(f)
    with pytest.raises(ValueError):
        immutable(f, dict(x=2))


class NativePool:
    """An independently measured command path, with no learned model dependencies."""

    demo_id = 17
    ids = {"case": "native-replay"}

    class Norm:
        def obs(self, o):
            return np.concatenate(
                [o[..., :4], np.sin(o[..., 4:5]), np.cos(o[..., 4:5])], axis=-1
            )

        def action(self, a):
            return a

    norm = Norm()

    def __init__(self):
        env = self.restore(self.demo_id, 0)
        obs = [env.state.copy()]
        actions = []
        cs = [0]
        try:
            for j in range(60):
                u = np.array([220.0 + j, 230.0])
                o, _, done, _ = env.step(u)
                obs.append(o)
                actions.append(u)
                cs.append(env.sim.n_contact_points)
                if done:
                    break
        finally:
            env.close()
        self.ep = SimpleNamespace(
            actions=np.array(actions), obs=np.array(obs), contacts=np.array(cs)
        )

    def episode(self, i):
        assert i == self.demo_id
        return self.ep

    def restore(self, i, t):
        assert t == 0
        return PushT(i)


class FixedPolicy:
    def __init__(self, point):
        self.target = np.tile(point, (16, 1))
        self.histories = []

    def sample(self, h, noise):
        self.histories.append(h.copy())
        return self.target, self.target


def test_native_matched_and_closed_loop_time_and_intervention(tmp_path):
    pool = NativePool()
    c = config_at(PROFILES / "smoke.yaml")
    ea = c["evaluation"]
    case = dict(
        split="development",
        phase="pre_contact",
        mode="matched",
        t=7,
        direction=[1.0, 0.0],
        magnitude=10,
    )
    p, q = FixedPolicy([40, 40]), FixedPolicy([400, 400])
    a, b = (rollout(pool, pi, case, c, 17) for pi in (p, q))
    end = case["t"] + ea["pulse_len"]
    np.testing.assert_array_equal(a["poses"][: end + 1], b["poses"][: end + 1])
    assert a["matched_prefix_hash"] == b["matched_prefix_hash"]
    assert a["post_max_coverage"] == max(a["coverage"][end - 1 :])
    assert a["post_followup_ticks"] == a["end_step"] - end
    assert not np.array_equal(a["issued"][end], b["issued"][end])
    assert a["end_step"] <= 300 and a["calls"][0]["t"] == end
    np.testing.assert_allclose(
        p.histories[0][12:14], pool.ep.actions[end - 1] + [10, 0]
    )
    np.testing.assert_allclose(
        np.array(a["applied_offsets"])[case["t"] : end], np.tile([10.0, 0.0], (4, 1))
    )
    assert np.count_nonzero(np.linalg.norm(a["applied_offsets"], axis=1)) == 4
    case["mode"] = "closed_loop"
    r = rollout(pool, p, case, c, 17)
    assert r["calls"][0]["t"] == 1 and r["matched_prefix_hash"] is None
    assert not np.array_equal(r["poses"][end], a["poses"][end])
    assert r["exposure"] == a["exposure"] == "full"
    from rechunk.single_trajectory.evaluation import phase_times
    from types import SimpleNamespace
    from rechunk.single_trajectory.collision_audit import ObjectContacts

    env = pool.restore(pool.demo_id, 0)
    sensor = ObjectContacts(env)
    flags = [False]
    for u in pool.ep.actions:
        sensor.step(u)
        flags.append(sensor.touch)
    env.close()
    ep = SimpleNamespace(actions=pool.ep.actions, obs=pool.ep.obs, contacts=flags)
    audit = {
        "checksum": "physical-test-sensor",
        "demo": {
            "object_contacts": flags,
            "phase_clocks": {
                key: phase_times(ep, c["evaluation"], key)
                for key in ("development", "final")
            },
        },
    }
    mode = eval_manifest(pool, c, tmp_path / "dev", "development", contact_audit=audit)
    final = eval_manifest(pool, c, tmp_path / "final", "final", contact_audit=audit)
    assert set(x["t"] for x in mode["cases"]).isdisjoint(x["t"] for x in final["cases"])
    assert {
        x["magnitude"] for x in final["cases"] if x["domain"] == "extrapolation"
    } == {40}
    assert checked(tmp_path / "dev/perturbations.json")["checksum"] == mode["checksum"]


def test_pre_disturbance_completion_is_unexposed():
    pool = NativePool()
    original = pool.restore

    def short(i, t):
        env = original(i, t)
        env.max_steps = 5
        return env

    pool.restore = short
    case = dict(
        split="development",
        phase="pre_contact",
        mode="closed_loop",
        t=7,
        direction=[1.0, 0.0],
        magnitude=10,
    )
    r = rollout(
        pool, FixedPolicy([250, 250]), case, config_at(PROFILES / "smoke.yaml"), 17
    )
    assert (
        r["end_step"] == 5 and r["exposure"] == "unexposed" and r["recovered"] is None
    )
    assert r["post_disturbance_completion"] is None and r["timeout"]
    assert r["post_max_coverage"] is None and r["post_followup_ticks"] is None
