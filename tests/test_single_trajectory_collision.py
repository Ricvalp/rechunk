"""Independent, physically measured contact identity and bank provenance tests."""

import numpy as np
import pytest

from rechunk.artifacts import digest, write_json
from rechunk.data import Episode
from rechunk.environments.pusht import PushT
from rechunk.geometric.protocol import checked, signed
from rechunk.single_trajectory.banks import development_bank
from rechunk.single_trajectory.collision_audit import (
    ObjectContacts,
    object_contact_bank,
    verify_contact_bank,
)
from rechunk.single_trajectory.protocol import config_at, PROFILES


def native_commands():
    original, instrumented = PushT(1), PushT(1)
    tracker = ObjectContacts(instrumented)
    obs, commands, counts = [original.state.copy()], [], [original.sim.n_contact_points]
    categories = set()
    try:
        # Seed 1 contains object-only contact, object + wall and wall-only contact
        # while withdrawing the pusher. This independently exercises all four regimes.
        for j in range(130):
            block = original.state[2:4]
            u = block if j < 25 else [0.0, block[1]] if j < 80 else [510.0, 510.0]
            x, reward, done, info = original.step(u)
            y, reward_y, done_y, info_y = tracker.step(u)
            np.testing.assert_array_equal(x, y)
            np.testing.assert_array_equal(
                original.diagnostic_velocity(), instrumented.diagnostic_velocity()
            )
            assert (reward, done, info["coverage"]) == (reward_y, done_y, info_y["coverage"])
            assert original.sim.n_contact_points == instrumented.sim.n_contact_points
            assert bool(original.sim.n_contact_points) == (tracker.touch or tracker.wall)
            obs.append(x)
            commands.append(info["issued_action"])
            counts.append(original.sim.n_contact_points)
            categories.add((tracker.touch, tracker.wall))
            if done:
                break
        return Episode(
            np.array(obs), np.array(commands), contacts=np.array(counts), id=1
        ), categories
    finally:
        tracker.close()
        original.close()
        instrumented.close()


def test_shape_specific_callback_preserves_physics_and_ignores_wall_only_collisions():
    ep, categories = native_commands()
    assert len(ep.actions) == 130
    assert categories == {(False, False), (False, True), (True, False), (True, True)}


def test_replay_query_and_centered_sensitivity_branches_and_detect_resigned_tampering(tmp_path):
    ep, _ = native_commands()

    class Example:
        id = 1
        demo_id = 1
        demo_manifest = {"checksum": "demo-sha"}
        ids = {"dataset_hash": digest(ep.obs)}
        split = {"validation": [1]}

        def episode(self, i):
            assert i == 1
            return ep

        def metadata(self, _):
            return dict(reset_seed=1, source="measured_fixture", family="reset-1")

        def restore(self, i, t):
            env = PushT(1)
            for u in self.episode(i).actions[:t]:
                env.step(u)
            return env

    p = Example()
    cfg = config_at(PROFILES / "smoke.yaml")
    cfg.update(H=8, K=4, B_panel=[4], L_f=2)
    cfg["bank"].update(cases=3, sensitivity_origins=3, long_horizon=20)
    cfg["gate"]["sensitivity_epsilons"] = [1.0]
    development_bank(p, tmp_path, cfg)
    path = object_contact_bank(p, tmp_path, cfg)
    result = verify_contact_bank(path, p)
    assert set(r["origin_kind"] for r in result["sensitivities"]) == {"perturbed_query", "recorded"}
    assert any(r["distribution"] == "query" for r in result["forecasts"])
    original = checked(path.with_name("development.json"))
    for name in ("forecasts", "sensitivities"):
        for before, after in zip(original[name], result[name], strict=True):
            assert before["obs"] == after["obs"] and before["id"] == after["id"]
            assert (
                before["actions"] == after["actions"]
                and after["aggregate_contacts"] == before["contacts"]
            )
    audit = checked(path.with_name("object_contact_audit.json"))
    assert audit["demo"]["wall_only_ticks"] > 0
    assert len(audit["demo"]["object_contacts"]) == len(ep.obs)
    result["sensitivities"][0]["contacts_plus"][0] = not result["sensitivities"][0][
        "contacts_plus"
    ][0]
    write_json(path, signed(result))
    with pytest.raises(ValueError, match="independent physical audit"):
        verify_contact_bank(path, p)
    with pytest.raises(ValueError, match="object-contact-verified"):
        verify_contact_bank(path.with_name("development.json"), p)
