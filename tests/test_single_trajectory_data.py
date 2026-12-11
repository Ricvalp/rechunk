"""Cross-source data provenance, archive clocks, and physically valid branch semantics."""

import pickle
from pathlib import Path

import numpy as np
import pytest
import torch
import zarr

from rechunk.artifacts import file_hash, write_json
from rechunk.environments.pusht import PushT
from rechunk.single_trajectory.data import Builder, Pool, prepare, split_families
from rechunk.single_trajectory.sources import (
    _check_dino,
    _gpc_pose_in_canonical,
    append_local,
    dino_episodes,
    gpc_episodes,
)


def test_dino_absolute_clock_ignores_padding_and_checks_relative_coordinates(tmp_path):
    states = np.arange(2 * 5 * 5, dtype=float).reshape(2, 5, 5)
    actions = states[:, :, :2].copy() + [8, -3]
    relative = actions - states[:, :, :2]
    states[0, 3:] = np.nan
    relative[0, 3:] = np.nan
    for name, value in (("states", states), ("abs_actions", actions), ("rel_actions", relative)):
        torch.save(torch.from_numpy(value), tmp_path / (name + ".pth"))
    (tmp_path / "seq_lengths.pkl").write_bytes(pickle.dumps([3, 5]))
    rows = list(dino_episodes(tmp_path))
    assert [(len(r[1]), len(r[2])) for r in rows] == [(3, 2), (5, 4)]
    np.testing.assert_array_equal(rows[0][2], actions[0, :2])
    np.testing.assert_array_equal(rows[1][1][-1], states[1, 4])
    relative[1, 2, 0] += 1
    torch.save(torch.from_numpy(relative), tmp_path / "rel_actions.pth")
    with pytest.raises(ValueError, match="absolute/relative"):
        list(dino_episodes(tmp_path))


def test_gpc_no_cross_boundary_successor_and_reference_origin(tmp_path):
    group = zarr.open_group(str(tmp_path / "s.zarr"), mode="w")
    o = np.arange(35).reshape(7, 5)
    a = np.arange(14).reshape(7, 2)
    group["data/state"] = o
    group["data/action"] = a
    group["data/n_contacts"] = np.arange(7)
    group["meta/episode_ends"] = np.array([3, 7])
    rows = list(gpc_episodes(tmp_path, "s.zarr"))
    np.testing.assert_array_equal(rows[1][1], o[3:7])
    np.testing.assert_array_equal(rows[1][2], a[3:6])
    ref = np.array([[0, 0, 100, 100, 0], [0, 0, 110, 110, np.pi / 2]], dtype=float)
    np.testing.assert_allclose(_gpc_pose_in_canonical(ref)[:, 2:4], [[100, 55], [155, 110]])


def test_group_split_and_dedup_without_family_leakage():
    b = Builder()
    rng = np.random.default_rng(42)
    for i in range(30):
        o = rng.normal(size=(5, 5))
        a = rng.uniform(100, 300, size=(4, 2))
        o[0, 4] = 0.0
        meta = dict(family=f"family-{i}", source="original", original_id=i)
        b.append(i, meta, o, a, None, "absent")
        equivalent = o.copy()
        equivalent[:, 4] += 2 * np.pi
        b.append(1000 + i, dict(meta, source="mirror"), equivalent, a, None, "absent")
        b.append(2000 + i, dict(meta, source="replay"), o, a + 1, None, "absent")
    groups = split_families(b.rows, 12)
    assert len(b.aliases) == 30
    assert [len(v) for v in groups.values()] == [48, 6, 6]
    for ids in groups.values():
        nominal = set(i for i in ids if i < 1000)
        assert sorted(i - 2000 for i in ids if i >= 2000) == sorted(nominal)
    assert groups == split_families(b.rows, 12)


def measured(seed, n):
    env = PushT(seed)
    o = [env.state.copy()]
    a = []
    c = [env.sim.n_contact_points]
    try:
        for i in range(n):
            state, _, done, info = env.step(
                np.clip(env.state[2:4] + [10 * np.sin(i), 5], 0.0, 512.0)
            )
            o.append(state)
            a.append(info["issued_action"])
            c.append(env.sim.n_contact_points)
            if done:
                break
    finally:
        env.close()
    return np.array(o), np.array(a), np.array(c)


def test_out_of_bounds_and_canonical_disagreement_cut_prefix_before_invalid_transition():
    o, a, _ = measured(15, 18)
    bad = a.copy()
    bad[6, 0] = -1
    row, cs = _check_dino(("key", o, bad, 15))
    assert row["eligible_steps"] == 6 and row["attempted_commands"] == 6 and len(cs) == 7
    assert row["stop"] == "first_out_of_bounds_raw_command"
    shifted = o.copy()
    shifted[9, 3] += 1.0
    row, cs = _check_dino(("key", shifted, a, 15))
    assert row["eligible_steps"] == 8 and row["attempted_commands"] == 9 and len(cs) == 9
    assert row["stop"] == "first_canonical_pose_disagreement"


def test_local_source_requires_real_seeded_successors(tmp_path):
    directory = tmp_path / "downloads/local"
    directory.mkdir(parents=True)
    seed = 12345678
    o, a, c = measured(seed, 12)
    episodes = []
    for i in range(2):
        bad = o.copy()
        if i:
            bad[5, 3] += 1
        path = directory / f"{i}.npz"
        np.savez(path, obs=bad, actions=a, contacts=c)
        episodes.append(
            dict(
                id=str(i),
                file=path.name,
                sha256=file_hash(path),
                reset_seed=seed,
                notice="test measured controls",
                parent_demo_id=None,
            )
        )
    write_json(
        directory / "manifest.json",
        dict(episodes=episodes, contract="pusht-abs-target-10Hz-L2-normalized-xy-sincos-14-v1"),
    )
    from types import SimpleNamespace

    b = Builder()
    compat = {"physical_cost": {}}
    append_local(b, compat, SimpleNamespace(meta={"lengths": [100] * 206}), tmp_path)
    assert len(b.rows) == 1 and b.rows[0]["family"] == f"reset-{seed}"
    assert compat["local"]["episodes"][1]["decision"] == "excluded_failed_native_replay"
    assert compat["physical_cost"]["local_verification"] == 24


@pytest.fixture(scope="module")
def prepared(tmp_path_factory):
    original = Path("artifacts")
    if not (original / "original_data/pusht/dataset.json").exists():
        pytest.skip("optional end-to-end fixture uses pinned original Push-T archive")
    return prepare(
        tmp_path_factory.mktemp("one-demo"),
        original_root=original,
        collection_episodes=3,
        collection_steps=64,
        sources=("original", "collection"),
    )


def test_single_policy_and_broad_world_have_distinct_target_clocks(prepared):
    pool = prepared
    view = pool.policy_view()
    assert len(pool.split["train"]) > 1 and view.split["train"] == [pool.demo_id]
    with pytest.raises(ValueError, match="only the selected"):
        view.episode((pool.demo_id + 1) % 206)
    dyn = pool.episode(pool.demo_id)
    teacher = view.episode(pool.demo_id)
    assert len(dyn.obs) == len(dyn.actions) + 1
    np.testing.assert_array_equal(teacher.actions[: len(dyn.actions)], dyn.actions)
    assert len(teacher.actions) == pool.demo_manifest["policy_command_count"]
    original = pool.original.episode(pool.demo_id)
    np.testing.assert_array_equal(teacher.actions, original.actions[: len(teacher.actions)])
    assert (
        pool.demo_manifest["replay"]["success"]
        and view.ids["normalizer_hash"] == pool.ids["normalizer_hash"]
    )
    assert pool.ids["dataset_hash"] != view.ids["dataset_hash"]


def test_repeated_full_prefix_branches_carry_hidden_state_contact_and_clock(prepared):
    pool = prepared
    e = pool.demo_id
    ep = pool.episode(e)
    t = int(np.flatnonzero(ep.contacts[2:-6] > 0)[0]) + 2
    env1 = pool.restore(e, t)
    env2 = pool.restore(e, t)
    try:
        assert env1.steps == env2.steps == t
        np.testing.assert_array_equal(env1.diagnostic_velocity(), env2.diagnostic_velocity())
        assert env1.sim.n_contact_points == env2.sim.n_contact_points
        for u in ep.actions[t : t + 4] + [2, 0]:
            np.testing.assert_allclose(env1.step(u)[0], env2.step(u)[0], atol=1e-12, rtol=0)
        assert env1.steps == t + 4
    finally:
        env1.close()
        env2.close()


def test_training_only_normalizer_and_validation_receipt_integrity(prepared):
    import json

    pool = prepared
    assert pool.norm.record["source_ids"] == pool.split["train"]
    x = np.concatenate([pool.episode(i).obs[:, :4] for i in pool.split["train"]])
    np.testing.assert_allclose(pool.norm.record["obs_mean"], np.mean(x, axis=0, dtype=np.float64))
    raw = torch.tensor([20.0, 40.0, 200.0, 300.0, 0.71], dtype=torch.float64, requires_grad=True)
    back = pool.norm.decode_obs(pool.norm.obs(raw))
    torch.testing.assert_close(back, raw)
    torch.testing.assert_close(torch.autograd.grad(back.sum(), raw)[0], torch.ones_like(raw))
    receipt = pool.root / "data/dynamics_validation_manifest.json"
    old = receipt.read_bytes()
    try:
        altered = json.loads(old)
        altered["episodes"] = 0
        write_json(receipt, altered)
        with pytest.raises(ValueError, match="receipt changed"):
            Pool.open(pool.root)
    finally:
        receipt.write_bytes(old)
