"""Scientific fixtures with explicit clocks and physical replay checks."""

import numpy as np
import pytest
import torch

from rechunk.data import (
    Dataset,
    Episode,
    Normalizer,
    history,
    shift_history,
    valid_anchors,
    prepare_toy,
)
from rechunk.data.core import project
from rechunk.environments import make_env, verify_branch, verified_demo_env


@pytest.fixture(scope="module")
def ds(tmp_path_factory):
    return prepare_toy(tmp_path_factory.mktemp("fixed-data"))


def ident(task="single_route"):
    return Normalizer(
        {
            "task": task,
            "obs_std": [1] * 4,
            "obs_mean": [0] * 4,
            "action_std": [1] * 2,
            "action_mean": [0] * 2,
        }
    )


def test_temporal_contract_and_episode_end():
    t = np.arange(30)[:, None]
    obs = t + [100, 200, 300, 400]
    a = t + [500, 600]
    e = Episode(obs, a)
    h, m = history(e, 7, 2, ident())
    np.testing.assert_equal(h, [106, 206, 306, 406, 107, 207, 307, 407, 506, 606])
    assert m.all()
    assert a[7:11, 0].tolist() == [507, 508, 509, 510]
    assert obs[8, 0] == 108
    for n in (1, 2, 12, 30):
        for t in valid_anchors(n, "teacher"):
            q = t + 4
            assert t >= 1 and q + 15 < n and q + 4 + 2 < n
        assert list(valid_anchors(n, "forecast", horizon=4)) == [i for i in range(n) if i + 4 < n]
        assert list(valid_anchors(n, "policy")) == [i for i in range(n) if i + 15 < n]
        assert list(valid_anchors(n, "teacher")) == [
            i for i in range(1, n) if i + 4 + 16 <= n and i + 4 + 4 + 2 < n
        ]
    # Cover follow-through exceeding the copied tail.
    assert list(valid_anchors(14, "teacher", L=1, H=5, K=4, B=4, L_f=3)) == [0, 1, 2]
    for b in (3, 5):
        assert list(valid_anchors(14, "teacher", H=5, K=2, B=b)) == [
            t for t in range(1, 14) if t + 2 + 5 <= 14 and t + 2 + b + 2 < 14
        ]
    for k, b in [(5, 2), (2, 6)]:
        with pytest.raises(ValueError):
            valid_anchors(14, "teacher", H=5, K=k, B=b)
    init, mask = history(e, 0, 3, ident())
    a[0] *= 0
    np.testing.assert_equal(history(e, 0, 3, ident())[0], init)
    np.testing.assert_equal(mask, [False, False, True, False, False])
    np.testing.assert_equal(init, np.r_[obs[0], obs[0], obs[0], np.zeros(4)])


def test_history_rolls_forward_with_issued_command_and_differentiable_projection():
    h = torch.tensor([[10, 11, 20, 21, 30, 31, 40, 41, 50, 51]], dtype=torch.float64)
    x = torch.tensor([[60.0, 61.0]], requires_grad=True)
    a = torch.tensor([[2.5, 2.5]], requires_grad=True)
    issued = project("two_routes", a)
    assert issued.norm().item() == pytest.approx(2.5)
    nxt = shift_history(h, x, issued, 3, 2)
    torch.testing.assert_close(
        nxt[:, :8].double(), torch.tensor([[20, 21, 30, 31, 60, 61, 50, 51]]).double()
    )
    nxt[:, [-1, -3, -5]].sum().backward()
    assert a.grad is not None and x.grad.abs().max() > 0
    np.testing.assert_equal(project("pusht", np.array([-1.0, 513.0])), [0.0, 512.0])


def test_holdout_isolation_and_non_original_namespace(ds, tmp_path):
    baseline = ds.fit_statistics()
    eps = ds.episode
    held = {*ds.split["test"], *ds.split["validation"]}

    def poisoned(i):
        e = eps(i)
        if i in held:
            return Episode(e.obs + 1e6, e.actions - 1e8)
        return e

    ds.episode = poisoned
    try:
        assert ds.fit_statistics() == baseline
        for i in held:
            with pytest.raises(ValueError):
                ds.require_train(i)
    finally:
        ds.episode = eps
    # A derivative cannot become an original collection by renaming or symlinking a folder.
    d = tmp_path / "development_diagnostics" / "single_route"
    d.mkdir(parents=True)
    (tmp_path / "original_data").mkdir()
    (tmp_path / "original_data" / "single_route").symlink_to(d)
    with pytest.raises(ValueError, match="redirected"):
        Dataset.open(tmp_path, "single_route")
    with pytest.raises(ValueError, match="namespaces"):
        Dataset.open(tmp_path / "development_diagnostics", ds.task)
    subset = Dataset.open(ds.root, ds.task, 40)
    assert subset.split["train"] == ds.split["train"][:40]
    assert subset.split_hash != ds.split_hash and subset.norm_hash != ds.norm_hash


def test_wrapped_angles_and_invertible_scaling():
    norm = ident("pusht")
    x = np.array([[10, 20, 30, 40, np.pi - 1e-5], [10, 20, 30, 40, -np.pi + 1e-5]])
    z = norm.obs(x)
    np.testing.assert_allclose(np.linalg.norm(z[:, 4:], axis=1), 1.0)
    assert np.linalg.norm(z[1] - z[0]) < 3e-5
    np.testing.assert_allclose(norm.decode_obs(z), x)


def test_verified_reset_full_prefix_then_disposable_probe(ds):
    i = ds.split["validation"][0]
    t = 13
    rec = verify_branch(ds, i, t)
    assert rec["source_a_verified"] and rec["render_rng_equal"]
    env = verified_demo_env(ds, i, t, rec)
    try:
        np.testing.assert_allclose(env.state, ds.episode(i).obs[t], rtol=0, atol=1e-12)
        np.testing.assert_allclose(env.step(ds.episode(i).actions[t])[0], ds.episode(i).obs[t + 1])
    finally:
        env.close()


def test_stock_pusht_independent_render_and_contact_continuation():
    # A legal fixed sequence on the original seeded reset. No training rows used.
    engines = [make_env("pusht", 39), make_env("pusht", 39)]
    try:
        for t in range(18):
            engines[1].render()
            command = np.array([160.0 + t, 215.0])
            results = [env.step(command) for env in engines]
            np.testing.assert_allclose(results[0][0], results[1][0], rtol=0, atol=1e-9)
            np.testing.assert_allclose(
                engines[0].diagnostic_velocity(),
                engines[1].diagnostic_velocity(),
                rtol=0,
                atol=1e-9,
            )
            assert results[0][1] == results[1][1]
            if results[0][2]:
                break
    finally:
        for e in engines:
            e.close()


def test_pose_diagram_matches_original_rotated_t_vertices():
    import pymunk
    from rechunk.environments.original_pusht.pusht_env import PushTEnv
    from rechunk.visualization.media import block, transform

    original = PushTEnv.__new__(PushTEnv)
    original.space = pymunk.Space()
    body = original.add_tee((256, 300), 0)

    class RecordPolygons:
        def __init__(self):
            self.polygons = []

        def polygon(self, pts, fill=None):
            self.polygons.append(np.asarray(pts))

        def line(self, *args, **kwargs):
            pass

    for x, y, theta in ((256, 256, np.pi / 4), (180, 290, -2.6), (130, 340, 1.5)):
        body.angle = theta
        body.position = (x, y)
        vertices = [
            transform("pusht", np.array([body.local_to_world(v) for v in shape.get_vertices()]))
            for shape in body.shapes
        ]
        drawn = RecordPolygons()
        block(drawn, [0, 0, x, y, theta], "black")
        for points in drawn.polygons:
            error = min(
                np.linalg.norm(ref[:, None, :] - points[None, :, :], axis=2).min(0).max()
                for ref in vertices
            )
            assert error < 1e-10
