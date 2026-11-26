from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

from rechunk.artifacts import read
from rechunk.reporting.trajectory_forecasts import _validate, write_trajectory_report


def make_data():
    ds = SimpleNamespace(
        task="pusht",
        meta={"command_dt": 0.1},
        split={"validation": [1, 4]},
        dataset_hash="data",
        split_hash="split",
        norm_hash="norm",
    )
    records = []
    for eid, n in [(1, 3), (4, 5)]:
        truth = np.broadcast_to(
            np.array([250.0, 230.0, 180.0, 220.0, np.deg2rad(179)]), (n, 5)
        ).copy()
        truth[:, 0] += np.arange(n)
        a = truth[1:].copy()
        b = truth[1:].copy()
        a[:, 0] += 1 if eid == 1 else 3
        b[:, 0] += 2
        a[:, 4] = np.deg2rad(-179)
        # A nonfinite angle must not erase a valid pusher or block location.
        # The very large finite center is outside the arena but has a finite error.
        if eid == 4:
            a[-2, 2] = 900
            a[-1, 2] = 1e37
            a[-1, 4] = np.nan
        records.append(
            dict(
                episode_id=eid,
                t=0,
                truth=truth,
                commands=np.zeros((n - 1, 2)),
                models={"state-new": {"open_loop": a, "teacher_forced": b}},
            )
        )
    return ds, records


def test_variable_lengths_modes_nonfinite_and_full_gifs(tmp_path):
    ds, records = make_data()
    result = write_trajectory_report(ds, records, tmp_path)
    summary, curves, episodes = [read(result[key]) for key in ("summary", "curves", "episodes")]

    def get(rows, **kw):
        return next(r for r in rows if all(r[k] == v for k, v in kw.items()))

    assert result["plot"].stat().st_size > 1000 and result["endpoint_plot"].stat().st_size > 1000
    early = get(curves, metric="position", horizon=1)
    late = get(curves, metric="position", horizon=4)
    assert (early["eligible_episodes"], early["paired_n"], early["open_loop_mean"]) == (2, 2, 2)
    assert (late["eligible_episodes"], late["paired_n"], late["open_loop_mean"]) == (1, 1, 3)
    assert early["paired_delta_mean"] == 0 and late["paired_delta_mean"] == 1
    angle = get(summary["endpoints"], metric="angle_degrees")
    assert (angle["open_loop_n"], angle["paired_n"], angle["eligible_episodes"]) == (1, 1, 2)
    assert angle["open_loop_mean"] == pytest.approx(2) and angle["unit"] == "deg"
    status = get(summary["model_status"], mode="open_loop", episode_id=4)
    assert (
        status["finite_poses"],
        status["finite_endpoint"],
        status["first_nonfinite_horizon"],
    ) == (3, False, 4)
    assert status["outside_workspace_poses"] == 1
    tail = get(episodes, episode_id=4, metric="block_position")
    assert tail["open_loop"] == pytest.approx(1e37)
    assert get(episodes, episode_id=4, metric="angle_degrees")["open_loop"] is None
    for e in records:
        eid = e["episode_id"]
        raw = read(result["gifs"][eid].with_suffix(".json"))
        assert raw["times"] == list(range(len(e["truth"])))
        with Image.open(result["gifs"][eid]) as im:
            assert im.n_frames == len(e["truth"])
            im.seek(im.n_frames - 1)
            assert im.info["duration"] == 100
            im.load()
        assert (tmp_path / "episodes" / f"episode-{eid}.html").exists()
        assert f"episode-{eid}.gif" in result["html"].read_text()


def test_validation_requires_each_complete_source_episode():
    ds, records = make_data()
    with pytest.raises(ValueError, match="validation"):
        _validate(ds, records[:1])
    ds.meta["lengths"] = [0, 3, 0, 0, 6]
    with pytest.raises(ValueError, match="terminal"):
        _validate(ds, records)
