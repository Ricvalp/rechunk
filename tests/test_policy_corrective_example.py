"""A real policy sample is a single plan even if the corrective target is longer."""

import numpy as np
import pytest
import torch
from PIL import Image, ImageDraw

from rechunk.artifacts import file_hash, read, write_json
from rechunk.models.training import lineage
from rechunk.policies.network import TemporalUNet
from rechunk.policies.records import data_ids
from rechunk.policies.sampling import generate_proposals
from rechunk.policies.training import resolved
from rechunk.policies.visualization_chunk import load_visualization_chunk
from rechunk.reporting.corrective_example import write_corrective_examples
from rechunk.teachers.visual_example import build_visual_example
from test_corrective_example import ActionFollower, Recording


def fixture_policy(directory, ds, method):
    directory.mkdir()
    torch.set_num_threads(1)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(17)
        net = TemporalUNet(17, 8)
    cfg = resolved(dict(method=method, H=6, K=2, M=1, width=8, seed=17))
    checkpoint = directory / "checkpoint.pt"
    torch.save(
        dict(**data_ids(ds), task="pusht", cfg=cfg, step=7, ema=net.state_dict(), history_dim=17),
        checkpoint,
    )
    write_json(
        directory / "manifest.json",
        dict(
            **data_ids(ds),
            task="pusht",
            cfg=cfg,
            status="completed",
            completed_updates=7,
            checkpoint_hash=file_hash(checkpoint),
        ),
    )
    alias = directory / "best.pt"
    alias.symlink_to(checkpoint.name)
    return alias


@pytest.mark.parametrize("method", ["W0", "R"])
def test_sample_at_recorded_history_matches_native_policy_chain(tmp_path, method):
    ds = Recording()
    path = fixture_policy(tmp_path / method, ds, method)
    previous, expected = generate_proposals(ds, path, [(0, 2), (0, 4)], seed=31, split="validation")
    chunk, source = load_visualization_chunk(ds, path, 0, 4, seed=31)
    np.testing.assert_array_equal(chunk, expected["chunk"])
    np.testing.assert_array_equal(source["source_cache"], expected["source_cache"])
    if method == "R":
        np.testing.assert_array_equal(source["source_cache"], previous["chunk"][2:])
        assert source["previous_decision_step"] == 2
        with pytest.raises(ValueError):
            load_visualization_chunk(ds, path, 0, 3)
    else:
        assert source["source_cache"] == []
    assert source["method"] == method
    assert source["checkpoint_hash"] == file_hash(path)
    assert source["checkpoint_update"] == 7
    assert source["proposal_seed"] == expected["proposal_seed"]
    assert (source["H"], source["K"]) == (6, 2)

    # Everything available to a policy at step 4 remains intact. Future recorded
    # actions and successor states are used as correction targets only.
    ds.recording.actions[4:] += 50
    ds.recording.obs[5:] -= 35
    replay, _ = load_visualization_chunk(ds, path, 0, 4, seed=31)
    np.testing.assert_array_equal(chunk, replay)
    _, initial = load_visualization_chunk(ds, path, 0, 0, seed=31)
    assert initial["source_cache"] == []


def test_short_policy_proposal_in_longer_corrective_gallery(tmp_path, monkeypatch):
    ds = Recording()
    path = fixture_policy(tmp_path / "R", ds, "R")
    t, k, b, h = 4, 3, 6, 10
    chunk, source = load_visualization_chunk(ds, path, 0, t)
    model = ActionFollower("pusht", 2).eval().requires_grad_(False)
    model.lineage, model.checkpoint_hash = lineage(ds), "test-world-model"
    arguments = dict(
        H=h, B=b, K=k, proposal_source=source, optimizer_config={"iterations": 1, "restarts": 1}
    )
    record = build_visual_example(ds, model, 0, t, proposal=chunk, **arguments)
    commands, poses = record["commands"], record["poses"]
    assert len(chunk) == 6 < k + b
    np.testing.assert_array_equal(commands["proposal_chunk"], chunk)
    np.testing.assert_array_equal(commands["prefix"], chunk[:k])
    assert len(poses["proposal_chunk"]) == len(chunk) + 1
    assert record["proposal_command_steps"] == list(range(t, t + len(chunk)))
    assert record["proposal_observation_steps"] == list(range(t, t + len(chunk) + 1))
    assert len(poses["optimized"]) == k + h + 1
    np.testing.assert_array_equal(
        np.asarray(poses["optimized"])[: k + 1], np.asarray(poses["proposal_chunk"])[: k + 1]
    )
    np.testing.assert_array_equal(
        commands["target"][b:], ds.recording.actions[t + k + b : t + k + h]
    )
    assert record["proposal_source"]["checkpoint_hash"] == file_hash(path)

    labels = []
    draw_text = ImageDraw.ImageDraw.text

    def capture(draw, xy, label, *args, **kwargs):
        labels.append(label)
        return draw_text(draw, xy, label, *args, **kwargs)

    monkeypatch.setattr(ImageDraw.ImageDraw, "text", capture)
    warm_path = fixture_policy(tmp_path / "W0", ds, "W0")
    warm_chunk, warm_source = load_visualization_chunk(ds, warm_path, 0, t)
    warm_record = build_visual_example(
        ds, model, 0, t, proposal=warm_chunk, **{**arguments, "proposal_source": warm_source}
    )
    gallery = write_corrective_examples([record, warm_record], tmp_path / "report")
    case, warm_case = gallery["cases"]
    assert case["id"] != warm_case["id"]
    assert read(warm_case["record"])["proposal_source"]["checkpoint_hash"] == file_hash(warm_path)
    assert {"W0 policy chunk", "R policy chunk"} <= set(labels)
    assert not any("artificial" in s.lower() for s in labels)
    assert case["plot"].is_file()
    with Image.open(case["gif"]) as gif:
        assert gif.n_frames == k + h + 1
    assert "artificially perturbed" not in gallery["html"].read_text().lower()
    assert "artificial" not in case["html"].read_text().lower()
    target = read(case["target"])
    assert target["relative_anchor_step"] == k
    assert target["relative_rejoin_target_step"] == k + b
    assert target["relative_end_observation_step"] == k + h
    assert [r["relative_command_step"] for r in target["rows"]] == list(range(k, k + h))
    with pytest.raises(ValueError):
        build_visual_example(ds, model, 0, t, proposal=chunk[: k - 1], **arguments)
