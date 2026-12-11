"""Frame-by-frame verification of final corrective commands and failed/terminated branches."""

import numpy as np
import pytest
from PIL import Image, ImageColor

from rechunk.artifacts import file_hash, read, write_json
from rechunk.single_trajectory import ivp_rollout_media as media


def archive(root):
    # Synthetic poses make the pusher and command markers separable and exactly testable.
    t, k, b, h = 2, 1, 2, 3
    warmup = [[220, 100], [240, 100]]
    prefix, altered = [[150, 100]], [[160, 100]]
    future = [[200, 125], [215, 125], [230, 125]]
    u = [[200, 160], [215, 170]]
    target = u + future[b:]
    arms = {}
    for branch in ("expert", "unchanged", "local"):
        actions = (
            warmup
            + (prefix if branch == "expert" else altered)
            + (target if branch == "local" else future)
        )
        arms[branch] = {
            "last_tick": len(actions),
            "actions": actions,
            "termination": None,
            "obs": [[60 + i, 60, 300, 300, 0.5] for i in range(len(actions) + 1)],
        }
    q = t + k
    archive = {
        "anchor": t,
        "k": k,
        "b": b,
        "horizon": h,
        "episode_id": 8,
        "reset_seed": 4,
        "ticks": {"query": q, "rejoin": q + b, "tail": q + h},
        "branches": arms,
        "comparisons": {n: {"rejoin": {}} for n in arms},
    }
    accepted = {
        "success": True,
        "U": u,
        "trace": [{"accepted": True, "s": 1.0, "U": u}],
    }
    rows = {
        "local": {
            "status": "success",
            "corrective_actions": u,
            "solver": accepted,
            "target": target,
        },
        "dino": {
            "status": "continuation_step_limit",
            "solver": {"success": False},
            "corrective_actions": None,
            "target": None,
        },
    }
    run = {
        "t": t,
        "K": k,
        "B": b,
        "H": h,
        "q": q,
        "episode": 8,
        "canonical_original": 4,
        "models": rows,
        "expert_prefix": prefix,
        "applied_prefix": altered,
        "expert_continuation": future,
    }
    write_json(root / "run.json", run)
    write_json(root / "physical_audit.json", archive)
    return read(root / "run.json"), read(root / "physical_audit.json")


def test_frames_use_last_issued_command_and_skip_failed_solve(tmp_path):
    import imageio_ffmpeg

    run, audit = archive(tmp_path)
    output = tmp_path / "view"
    files = media.render_rollouts(tmp_path, output)
    info = files["local"]
    rejoin = run["K"] + run["B"]
    assert files["dino"]["video"] is None and not (output / "rollout_dino.mp4").exists()
    assert info["frames"] == run["K"] + run["H"] + 1 and info["rejoin_frame"] == rejoin
    receipt = read(output / "rollouts.json")
    assert receipt["models"] == files
    assert receipt["run_sha256"] == file_hash(tmp_path / "run.json")
    assert receipt["physical_audit_sha256"] == file_hash(
        tmp_path / "physical_audit.json"
    )

    expected = media._frame(run, "local", media._check_archive(run, audit), rejoin)
    with Image.open(output / info["still"]) as still:
        assert np.array_equal(still, expected)
    # Right panel's pink cross is the last action in U. It must not be the first tail action.
    right_top_left = np.array([24 + 2 * 392 + 12, 226])

    def xy(cmd):
        return tuple((right_top_left + np.array(cmd) * media.ARENA / 512.0).astype(int))

    assert expected.getpixel(
        xy(run["models"]["local"]["corrective_actions"][-1])
    ) == ImageColor.getrgb(media.COMMAND)
    assert expected.getpixel(xy(run["expert_continuation"][-1])) != ImageColor.getrgb(
        media.COMMAND
    )
    decoder = imageio_ffmpeg.read_frames(str(output / info["video"]), pix_fmt="rgb24")
    try:
        meta = next(decoder)
        frames = list(decoder)
    finally:
        decoder.close()
    assert len(frames) == info["frames"] and meta["fps"] == 10
    decoded = np.frombuffer(frames[rejoin], np.uint8).reshape(media.HEIGHT, media.W, 3)
    assert np.abs(decoded.astype(float) - np.asarray(expected)).mean() < 3


def test_mismatched_target_and_unexecuted_correction(tmp_path):
    run, audit = archive(tmp_path)
    local = audit["branches"]["local"]
    q = run["q"]
    local["actions"][q][0] += 1
    with pytest.raises(ValueError, match="commands or observation clock"):
        media._check_archive(run, audit)
    local.update(
        last_tick=q,
        obs=local["obs"][: q + 1],
        actions=local["actions"][:q],
        termination="success",
    )
    write_json(tmp_path / "physical_audit.json", audit)
    files = media.render_rollouts(tmp_path, tmp_path / "view")
    assert files["local"]["status"] == "terminated_before_correction"
    assert not list((tmp_path / "view").glob("*.mp4"))
