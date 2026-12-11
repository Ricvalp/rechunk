"""Public controls for the Push-T corrective-target playground."""

from pathlib import Path

import numpy as np
import pytest

from rechunk.artifacts import write_json
from rechunk.single_trajectory import ivp_playground as playground
from rechunk.single_trajectory.ivp_explore import solver_settings


def test_prefix_magnitude_is_native_distance_per_command():
    offset = playground.prefix_offset
    assert offset(None, None, None, None) == (25, 10)
    assert offset(-10, None, None, None) == (-10, 0)
    np.testing.assert_allclose(offset(None, None, 50, (3, -4)), (30, -40))
    np.testing.assert_allclose(
        offset(None, None, 5, (-1.5e308, 1.5e308)), [-5 / np.sqrt(2), 5 / np.sqrt(2)]
    )
    assert offset(None, None, 0, (0, 1)) == (0, 0)
    with pytest.raises(ValueError, match="either"):
        offset(1, None, 5, None)
    with pytest.raises(ValueError, match="nonzero"):
        offset(None, None, 5, (0, 0))
    with pytest.raises(ValueError, match="nonnegative"):
        offset(None, None, -5, None)


def test_run_routes_window_perturbation_and_budgets(monkeypatch, tmp_path):
    captured = {}

    def solve(args):
        captured.update(vars(args))
        return tmp_path

    monkeypatch.setattr(playground, "run", solve)
    monkeypatch.setattr(
        playground, "render", lambda p: Path(p) / "visible_replay/index.html"
    )
    playground.main(
        [
            "run",
            "--step",
            "12",
            "--episode",
            "0",
            "--k",
            "5",
            "--b",
            "30",
            "--magnitude",
            "65",
            "--direction",
            "-5",
            "12",
            "--model",
            "both",
            "--max-edit",
            "40",
            "--max-steps",
            "512",
            "--max-rejected",
            "96",
            "--max-seconds",
            "900",
            "--integration-atol",
            "0.002",
            "--endpoint-atol",
            "0.0001",
        ]
    )
    assert [captured[k] for k in ("t", "episode", "k", "b", "h", "model")] == [
        12,
        0,
        5,
        30,
        40,
        "both",
    ]
    assert [
        captured[k] for k in ("max_edit", "max_steps", "max_rejected", "max_seconds")
    ] == [40, 512, 96, 900]
    np.testing.assert_allclose([captured["dx"], captured["dy"]], [-25, 60])
    assert (captured["integration_atol"], captured["endpoint_atol"]) == (0.002, 0.0001)


def test_precision_controls_preserve_defaults_and_validate_overrides():
    assert solver_settings("projected")["endpoint_atol"] == 0.02
    assert solver_settings("full-history")["endpoint_atol"] == 1e-8
    settings = solver_settings("projected", integration_atol=0.002, endpoint_atol=1e-4)
    assert settings == {
        **solver_settings("projected"),
        "integration_atol": 0.002,
        "endpoint_atol": 1e-4,
    }
    for key in ("integration_atol", "endpoint_atol"):
        for invalid in (0, -0.02, float("nan"), float("inf")):
            with pytest.raises(ValueError, match="finite and positive"):
                solver_settings("projected", **{key: invalid})


def test_episode_listing_uses_certified_ids_and_observed_terminal(capsys, tmp_path):
    root = tmp_path / "dino_pretrained"
    write_json(
        root / "results/metrics.json",
        {
            "episodes": [
                {"episode": 6, "original_family": 18, "source_sha256": "test"},
                {"episode": 2, "original_family": 30, "source_sha256": "reserved"},
            ]
        },
    )
    write_json(
        root / "input/families.json",
        [
            {
                "id": 6,
                "n": 86,
                "canonical_original": 18,
                "repo_dynamics_split": "validation",
            },
            {
                "id": 2,
                "n": 100,
                "canonical_original": 30,
                "repo_dynamics_split": "test",
            },
        ],
    )
    playground.main(
        ["list-episodes", "--base", str(tmp_path), "--model", "both", "--b", "30"]
    )
    lines = capsys.readouterr().out.splitlines()
    assert lines[-1].split() == ["6", "validation", "86", "10–40"]
    assert len(lines) == 3
    with pytest.raises(SystemExit) as exc:
        playground.main(
            ["list-episodes", "--base", str(tmp_path), "--model", "dino", "--b", "7"]
        )
    assert exc.value.code == 2
