"""Small actual fits catch stale fit, selection and proposer-bank parent references."""

from pathlib import Path

import pytest
import rechunk.geometric.protocol as protocol
import yaml

from rechunk.artifacts import file_hash, read
from rechunk.geometric.data import prepare
from rechunk.geometric.pipeline import run_graph
from rechunk.geometric.protocol import config_at, freeze, plan, verify_plan


def test_focused_study_recovers_exact_paper_bank_and_frozen_selection(tmp_path, monkeypatch):
    # Hold the implementation preimage fixed while exercising the three actual stage graphs.
    code_hash = protocol.code_identity()
    monkeypatch.setattr(protocol, "code_identity", lambda: code_hash)
    parent_data = tmp_path / "source"
    prepare("pendulum_recovery", parent_data)
    dirs = {s: tmp_path / s for s in ["pilot", "paper", "geodesic"]}
    for study, directory in dirs.items():
        settings = config_at(Path(f"configs/geometric/pendulum_{study}.yaml"))
        settings.update(
            models=["neural"],
            families=["fm"],
            seeds=[17],
            M=1,
            policy_width=8,
            wm_width=8,
            policy_batch=4,
            wm_batch=4,
            wm_steps=1,
            fm_steps=1,
            train_proposals=2,
            screen_cases=1,
            geodesic_cases=1,
            ccil_sigma_panel=[0.05],
            mesh_intervals=[2, 4, 8],
        )
        settings["solver"].update(
            max_steps=2,
            max_direct=1,
            max_corrector=1,
            ccil_max_iter=1,
            mesh_intervals=[2, 4, 8],
            geodesic_max_iter=1,
        )
        cfg = tmp_path / (study + ".yaml")
        cfg.write_text(yaml.safe_dump(settings))
        sel = dirs["pilot"] / "selection.json"
        plan(
            cfg,
            parent_data,
            directory,
            "cpu",
            selection=sel if study != "pilot" else None,
            parent=dirs["paper"] if study == "geodesic" else None,
        )
        if study == "pilot":
            run_graph(directory, "screen", False)
            pilot_selection = freeze(directory)
            frozen_hash = file_hash(sel)
        else:
            assert freeze(directory) == pilot_selection
            run_graph(directory, "labels", False)
            assert file_hash(sel) == frozen_hash

    focused = dirs["geodesic"]
    paper = dirs["paper"]
    p = verify_plan(focused)
    assert p["parent"]["path"] == str(paper)
    assert p["model_fits"] == p["proposer_fits"] == 0
    pfit, ffit = [read(d / "seeds/17/fit/index.json") for d in (paper, focused)]
    for k in ("models", "proposers"):
        assert (paper / pfit[k][0]["path"]).resolve() == (focused / ffit[k][0]["path"]).resolve()
        assert pfit[k][0]["hash"] == ffit[k][0]["hash"]
    pidx, fidx = [read(d / "seeds/17/labels/index.json") for d in (paper, focused)]
    pbank = read(paper / pidx["banks"][0]["path"])
    fbank = read(focused / fidx["banks"][0]["path"])
    assert pbank == fbank and fbank["split"] == "train"
    # Changed parent receipt must invalidate the child even if the training files are intact.
    (paper / "seeds/17/fit/index.json").write_text("{}")
    with pytest.raises(ValueError, match="Changed paper artifacts"):
        verify_plan(focused)
