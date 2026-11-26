"""Selection and immutable publication of bootstrap members during an ensemble fit."""

from pathlib import Path

import pytest
import torch

from rechunk.artifacts import digest, file_hash, read, write_json
from rechunk.data import Dataset
from rechunk.models.training import (
    atomic_torch,
    configure,
    lineage,
    load_predictor,
    make_model,
)
from rechunk.models.trajectory_checkpoint import resolve_ensemble_best


def _base(ds, cfg):
    return {
        "task": ds.task,
        **lineage(ds),
        "config": cfg,
        "config_hash": digest(cfg),
        "signature": digest({"config": cfg, **lineage(ds)}),
    }


@pytest.fixture
def ensemble(tmp_path):
    # Resolving a checkpoint only needs dataset identity. No validation examples
    # should be consulted again when choosing among the logged validation scores.
    ds = Dataset()
    ds.task = "pusht"
    ds.meta = {"source_kind": "original_demonstrations"}
    ds.dataset_hash, ds.split_hash, ds.norm_hash = "original", "split", "normalizer"
    ds.normalizer_hash = ds.norm_hash
    cfg = configure({"family": "ensemble", "seed": 17, "L": 2, "width": 8, "steps": 8})
    run = tmp_path / "checkpoints" / "ensemble"
    write_json(run / "training.json", {**_base(ds, cfg), "status": "running"})
    return ds, run, cfg


def _member(ensemble, i, observations, *, completed=False):
    ds, run, parent = ensemble
    cfg = {**parent, "family": "state", "seed": parent["seed"] + i, "bootstrap": True}
    base = _base(ds, cfg)
    path = run / f"member_{i}" / "selected.pt"
    best_step, score = min(observations, key=lambda observation: observation[1])
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(cfg["seed"] + best_step)
        weights = make_model(ds.task, cfg).state_dict()
    atomic_torch(path, {**base, "step": best_step, "model": weights})
    write_json(
        path.parent / "curve.json", [{"step": t, "score": s} for t, s in observations]
    )
    manifest = {**base, "status": "running"}
    if completed:
        manifest.update(
            status="completed",
            selected_step=best_step,
            final_step=observations[-1][0],
            best_score=score,
            checkpoint_hash=file_hash(path),
        )
    write_json(path.parent / "training.json", manifest)
    return path


def test_live_selection_crosses_members_and_pins_active_weights(ensemble, tmp_path):
    ds, run, _ = ensemble
    _member(ensemble, 0, [(1, 0.6), (3, 0.27), (8, 0.31)], completed=True)
    _member(ensemble, 1, [(1, 0.4)])
    _, completed_best = resolve_ensemble_best(run, ds, tmp_path)
    assert completed_best["selected_member"] == 0
    assert completed_best["selected_update"] == 3

    curve = [(1, 0.4), (3, 0.23), (5, 0.26)]
    source = _member(ensemble, 1, curve)
    snapshot, info = resolve_ensemble_best(run, ds, tmp_path)
    assert snapshot != source
    assert info["selected_member"] == 1
    assert info["selected_update"] == 3
    assert info["training_updates"] is None
    assert info["selection_score"] == pytest.approx(0.23)
    assert info["training_status"] == "in_progress"
    pinned_hash = file_hash(source)
    assert file_hash(snapshot) == info["checkpoint_hash"] == pinned_hash
    assert load_predictor(snapshot).checkpoint_hash == pinned_hash
    assert resolve_ensemble_best(run, ds, tmp_path) == (snapshot, info)

    # A later validation with worse loss keeps the original selection and run identity.
    curve.append((6, 0.4))
    write_json(
        source.parent / "curve.json", [{"step": t, "score": s} for t, s in curve]
    )
    assert resolve_ensemble_best(run, ds, tmp_path) == (snapshot, info)
    _member(ensemble, 1, [*curve, (7, 0.11)])
    newer, new_info = resolve_ensemble_best(run, ds, tmp_path)
    assert newer != snapshot
    assert new_info["selected_update"] == 7
    assert file_hash(newer) == file_hash(source) != pinned_hash
    assert file_hash(snapshot) == pinned_hash


def test_missing_or_crossed_first_validation_cannot_publish(
    ensemble, tmp_path, monkeypatch
):
    ds, run, _ = ensemble
    with pytest.raises(ValueError):
        resolve_ensemble_best(run, ds, tmp_path)
    source = _member(ensemble, 0, [(1, 0.5), (3, 0.16)])
    # The trainer atomically replaces selected.pt before it publishes the new curve.
    write_json(source.parent / "curve.json", [{"step": 1, "score": 0.5}])
    monkeypatch.setattr(
        "rechunk.models.trajectory_checkpoint.time.sleep", lambda _: None
    )
    with pytest.raises(ValueError):
        resolve_ensemble_best(run, ds, tmp_path)

    def finish_publication(_):
        write_json(
            source.parent / "curve.json",
            [{"step": 1, "score": 0.5}, {"step": 3, "score": 0.16}],
        )

    monkeypatch.setattr(
        "rechunk.models.trajectory_checkpoint.time.sleep", finish_publication
    )
    _, meta = resolve_ensemble_best(run, ds, tmp_path)
    assert (meta["selected_update"], meta["selection_score"]) == (3, 0.16)


@pytest.mark.parametrize("damage", ["receipt_hash", "checkpoint_lineage"])
def test_member_integrity_is_enforced(ensemble, tmp_path, damage):
    ds, run, _ = ensemble
    path = _member(ensemble, 0, [(1, 0.3), (8, 0.4)], completed=True)
    if damage == "receipt_hash":
        with path.open("ab") as f:
            f.write(b"corrupted")
    else:
        # A self-consistent byte hash still cannot bind weights from another split.
        stored = torch.load(path, map_location="cpu", weights_only=False)
        atomic_torch(path, {**stored, "split_hash": "other-split"})
        receipt = path.parent / "training.json"
        write_json(receipt, {**read(receipt), "checkpoint_hash": file_hash(path)})
    with pytest.raises(ValueError):
        resolve_ensemble_best(run, ds, tmp_path)


def test_finished_ensemble_keeps_its_verified_canonical_path(ensemble, tmp_path):
    ds, run, cfg = ensemble
    members = []
    for i, score in enumerate((0.5, 0.4, 0.12, 0.17, 0.6)):
        path = _member(ensemble, i, [(1, 0.8), (3, score), (8, 0.9)], completed=True)
        members.append(
            {
                "path": str(path.relative_to(run)),
                "hash": file_hash(path),
                "score": score,
            }
        )
    ensemble_path = run / "selected.pt"
    base = _base(ds, cfg)
    atomic_torch(ensemble_path, {**base, "members": members, "selected": 2})
    write_json(
        run / "training.json",
        {
            **base,
            "members": members,
            "selected_member": 2,
            "best_score": 0.12,
            "checkpoint_hash": file_hash(ensemble_path),
            "status": "completed",
        },
    )
    assert resolve_ensemble_best(run, ds, tmp_path) == (ensemble_path, None)
    selected = run / Path(members[2]["path"])
    with selected.open("ab") as f:
        f.write(b"corrupted")
    with pytest.raises(ValueError):
        resolve_ensemble_best(run, ds, tmp_path)
