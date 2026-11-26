"""Score frozen dynamics on complete original validation demonstrations at their native rate."""

import argparse
import fcntl
import os
from pathlib import Path
import tempfile

import numpy as np
import torch
import yaml

from rechunk.accounting import physical_budget
from rechunk.artifacts import digest, file_hash, read, write_json
from rechunk.data import Dataset
from .training import diagnostic_model, lineage, load_predictor
from .trajectory_rollout import predict_episode


def model_metadata(path, ds, root):
    trained = read(path.parent / "training.json")
    parents = lineage(ds)
    if trained["task"] != ds.task or any(trained[k] != v for k, v in parents.items()):
        raise ValueError(f"Checkpoint and dataset lineage differ: {path}")
    if trained["status"] != "completed" or trained["checkpoint_hash"] != file_hash(path):
        raise ValueError(f"Checkpoint does not match its completed training receipt: {path}")
    cfg = trained["config"]
    selected = trained
    extra = {}
    if "members" in trained:
        member = trained["selected_member"]
        entry = trained["members"][member]
        member_path = path.parent / entry["path"]
        selected = read(member_path.parent / "training.json")
        if selected["checkpoint_hash"] != entry["hash"] or file_hash(member_path) != entry["hash"]:
            raise ValueError("Ensemble member receipt does not match its archived weights")
        extra = {"selected_member": member, "point_forecast": "validation-selected member"}
    if cfg["family"] == "linear":
        extra.update(fitting="least squares", fit_rows=selected["rows"])
    return {
        "path": os.path.relpath(path, root),
        "checkpoint_hash": trained["checkpoint_hash"],
        "family": cfg["family"],
        "seed": cfg["seed"],
        "L": cfg["L"],
        "selected_update": selected.get("selected_step"),
        "training_updates": selected.get("final_step", 0),
        **extra,
    }


def evaluation_plan(ds, root, checkpoints, references, device, *, pinned_member=None):
    models = {
        name: pinned_member
        if name == "ensemble" and pinned_member is not None
        else model_metadata(path, ds, root)
        for name, path in checkpoints.items()
    }
    if set(models).intersection(references):
        raise ValueError("A reference and a learned model cannot share a label")
    for name in references:
        if name not in {"velocity", "persistence"}:
            raise ValueError(f"Unexpected forecast reference: {name}")
        models[name] = {"family": name, "L": 2, "fitting": "none"}
    if not models:
        raise ValueError("Supply at least one checkpoint or reference")
    episodes = [
        {"episode_id": int(eid), "steps": len(ds.episode(eid).obs) - 1}
        for eid in ds.split["validation"]
    ]
    if not episodes or min(row["steps"] for row in episodes) < 1:
        raise ValueError("Each validation episode must contain a measured successor")
    manifest = {
        "protocol_version": 1,
        **lineage(ds),
        "task": ds.task,
        "split": "validation",
        "episodes": episodes,
        "models": models,
        "command_dt": ds.meta["command_dt"],
        "device": device,
        "open_loop": "Start at the first recorded observation with causal left padding. Feed the model's own predicted history and each recorded action until the last measured successor.",
        "teacher_forced": "Reset to the available recorded history at every command and predict one measured successor.",
        "cohort": "Every original validation episode; the final archived command lacks a recorded successor and is excluded.",
        "simulation_steps": 0,
        "new_training_updates": 0,
    }
    return {**manifest, "evaluation_id": "trajectory-forecasts-" + digest(manifest)[:12]}


def collect(ds, checkpoints, manifest, directory):
    """Keep one checksummed array file per model so an interrupted evaluation can resume."""
    records = []
    for spec in manifest["episodes"]:
        eid = spec["episode_id"]
        ep = ds.episode(eid)
        records.append(
            {
                "episode_id": eid,
                "t": 0,
                "truth": np.asarray(ep.obs),
                "commands": np.asarray(ep.actions[: len(ep.obs) - 1]),
                "models": {},
            }
        )
    for name, meta in manifest["models"].items():
        path = directory / f"{name}.npz"
        receipt = path.with_suffix(".json")
        if receipt.exists():
            stored = read(receipt)
            if (
                stored["evaluation_id"] != manifest["evaluation_id"]
                or stored["model"] != name
                or file_hash(path) != stored["sha256"]
            ):
                raise ValueError(f"Cached forecast failed its checksum: {path}")
            with np.load(path, allow_pickle=False) as data:
                arrays = dict(data)
        else:
            print(f"Evaluating {name} on {len(records)} complete validation episodes", flush=True)
            device = manifest["device"]
            if name in checkpoints:
                model = load_predictor(checkpoints[name], device=device)
                if model.checkpoint_hash != meta["checkpoint_hash"]:
                    raise ValueError(f"Checkpoint changed between planning and evaluation: {name}")
            else:
                model = diagnostic_model(ds, name, meta["L"]).to(device)
            arrays = {}
            for record in records:
                eid = record["episode_id"]
                row = predict_episode(ds, model, eid)
                np.testing.assert_array_equal(row["truth"], record["truth"])
                np.testing.assert_array_equal(row["commands"], record["commands"])
                arrays[f"open_loop_{eid}"] = row["open_loop"][1:]
                arrays[f"teacher_forced_{eid}"] = row["one_step"][1:]
            del model
            # Only completed model outputs receive a receipt. A killed writer cannot
            # leave a partial array file that a later invocation will treat as valid.
            with tempfile.NamedTemporaryFile(dir=directory, suffix=".npz", delete=False) as tmp:
                try:
                    np.savez_compressed(tmp, **arrays)
                    tmp.flush()
                    os.fsync(tmp.fileno())
                    os.replace(tmp.name, path)
                finally:
                    Path(tmp.name).unlink(missing_ok=True)
            write_json(
                receipt,
                {
                    "model": name,
                    "evaluation_id": manifest["evaluation_id"],
                    "sha256": file_hash(path),
                },
            )
        for record in records:
            eid = record["episode_id"]
            record["models"][name] = {
                mode: arrays[f"{mode}_{eid}"] for mode in ("open_loop", "teacher_forced")
            }
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(os.getenv("RECHUNK_ROOT", "artifacts")))
    parser.add_argument(
        "--config", type=Path, default=Path("configs/experiments/trajectory_forecasts.yaml")
    )
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "--checkpoint",
        type=Path,
        help="Evaluate this single selected.pt plus the configured references",
    )
    source.add_argument(
        "--ensemble-run",
        type=Path,
        help="Evaluate the best available member of this running or completed ensemble directory",
    )
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument(
        "--predictions-only",
        action="store_true",
        help="Save numerical predictions and skip rendering and publishing",
    )
    parser.add_argument(
        "--mode",
        choices=["online", "offline", "disabled"],
        default=os.getenv("WANDB_MODE", "online"),
    )
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    root = args.root.resolve()
    checkpoints = {k: (root / v).resolve() for k, v in cfg["checkpoints"].items()}
    ds = Dataset.open(root, cfg["task"])
    pinned_member = None
    if args.ensemble_run:
        from .trajectory_checkpoint import resolve_ensemble_best

        path, pinned_member = resolve_ensemble_best(args.ensemble_run.resolve(), ds, root)
        checkpoints = {"ensemble": path}
    elif args.checkpoint:
        checkpoints = {"checkpoint": args.checkpoint.resolve()}
    if any(
        not name or not name.replace("-", "").replace("_", "").isalnum() for name in checkpoints
    ):
        parser.error("Use alphanumeric checkpoint labels with optional hyphens and underscores")
    torch.set_num_threads(min(3, torch.get_num_threads()))
    plan = evaluation_plan(
        ds, root, checkpoints, cfg["references"], args.device, pinned_member=pinned_member
    )
    if args.ensemble_run:
        best = plan["models"]["ensemble"]
        print(
            f"Evaluating ensemble member {best['selected_member']} at update "
            f"{best['selected_update']:,} (checkpoint {best['checkpoint_hash'][:12]})",
            flush=True,
        )
    ident = plan["evaluation_id"]
    directory = root / "development_diagnostics" / ident
    directory.mkdir(exist_ok=True, parents=True)
    with (directory / "evaluation.lock").open("a") as writer, physical_budget(0):
        fcntl.flock(writer, fcntl.LOCK_EX)
        manifest_file = directory / "manifest.json"
        if manifest_file.exists() and read(manifest_file) != plan:
            raise ValueError("Existing evaluation manifest differs")
        write_json(manifest_file, plan)
        print(manifest_file, flush=True)
        episodes = collect(ds, checkpoints, plan, directory)
        if args.predictions_only:
            return
        from rechunk.reporting.trajectory_forecasts import write_trajectory_report
        from rechunk.reporting.trajectory_wandb import publish_trajectory_run

        report = write_trajectory_report(ds, episodes, root / "reports" / ident)
        print(report["html"], flush=True)
        receipt = publish_trajectory_run(report, plan, directory, args.mode)
        if receipt["url"]:
            print(receipt["url"], flush=True)


if __name__ == "__main__":
    main()
