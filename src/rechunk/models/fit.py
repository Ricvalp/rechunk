"""Fit one world model on the complete original training split from a YAML config."""

import argparse
import fcntl
import os
from pathlib import Path

import torch
import yaml

from rechunk.accounting import physical_budget
from rechunk.artifacts import digest
from rechunk.data import Dataset
from rechunk.data.core import TASKS

from .training import configure, train
from .wandb_tracking import DEFAULT_PROJECT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/world_model/state_mlp.yaml"))
    parser.add_argument("--task", choices=TASKS, default="pusht")
    parser.add_argument("--root", type=Path, default=Path(os.getenv("RECHUNK_ROOT", "artifacts")))
    parser.add_argument("--out", type=Path, help="Use this checkpoint directory exactly")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--val-every", type=int)
    parser.add_argument("--device", help="PyTorch device, for example cpu or cuda:0")
    parser.add_argument("--mode", choices=("online", "offline", "disabled"))
    parser.add_argument("--project", help="W&B project and default checkpoint namespace")
    args = parser.parse_args()

    raw = yaml.safe_load(args.config.read_text())
    if not isinstance(raw, dict):
        parser.error("expected a YAML mapping of world-model settings")
    cfg = configure(raw)
    for key in ("seed", "steps", "val_every", "device"):
        if (value := getattr(args, key)) is not None:
            cfg[key] = value
    if cfg["steps"] < 1 or cfg["val_every"] < 1 or cfg["seed"] < 0:
        parser.error("steps and val_every must be positive, and seed must be nonnegative")

    tracking = cfg.get("wandb", True)
    if isinstance(tracking, bool):
        tracking = {} if tracking else {"mode": "disabled"}
    if not isinstance(tracking, dict):
        parser.error("wandb must be a boolean or a mapping")
    project = args.project if args.project is not None else tracking.get("project", DEFAULT_PROJECT)
    for name in (project, cfg["family"]):
        if not isinstance(name, str) or not name or Path(name).name != name or name == "..":
            parser.error("project and family must each be a single nonempty path component")
    cfg["wandb"] = {**tracking, "project": project}
    if args.mode is not None:
        cfg["wandb"]["mode"] = args.mode
    storage_tracking = dict(cfg["wandb"])
    mode = storage_tracking.pop("mode", None) or os.getenv("WANDB_MODE", "online")
    if mode != "online":
        storage_tracking["mode"] = mode
    if os.getenv("WANDB_ENTITY"):
        storage_tracking.setdefault("entity", os.environ["WANDB_ENTITY"])
    settings_hash = digest({**cfg, "wandb": storage_tracking})[:12]

    ds = Dataset.open(args.root, args.task)
    out = args.out or (
        args.root
        / "checkpoints"
        / project
        / args.task
        / f"{cfg['family']}-s{cfg['seed']}-{settings_hash}"
    )
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(min(3, torch.get_num_threads()))
    with (out / "fit.lock").open("a") as lock, physical_budget(0):
        fcntl.flock(lock, fcntl.LOCK_EX)
        checkpoint = train(ds, cfg, out)
    print(checkpoint)


if __name__ == "__main__":
    main()
