import argparse
import json
from pathlib import Path

from . import Dataset, inspect_dataset, prepare_pusht, prepare_toy
from .core import TASKS, atomic_json


def main():
    p = argparse.ArgumentParser(
        description="Freeze, inspect, or verify original demonstration episodes."
    )
    p.add_argument("command", choices=("collect", "prepare", "inspect", "verify"))
    p.add_argument("--root", type=Path, default=Path("artifacts"))
    p.add_argument("--task", choices=TASKS, required=True)
    p.add_argument("--archive", type=Path)
    p.add_argument("--train-limit", type=int, choices=(40, 90))
    args = p.parse_args()
    if args.command == "collect" and args.task != "pusht":
        prepare_toy(args.root, args.task)
    elif args.command == "prepare" and args.task == "pusht":
        prepare_pusht(args.root, args.archive)
    elif args.command not in ("verify", "inspect"):
        p.error("use collect for a toy, prepare for Push-T")
    ds = Dataset.open(args.root, args.task, args.train_limit)
    if args.command == "verify":
        from rechunk.environments import verify_branch

        # Independent deterministic rollouts include the whole measured validation
        # trajectory; the final stored action is never assigned a measured successor.
        records = [
            verify_branch(ds, i, len(ds.episode(i).obs) // 2, probe_steps=len(ds.episode(i).obs))
            for i in ds.split["validation"]
        ]
        out = args.root / "development_diagnostics" / "branch_verification" / (args.task + ".json")
        atomic_json(
            out,
            {
                "dataset_hash": ds.dataset_hash,
                "split_hash": ds.split_hash,
                "source_kind": "simulator_evaluation",
                "cohort": "all validation episodes",
                "records": records,
            },
        )
        print(out, sum(r["source_a_verified"] for r in records), "/", len(records), "verified")
        if not all(r["source_a_verified"] for r in records):
            raise SystemExit(2)
    else:
        print(json.dumps(inspect_dataset(ds)["counts"], indent=2))


if __name__ == "__main__":
    main()
