"""Visualize model-optimized action chunks on a recorded Push-T demonstration."""

import argparse
import fcntl
import os
from pathlib import Path

import numpy as np
import torch

from rechunk.accounting import physical_budget
from rechunk.artifacts import digest, write_json
from rechunk.data import Dataset
from rechunk.evaluation.corrective_example import replay_corrective_example
from rechunk.models.training import lineage, load_predictor
from rechunk.models.trajectory_checkpoint import resolve_ensemble_best
from rechunk.models.trajectory_eval import model_metadata
from rechunk.reporting.corrective_example import write_corrective_examples
from rechunk.teachers.visual_example import build_visual_example


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--checkpoint", type=Path, help="A completed world-model selected.pt")
    source.add_argument(
        "--ensemble-run", type=Path, help="A running or completed ensemble directory"
    )
    parser.add_argument(
        "--root", type=Path, default=Path(os.environ.get("RECHUNK_ROOT", "artifacts"))
    )
    parser.add_argument("--episode", type=int, default=56, help="Original validation episode ID")
    parser.add_argument(
        "--t",
        type=int,
        default=16,
        help="Original demonstration step to use as step 0 in the visualization",
    )
    parser.add_argument("--h", type=int, help="Total commands in the new target (pair with --b)")
    parser.add_argument("--k", type=int, default=8, help="Number of artificial actions to execute")
    parser.add_argument(
        "--b", type=int, help="Number of optimized corrective commands (pair with --h)"
    )
    parser.add_argument(
        "--case",
        type=int,
        nargs=2,
        action="append",
        metavar=("B", "H"),
        help="Correction length and target length; repeat to compare settings",
    )
    parser.add_argument("--seed", type=int, default=31)
    parser.add_argument(
        "--amplitude",
        type=float,
        default=30.0,
        help="Amplitude of the smooth perturbation of expert actions in native pixels",
    )
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if (args.h is None) != (args.b is None):
        parser.error("Supply both --h and --b for a single setting")
    if args.case and args.h is not None:
        parser.error("Choose either --h and --b for one setting or repeat --case B H")
    cases = [(args.b, args.h)] if args.h is not None else args.case or [(8, 32), (16, 32), (32, 64)]
    if len(set(map(tuple, cases))) != len(cases):
        parser.error("Use each (B, H) setting once")
    root = args.root.resolve()
    ds = Dataset.open(root, "pusht")
    if args.episode not in ds.split["validation"]:
        parser.error("--episode must be an original validation episode ID")
    ep = ds.episode(args.episode)
    for b, h in cases:
        if not (0 < args.k < h and 0 < b < h):
            parser.error("Each case requires 0 < K < H and 0 < B < H")
        if args.t < 0 or args.t + args.k + h >= len(ep.obs):
            parser.error(
                f"Episode {args.episode} has {len(ep.obs)} observations; need a measured pose at t+K+H"
            )
    if args.seed < 0 or not np.isfinite(args.amplitude) or args.amplitude < 0:
        parser.error("Use a nonnegative seed and a finite, nonnegative amplitude")

    torch.set_num_threads(min(3, torch.get_num_threads()))
    path, checkpoint = (
        resolve_ensemble_best(args.ensemble_run, ds, root)
        if args.ensemble_run
        else (args.checkpoint.resolve(), None)
    )
    checkpoint = checkpoint or model_metadata(path, ds, root)
    model = load_predictor(path, args.device)
    if model.checkpoint_hash != checkpoint["checkpoint_hash"]:
        raise ValueError("World-model checkpoint changed during loading")
    settings = dict(
        protocol_version=1,
        task=ds.task,
        split="validation",
        **lineage(ds),
        episode_id=args.episode,
        t=args.t,
        K=args.k,
        cases=cases,
        seed=args.seed,
        amplitude=args.amplitude,
        checkpoint=checkpoint,
        device=args.device,
    )
    directory = root / "reports" / ("corrective-examples-" + digest(settings)[:12])
    directory.mkdir(parents=True, exist_ok=True)
    records = []
    with (directory / "build.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for b, h in cases:
            print(
                f"Episode {args.episode}, H={h}, K={args.k}, B={b}. "
                f"Prefix starts at 0, correction at {args.k}, rejoin target at {args.k + b}.",
                flush=True,
            )
            with physical_budget(0):
                record = build_visual_example(
                    ds,
                    model,
                    args.episode,
                    args.t,
                    H=h,
                    K=args.k,
                    B=b,
                    L_f=min(2, h - b),
                    seed=args.seed,
                    amplitude=args.amplitude,
                )
            commands = record["commands"]
            prefix = np.asarray(commands["artificial_chunk"])[: args.k]
            if records:
                first = np.asarray(records[0]["commands"]["artificial_chunk"])
                n = min(len(first), h)
                np.testing.assert_array_equal(
                    first[:n], np.asarray(commands["artificial_chunk"])[:n]
                )
            record["physical_replay"] = replay_corrective_example(
                ds, args.episode, args.t, prefix, commands["target"][:b], follow_steps=h - b
            )
            record["checkpoint"] = checkpoint
            record["id"] = f"ep{args.episode}-t{args.t}-k{args.k}-b{b}-h{h}"
            records.append(record)
        write_json(directory / "settings.json", settings)
        gallery = write_corrective_examples(records, directory)
    print(gallery["html"], flush=True)


if __name__ == "__main__":
    main()
