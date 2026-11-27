"""Train the fresh W0 policy or its baseline reviser with asynchronous simulation."""

import argparse
import fcntl
import os
import subprocess
import tempfile
import time
from pathlib import Path

import torch

from rechunk.accounting import physical_budget
from rechunk.artifacts import digest, file_hash, read, write_json
from rechunk.data import Dataset
from rechunk.data.core import TASKS
from . import closed_loop_eval as evaluation
from .records import data_ids
from .training import read_warm_start, resolved, train_policy
from .wandb_tracking import DEFAULT_PROJECT, track_policy_run


def archive_snapshot(stage, step):
    """Pin the full, resumable checkpoint before the trainer's next atomic replacement."""
    checkpoint = stage / "checkpoint.pt"
    receipt = read(stage / "manifest.json")
    if receipt["completed_updates"] != step:
        raise ValueError(f"Expected update {step}, found {receipt['completed_updates']}")
    parent = stage / "snapshots"
    directory = parent / f"step-{step:06d}"
    dest = directory / "checkpoint.pt"
    if directory.exists():
        if (
            read(directory / "manifest.json")["checkpoint_hash"] != receipt["checkpoint_hash"]
            or file_hash(dest) != receipt["checkpoint_hash"]
        ):
            raise ValueError(f"Conflicting snapshot at update {step}")
        return dest
    parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=parent) as scratch:
        tmp = Path(scratch) / "snapshot"
        tmp.mkdir()
        os.link(checkpoint, tmp / "checkpoint.pt")
        if file_hash(tmp / "checkpoint.pt") != receipt["checkpoint_hash"]:
            raise ValueError(f"Checkpoint receipt changed while archiving update {step}")
        write_json(
            tmp / "manifest.json",
            {
                **receipt,
                "status": "completed",
                "source_training_status": receipt["status"],
                "selection": "immutable EMA snapshot at this optimizer update",
            },
        )
        tmp.rename(directory)
    return dest


class StageObserver:
    def __init__(self, stage, tracker, args):
        self.stage, self.tracker = stage, tracker
        self.eval_every, self.checkpoint_every, self.log_every = (
            args.eval_every,
            args.checkpoint_every,
            args.log_every,
        )
        self.steps, self.batch_size = args.steps, args.batch_size
        self.seen = set()
        self.worker = None
        self.retried_worker = False

    def publish(self, step):
        if step < 1:
            return
        periodic = step % self.checkpoint_every == 0
        evaluate = step % self.eval_every == 0 or step == self.steps
        if periodic or evaluate:
            snapshot = archive_snapshot(self.stage, step)
            if periodic:
                periodic_dir = self.stage / "periodic"
                periodic_dir.mkdir(exist_ok=True)
                link = periodic_dir / f"step-{step:06d}.pt"
                if not link.is_symlink():
                    link.symlink_to(os.path.relpath(snapshot, periodic_dir))
                if link.resolve() != snapshot:
                    raise ValueError(f"Conflicting periodic checkpoint {link}")
            if evaluate:
                evaluation.enqueue_snapshot(self.stage, step)
                print(f"Queued closed-loop evaluation at update {step:,}", flush=True)

    def collect(self):
        for p in sorted((self.stage / "closed_loop" / "results").glob("*.json")):
            if p.name not in self.seen:
                result = read(p)
                self.tracker.log_evaluation(result)
                self.seen.add(p.name)
                print(
                    f"Closed-loop update {result['step']:,}: success {result['success_rate']:.1%}",
                    flush=True,
                )
        status = self.worker.poll() if self.worker is not None else None
        if status and not self.retried_worker:
            print(
                f"Evaluation worker exited with code {status}. "
                "Restarting it from the last completed reset.",
                flush=True,
            )
            self.retried_worker = True
            self.worker = evaluation.start_worker(self.stage)
            return None
        return status

    def on_start(self, *, start, ema, curve):
        for row in curve:
            if row["step"] in (1, self.steps) or row["step"] % self.log_every == 0:
                self.tracker.log_training(row["step"], row["loss"], targets=row["targets"])
        self.publish(start)
        self.collect()

    def on_update(self, *, step, loss, ema, completed):
        if step == 1 or completed or step % self.log_every == 0:
            self.tracker.log_training(step, loss, targets=step * self.batch_size)
        self.publish(step)
        self.collect()


def run_stage(ds, stage, cfg, warm, args):
    evaluation_config = dict(
        total_steps=args.steps,
        eval_every=args.eval_every,
        episodes=args.eval_episodes,
        seed_base=args.eval_seed,
        episode_steps=args.eval_episode_steps,
        cpu_threads=args.eval_threads,
    )
    warm_hash = read_warm_start(warm, ds, cfg)[1]["checkpoint_hash"] if warm else None
    settings = dict(
        task=ds.task,
        **data_ids(ds),
        policy=cfg,
        evaluation=evaluation_config,
        warm_start_hash=warm_hash,
        checkpoint_every=args.checkpoint_every,
        log_every=args.log_every,
    )
    signature = digest(settings)
    plan = stage / "fit-settings.json"
    if plan.exists() and read(plan) != settings:
        raise ValueError(
            f"Different training or evaluation settings already exist at {stage}. "
            "Use the original settings to resume, or choose another --run-dir."
        )
    evaluation.initialize_queue(stage, ds, **evaluation_config)
    write_json(plan, settings)
    print(f"{cfg['method']} · {cfg['steps']:,} updates · {stage}", flush=True)
    print(
        f"CPU evaluation every {args.eval_every:,} updates on {args.eval_episodes} fixed resets; "
        f"periodic checkpoint every {args.checkpoint_every:,}.",
        flush=True,
    )
    with track_policy_run(
        stage,
        config=settings,
        signature=signature,
        project=args.project,
        mode=args.mode,
        group=stage.parent.name,
    ) as tracker:
        observer = StageObserver(stage, tracker, args)
        observer.worker = evaluation.start_worker(stage)
        try:
            with physical_budget(0):
                train_policy(
                    ds,
                    cfg,
                    stage,
                    warm_start=warm,
                    resume=(stage / "checkpoint.pt").is_file(),
                    observer=observer,
                )
            evaluation.finish_queue(stage)
            print(
                "Optimizer finished. Collecting any remaining closed-loop evaluations.", flush=True
            )
            while observer.collect() is None:
                time.sleep(0.5)
            if observer.worker.returncode:
                raise RuntimeError(
                    f"Closed-loop worker exited with code {observer.worker.returncode}. "
                    f"See {stage / 'closed_loop' / 'worker.log'}. "
                    "Rerun the same command to recover."
                )
            observer.collect()
            expected = set(range(args.eval_every, args.steps + 1, args.eval_every)) | {args.steps}
            if observer.seen != {f"{step:08d}.json" for step in expected}:
                raise RuntimeError(
                    "Evaluation queue ended before every requested result was recorded"
                )
            best_path = evaluation.selected_checkpoint(stage)
            best = read(best_path.parent / "manifest.json")
            last = read(stage / "manifest.json")
            tracker.finish_metrics(
                last_step=last["completed_updates"],
                best_step=best["completed_updates"],
                best_checkpoint_hash=best["checkpoint_hash"],
                last_checkpoint_hash=last["checkpoint_hash"],
            )
            print(
                f"Best by closed-loop evaluation: {stage / 'best.pt'} "
                f"(update {best['completed_updates']:,})\nLast: {stage / 'last.pt'}",
                flush=True,
            )
        finally:
            worker = observer.worker
            if worker.poll() is None:
                worker.terminate()
                try:
                    worker.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    worker.kill()
                    worker.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=["W0", "R"])
    parser.add_argument("--root", type=Path, default=Path(os.getenv("RECHUNK_ROOT", "artifacts")))
    parser.add_argument("--run-dir", type=Path, help="Experiment directory containing W0/ and R/")
    parser.add_argument("--warm-start", type=Path, help="W0 checkpoint for R (default: W0/last.pt)")
    parser.add_argument("--task", choices=TASKS, default="pusht")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--steps", type=int, default=100_000)
    parser.add_argument("--eval-every", type=int, default=5000)
    parser.add_argument("--checkpoint-every", type=int, default=10_000)
    parser.add_argument("--eval-episodes", type=int, default=16)
    parser.add_argument("--eval-episode-steps", type=int, default=300)
    parser.add_argument(
        "--eval-seed", type=int, default=81_000, help="First fixed development reset seed"
    )
    parser.add_argument("--eval-threads", type=int, default=2)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--h", type=int, default=16)
    parser.add_argument("--k", type=int, default=4)
    parser.add_argument("--m", type=int, default=8, help="Flow network evaluations per policy call")
    parser.add_argument("--bank-refresh", type=int, default=1000)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--project", default=DEFAULT_PROJECT)
    parser.add_argument(
        "--mode",
        choices=("online", "offline", "disabled"),
        default=os.getenv("WANDB_MODE", "online"),
    )
    args = parser.parse_args()
    for key in (
        "steps",
        "eval_every",
        "checkpoint_every",
        "eval_episodes",
        "eval_episode_steps",
        "eval_threads",
        "log_every",
    ):
        if getattr(args, key) < 1:
            parser.error(f"--{key.replace('_', '-')} must be positive")
    if args.seed < 0 or args.eval_seed < 0:
        parser.error("Training and evaluation seeds must be nonnegative")
    if args.method == "W0" and args.warm_start:
        parser.error("W0 trains from scratch; use --warm-start with R")
    if not args.project or args.project in (".", "..") or Path(args.project).name != args.project:
        parser.error("--project must be a single path component")
    ds = Dataset.open(args.root.resolve(), args.task)
    stage = (
        args.run_dir or ds.root / "checkpoints" / args.project / ds.task / f"s{args.seed}"
    ).resolve() / args.method
    warm = (
        (args.warm_start or stage.parent / "W0" / "last.pt").resolve()
        if args.method == "R"
        else None
    )
    if warm and not warm.is_file():
        parser.error(f"Complete W0 first or specify --warm-start; checkpoint not found: {warm}")
    cfg = resolved(
        dict(
            method=args.method,
            seed=args.seed,
            H=args.h,
            K=args.k,
            M=args.m,
            steps=args.steps,
            width=args.width,
            batch_size=args.batch_size,
            bank_refresh=args.bank_refresh,
            device=args.device,
        )
    )
    stage.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(min(3, torch.get_num_threads()))
    with (stage / "fit.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.exit(2, f"Training is already running at {stage}\n")
        run_stage(ds, stage, cfg, warm, args)


if __name__ == "__main__":
    main()
