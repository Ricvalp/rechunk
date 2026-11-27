"""Durable, CPU-only development rollouts of immutable EMA policy snapshots."""

import argparse
import fcntl
import itertools
import math
import os
import subprocess
import sys
import time
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from statistics import mean

from rechunk.accounting import physical_budget
from rechunk.artifacts import digest, file_hash, read, write_json
from rechunk.data import Dataset

from .records import data_ids, verify_ids


@contextmanager
def _lock(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        yield


def _immutable(path, value):
    if path.exists():
        if read(path) != value:
            raise ValueError(f"conflicting immutable record: {path}")
    else:
        write_json(path, value)
    return path


def initialize_queue(
    stage,
    ds,
    *,
    total_steps,
    eval_every,
    episodes=16,
    seed_base=81000,
    episode_steps=300,
    cpu_threads=2,
):
    """Freeze the evaluation schedule and paired development resets before training."""
    queue = Path(stage) / "closed_loop"
    if any(
        type(n) is not int or n < 1
        for n in (
            total_steps,
            eval_every,
            episodes,
            episode_steps,
            cpu_threads,
        )
    ):
        raise ValueError("evaluation schedule, counts and thread limit must be positive integers")
    if episode_steps > 300:
        raise ValueError("development evaluation allows up to 300 native commands per reset")
    if type(seed_base) is not int or not 0 <= seed_base <= 2**32 - episodes:
        raise ValueError("reset seeds must fit the native environment's unsigned 32-bit range")
    seeds = list(range(seed_base, seed_base + episodes))
    # All frozen confirmation configurations use the same 50 resets. The collected
    # toys also publish their original reset seeds, independently of shuffled IDs.
    reserved = set(range(97000, 97050)) | set(ds.meta.get("attempted_seeds", []))
    if ds.task == "pusht":
        # The original collector seeded each demonstration reset with its episode ID.
        reserved.update(range(len(ds.meta["lengths"])))
    if set(seeds).intersection(reserved):
        raise ValueError("development resets overlap the frozen final or demonstration cohort")
    steps = sorted({*range(eval_every, total_steps + 1, eval_every), total_steps})
    plan = dict(
        schema=1,
        task=ds.task,
        root=str(Path(ds.root).resolve()),
        train_episodes=len(ds.split["train"]),
        **data_ids(ds),
        total_steps=total_steps,
        eval_every=eval_every,
        steps=steps,
        seeds=seeds,
        episode_steps=episode_steps,
        cpu_threads=cpu_threads,
        device="cpu",
        split="development",
        disturbance=0,
        cache_mode="native",
        weights="EMA",
        native_dt_seconds=0.1,
        selection=[
            "max_success_rate",
            "max_mean_final_overlap" if ds.task == "pusht" else "min_mean_final_position_error",
            "earliest_step",
        ],
    )
    with _lock(queue / "publisher.lock"):
        return _immutable(queue / "plan.json", plan)


def _record(queue, collection, step):
    return queue / collection / f"{step:08d}.json"


def _snapshot(step):
    return Path("snapshots") / f"step-{step:06d}" / "checkpoint.pt"


def _request(stage, plan, step):
    checkpoint = _snapshot(step)
    manifest = read((stage / checkpoint).with_name("manifest.json"))
    if (
        not (stage / checkpoint).is_file()
        or manifest.get("status") != "completed"
        or manifest.get("completed_updates") != step
        or any(
            manifest.get(k) != plan[k]
            for k in ("task", "dataset_hash", "split_hash", "normalizer_hash")
        )
    ):
        raise ValueError(f"invalid immutable snapshot manifest at update {step}")
    checksum = manifest["checkpoint_hash"]
    if not isinstance(checksum, str) or len(checksum) != 64:
        raise ValueError(f"invalid snapshot digest at update {step}")
    return {
        "step": step,
        "checkpoint": str(checkpoint),
        "checkpoint_hash": checksum,
        "plan_hash": digest(plan),
    }


def enqueue_snapshot(stage, step):
    """Publish a small request after the trainer has atomically sealed the full snapshot."""
    stage = Path(stage)
    queue = stage / "closed_loop"
    with _lock(queue / "publisher.lock"):
        plan = read(queue / "plan.json")
        if step not in plan["steps"]:
            raise ValueError(f"update {step} is outside the fixed evaluation schedule")
        return _immutable(_record(queue, "requests", step), _request(stage, plan, step))


def finish_queue(stage):
    """Seal all scheduled requests; recover from interruption after archive publication."""
    stage = Path(stage)
    queue = stage / "closed_loop"
    with _lock(queue / "publisher.lock"):
        plan = read(queue / "plan.json")
        for step in plan["steps"]:
            path = _record(queue, "requests", step)
            if not path.exists() and not (stage / _snapshot(step)).is_file():
                raise ValueError(f"missing scheduled snapshot/request for update {step}")
            _immutable(path, _request(stage, plan, step))
        return _immutable(queue / "finished.json", {"plan_hash": digest(plan)})


def _result_rank(row):
    score = (
        row["mean_final_overlap"] if row["task"] == "pusht" else row["mean_final_position_error"]
    )
    if score is not None and row["task"] != "pusht":
        score = -score
    # An unmeasured endpoint (e.g. nonfinite policy on the first decision) loses
    # a tied success-rate comparison to every fully measured endpoint mean.
    return row["success_rate"], -math.inf if score is None else score, -row["step"]


def _publish_best(stage, winner):
    checkpoint = winner["checkpoint"]
    link = stage / "best.pt"
    if not link.is_symlink() or os.readlink(link) != checkpoint:
        tmp = stage / f".best-{os.getpid()}.tmp"
        tmp.unlink(missing_ok=True)
        tmp.symlink_to(checkpoint)
        os.replace(tmp, link)
    keys = (
        "step",
        "task",
        "plan_hash",
        "checkpoint",
        "checkpoint_hash",
        "episodes",
        "successes",
        "success_rate",
        "mean_final_overlap",
        "mean_final_position_error",
    )
    best = dict(
        best_step=winner["step"],
        result=f"closed_loop/results/{winner['step']:08d}.json",
        **{k: winner[k] for k in keys},
    )
    path = stage / "best.json"
    if not path.exists() or read(path) != best:
        write_json(path, best)


def selected_checkpoint(stage):
    """Return the immutable winner, verifying the result and actual bytes."""
    stage = Path(stage)
    best = read(stage / "best.json")
    queue = stage / "closed_loop"
    step = best["best_step"]
    plan = read(queue / "plan.json")
    row = read(_record(queue, "results", step))
    request = read(_record(queue, "requests", step))
    path = stage / _snapshot(step)
    if (
        request != _request(stage, plan, step)
        or any(best[k] != request[k] or row[k] != request[k] for k in request)
        or file_hash(path) != best["checkpoint_hash"]
    ):
        raise ValueError("best selection does not match its immutable snapshot")
    return path


def _render_gif(path, task, method, step, row):
    from PIL import Image

    from rechunk.visualization.media import panel

    last = row["native_steps"]
    # Sample at most 101 poses, including initial and terminal. Hold each displayed
    # frame for the number of native 100 ms intervals to the next displayed pose.
    stride = max(1, math.ceil(last / 100))
    times = sorted({*range(0, last + 1, stride), last})
    frames = []
    for t in times:
        subtitle = f"Step {t}   {t * 0.1:.1f} s"
        if t == last:
            subtitle += "   " + row["termination"]
        frames.append(
            panel(
                task,
                f"{method}  update {step}  reset {row['seed']}",
                row["observations"],
                t,
                command=row["issued"][t - 1] if t else None,
                subtitle=subtitle,
            ).convert("P", palette=Image.Palette.ADAPTIVE)
        )
    durations = [(b - a) * 100 for a, b in itertools.pairwise(times)] + [100]
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    frames[0].save(
        tmp, "GIF", save_all=True, append_images=frames[1:], duration=durations, loop=0, disposal=2
    )
    os.replace(tmp, path)


_ROLLOUT_KEYS = (
    "seed",
    "success",
    "termination",
    "native_steps",
    "commands_to_success",
    "peak_overlap",
    "terminal_overlap",
    "min_clearance",
    "final_position_error",
    "final_speed",
    "route_switches",
    "mean_plan_change",
    "mean_command_jump",
)


def _evaluate(stage, ds, plan, request):
    from rechunk.evaluation.policy import rollout

    from .sampling import load_policy

    step = request["step"]
    # load_policy verifies the checkpoint hash and data lineage before loading EMA.
    policy = load_policy(stage / request["checkpoint"], ds, device="cpu")
    cfg = {**policy.cfg, "episode_steps": plan["episode_steps"], "evaluation_device": "cpu"}
    rows = []
    directory = stage / "closed_loop" / "episodes" / f"{step:08d}"
    gif = directory / "first-reset.gif"
    request_id = digest(request)
    for seed in plan["seeds"]:
        path = directory / f"{seed}.json"
        if path.exists():
            saved = read(path)
            if saved["request_id"] != request_id or saved["seed"] != seed:
                raise ValueError(f"inconsistent completed rollout at {path}")
        else:
            start = time.monotonic()
            with physical_budget(plan["episode_steps"]) as counter:
                measured = rollout(
                    ds, policy, cfg, seed, magnitude=0, M=cfg["M"], cache_mode="native"
                )
            if measured["native_steps"] != counter["steps"]:
                raise ValueError("rollout and native simulator step counts differ")
            if seed == plan["seeds"][0]:
                _render_gif(gif, ds.task, cfg["method"], step, measured)
            saved = {k: measured[k] for k in _ROLLOUT_KEYS}
            saved.update(
                request_id=request_id,
                wall_seconds=time.monotonic() - start,
                policy_calls=len(measured["calls"]),
                calls_with_retained_cache=sum(
                    call["cache"] is not None for call in measured["calls"]
                ),
                generation_evaluations=sum(
                    call["generation_evaluations"] for call in measured["calls"]
                ),
            )
            write_json(path, saved)
        rows.append(saved)
    if not gif.is_file():
        raise ValueError(f"missing first-seed rollout GIF at update {step}")

    def complete_mean(field):
        values = [r[field] for r in rows]
        return mean(values) if all(v is not None and math.isfinite(v) for v in values) else None

    successes = sum(bool(r["success"]) for r in rows)
    return dict(
        **request,
        task=ds.task,
        method=cfg["method"],
        train_seed=cfg["seed"],
        **{k: cfg[k] for k in ("H", "K", "L", "M")},
        cache_mode="native",
        disturbance=0,
        split="development",
        episodes=len(rows),
        successes=successes,
        success_rate=successes / len(rows),
        mean_final_overlap=complete_mean("terminal_overlap"),
        mean_max_overlap=complete_mean("peak_overlap"),
        mean_final_position_error=complete_mean("final_position_error"),
        native_steps=sum(r["native_steps"] for r in rows),
        terminations=dict(Counter(r["termination"] for r in rows)),
        rollout_wall_seconds=sum(r["wall_seconds"] for r in rows),
        device="cpu",
        cpu_threads=plan["cpu_threads"],
        rollout_gif=str(gif.relative_to(stage)),
        rollouts=rows,
    )


def run_worker(stage, *, once=False, poll_seconds=0.5, parent_pid=None):
    """Drain in schedule order, keeping completed resets across process restarts."""
    import torch

    stage = Path(stage).resolve()
    queue = stage / "closed_loop"
    # Only workers take this long-held lock. Publication never waits for simulation.
    with _lock(queue / "worker.lock"):
        plan = read(queue / "plan.json")
        torch.set_num_threads(plan["cpu_threads"])
        ds = None
        finished = {}
        try:
            write_json(queue / "worker.json", {"status": "running", "pid": os.getpid()})
            # Reconstruct the full leaderboard before publishing. Otherwise a
            # recovering worker could briefly replace a winner by an older loser.
            for step in plan["steps"]:
                result_file = _record(queue, "results", step)
                if result_file.exists():
                    request = read(_record(queue, "requests", step))
                    row = read(result_file)
                    if request != _request(stage, plan, step) or any(
                        row[k] != v for k, v in request.items()
                    ):
                        raise ValueError(f"result provenance mismatch at step {step}")
                    finished[step] = row
            if finished:
                _publish_best(stage, max(finished.values(), key=_result_rank))
            while True:
                for step in plan["steps"]:
                    if step in finished:
                        continue
                    request_file = _record(queue, "requests", step)
                    if not request_file.exists():
                        continue
                    request = read(request_file)
                    if request != _request(stage, plan, step):
                        raise ValueError(
                            f"request changed after snapshot publication at step {step}"
                        )
                    result_file = _record(queue, "results", step)
                    if ds is None:
                        ds = Dataset.open(
                            plan["root"], plan["task"], train_limit=plan["train_episodes"]
                        )
                        verify_ids(plan, ds)
                    row = _evaluate(stage, ds, plan, request)
                    write_json(result_file, row)
                    finished[step] = row
                    _publish_best(stage, max(finished.values(), key=_result_rank))
                done = queue / "finished.json"
                if done.exists():
                    if read(done) != {"plan_hash": digest(plan)}:
                        raise ValueError(
                            "termination marker does not match the fixed evaluation plan"
                        )
                    missing = sorted(set(plan["steps"]) - finished.keys())
                    if missing:
                        # A producer can finish between this pass and the marker read.
                        if all(_record(queue, "requests", n).exists() for n in missing):
                            continue
                        raise ValueError(f"queue sealed with missing requests: {missing}")
                    status = "completed"
                elif once or (parent_pid is not None and os.getppid() != parent_pid):
                    status = "waiting_for_training"
                else:
                    time.sleep(poll_seconds)
                    continue
                write_json(
                    queue / "worker.json", {"status": status, "evaluated_steps": sorted(finished)}
                )
                return status
        except Exception as exc:
            write_json(
                queue / "worker.json",
                {"status": "failed", "error": repr(exc), "evaluated_steps": sorted(finished)},
            )
            raise


def start_worker(stage):
    """Start an independent CPU process. Logs and all queue state stay under the stage."""
    stage = Path(stage).resolve()
    queue = stage / "closed_loop"
    threads = str(read(queue / "plan.json")["cpu_threads"])
    env = {
        **os.environ,
        "CUDA_VISIBLE_DEVICES": "",
        "OMP_NUM_THREADS": threads,
        "MKL_NUM_THREADS": threads,
        "OPENBLAS_NUM_THREADS": threads,
    }
    args = [
        sys.executable,
        "-m",
        "rechunk.policies.closed_loop_eval",
        "--stage",
        str(stage),
        "--parent-pid",
        str(os.getpid()),
    ]
    with (queue / "worker.log").open("ab") as log:
        return subprocess.Popen(
            args,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            start_new_session=True,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, type=Path)
    parser.add_argument(
        "--once", action="store_true", help="process all currently available requests and exit"
    )
    parser.add_argument("--parent-pid", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    run_worker(args.stage, once=args.once, parent_pid=args.parent_pid)


if __name__ == "__main__":
    main()
