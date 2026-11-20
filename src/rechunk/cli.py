"""Commands for explicit, portable experiment manifests."""

import argparse
import os
from pathlib import Path

from .artifacts import read, write_json
from .planning import make_plan


def main():
    parser = argparse.ArgumentParser(prog="rechunk")
    sub = parser.add_subparsers(dest="command", required=True)
    plan = sub.add_parser("plan")
    plan.add_argument("--profile", default="smoke")
    plan.add_argument("--config", type=Path)
    plan.add_argument(
        "--dry-run", action="store_true", help="planning always leaves jobs unexecuted"
    )
    plan.add_argument(
        "--root", type=Path, default=Path(os.environ.get("RECHUNK_ROOT", "artifacts"))
    )
    for name in ("run", "status", "freeze", "render", "report"):
        p = sub.add_parser(name)
        p.add_argument("--plan", required=True, type=Path)
        if name == "run":
            p.add_argument("--job", help="single exact DAG job ID")
            p.add_argument("--through", help="stop after exact stage name within each task/seed")
        if name in ("run", "render", "report"):
            p.add_argument("--task")
            p.add_argument("--seed", type=int)
        if name == "freeze":
            p.add_argument(
                "--selection-record",
                required=True,
                type=Path,
                help="development decision and teacher selection rationale",
            )
    args = parser.parse_args()
    if args.command == "plan":
        path, manifest = make_plan(
            args.config or Path("configs/experiments") / (args.profile + ".yaml"), args.root
        )
        print(f"Plan {path}\n{len(manifest['jobs'])} jobs; budget {manifest['estimated']}")
        for j in manifest["jobs"]:
            print(j["id"], "<-", ", ".join(j["dependencies"]) or "prepared original data")
        if manifest["over_budget"]:
            parser.exit(2, "Budget exceeded: " + str(manifest["over_budget"]) + "\n")
        return
    from .runner import Run

    exp = Run(args.plan)
    if args.command == "status":
        for k in exp.jobs:
            r = exp.record(k)
            print(k, r["status"], r.get("reason", ""))
        return
    if args.command == "freeze":
        from .artifacts import file_hash

        if not exp.final:
            parser.error("freeze requires a confirmation plan")
        if not args.selection_record.read_text().strip():
            parser.error("empty selection rationale")
        target = exp.plan_path.parent / "frozen.json"
        record = dict(
            config_hash=exp.plan["config_hash"],
            selection_sha256=file_hash(args.selection_record),
            rationale=args.selection_record.read_text(),
        )
        if target.exists():
            old = read(target)
            if any(old.get(k) != v for k, v in record.items()):
                raise ValueError("existing frozen selection differs")
            return
        from datetime import datetime, timezone

        write_json(target, {**record, "frozen_at_utc": datetime.now(timezone.utc).isoformat()})
        return
    if args.task and args.task not in exp.c["tasks"]:
        parser.error(f"task {args.task!r} is absent from this plan")
    if args.seed is not None and args.seed not in exp.c["seeds"]:
        parser.error(f"seed {args.seed} is absent from this plan")
    if args.command == "run" and args.job:
        if args.job not in exp.jobs:
            parser.error("unknown job")
        if args.through or args.task or args.seed is not None:
            parser.error("use --job by itself or select stages with --task, --seed and --through")
        exp.run(args.job)
        return
    through = getattr(args, "through", None)
    if through:
        selected = [
            j
            for j in exp.jobs.values()
            if (not args.task or args.task == j["task"])
            and (args.seed is None or args.seed == j["seed"])
        ]
        groups = {(j["task"], j["seed"]) for j in selected}
        matched = {
            (j["task"], j["seed"]) for j in selected if j["id"].rsplit("/", 1)[-1] == through
        }
        if matched != groups:
            parser.error(f"stage {through!r} is absent from {sorted(groups - matched)}")
    stopped = set()
    for jid, j in exp.jobs.items():
        group = (j["task"], j["seed"])
        if (
            group in stopped
            or args.task
            and args.task != j["task"]
            or args.seed is not None
            and args.seed != j["seed"]
        ):
            continue
        if args.command in ("report", "render"):
            if j["kind"] != "report":
                continue
            exp.run(jid, refresh_report=True)
        else:
            exp.run(jid)
        if through == jid.rsplit("/", 1)[-1]:
            stopped.add(group)


if __name__ == "__main__":
    main()
