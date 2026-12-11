"""Resumable world-model-first, single-demonstration Push-T experiment."""

import argparse
import json
import os
import sys
from pathlib import Path

import torch

from rechunk.artifacts import file_hash, runtime, write_json
from rechunk.geometric.protocol import checked
from rechunk.geometric.tracking import tracking_options

from .protocol import PROFILES, config_at, immutable, locked, source_hash, stage_source

STAGES = ("world", "proposer", "teacher", "labels", "students", "evaluate", "report")
STEPS = (
    "plan",
    "bank",
    "world-fit",
    "import-world-fit",
    "contact-audit",
    "evaluation-plan",
    "world-evaluate",
    "freeze",
    "world-report",
    "teacher-report",
    "pilot-queries",
    "label-queries",
    "status",
    *STAGES,
    "run",
)
ROOT = Path("artifacts/single_trajectory")


def arguments(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    subs = cli.add_subparsers(dest="command", required=True)
    scaling = subs.add_parser("scaling-report")
    scaling.add_argument("--runs", type=Path, nargs="+", required=True)
    scaling.add_argument("--output", type=Path, required=True)
    for name in ("inventory", "download", "collect", "prepare"):
        p = subs.add_parser(name)
        p.add_argument("--root", type=Path, default=ROOT)
        if name in ("collect", "prepare"):
            p.add_argument("--original-root", type=Path, default=Path("artifacts"))
            p.add_argument("--collection-episodes", type=int, default=12)
            p.add_argument("--collection-steps", type=int, default=96)
            p.add_argument("--data-seed", type=int, default=20261210)
        if name == "prepare":
            p.add_argument("--source-root", type=Path)
            p.add_argument(
                "--sources",
                nargs="+",
                choices=("original", "collection", "dino", "gpc", "local"),
                default=["original", "dino", "gpc", "collection"],
            )
            p.add_argument("--demo-id", type=int)
    for name in STEPS:
        p = subs.add_parser(name)
        p.add_argument("--run-dir", type=Path, required=True)
        if name == "import-world-fit":
            p.add_argument("--from-run", type=Path, required=True)
        if name == "status":
            continue
        p.add_argument(
            "--root",
            type=Path,
            help="Prepared dataset root, required on first invocation",
        )
        group = p.add_mutually_exclusive_group()
        group.add_argument(
            "--profile", choices=("smoke", "world_model_development", "full_experiment")
        )
        group.add_argument("--config", type=Path)
        p.add_argument("--device", choices=("auto", "cpu", "cuda"))
        p.add_argument(
            "--wandb-mode",
            choices=("online", "offline", "disabled"),
            default=os.getenv("WANDB_MODE", "disabled"),
        )
        p.add_argument("--wandb-project", default="rechunk-pusht-single-trajectory")
        p.add_argument("--log-every", type=int, default=50)
        if name in ("world-fit", "world", "run"):
            p.add_argument(
                "--stop-after",
                type=int,
                help="Absolute world update per architecture; saves a resumable partial fit",
            )
        if name in (
            "run",
            "teacher-report",
            "pilot-queries",
            "label-queries",
            "teacher",
            "labels",
            "students",
            "evaluate",
            "report",
        ):
            p.add_argument(
                "--diagnostic",
                action="store_true",
                help="Isolate downstream development checks with an unready model",
            )
        if name in ("run", "evaluate", "report"):
            p.add_argument(
                "--split", choices=("development", "final"), default="development"
            )
        if name == "run":
            p.add_argument("--through", choices=STAGES, required=True)
    return cli.parse_args(argv)


def prepare_data(a):
    if a.command in ("inventory", "download"):
        from .sources import inventory

        r = inventory(a.root, download=a.command == "download")
        print(json.dumps(r, indent=2))
    elif a.command == "collect":
        from .collection import collect

        r = collect(
            a.root,
            original_root=a.original_root,
            episodes=a.collection_episodes,
            steps=a.collection_steps,
            seed=a.data_seed,
        )
        print(
            f"{len(r['episodes'])} measured episodes, {r['simulator_steps']} simulator ticks"
        )
    else:
        from .data import prepare

        pool = prepare(
            a.root,
            original_root=a.original_root,
            source_root=a.source_root,
            sources=tuple(a.sources),
            collection_episodes=a.collection_episodes,
            collection_steps=a.collection_steps,
            seed=a.data_seed,
            demo_id=a.demo_id,
        )
        print(
            json.dumps(
                {
                    "splits": {k: len(v) for k, v in pool.split.items()},
                    "demo": pool.demo_id,
                    "ids": pool.ids,
                },
                indent=2,
            )
        )


def plan_at(a, run):
    from .data import Pool

    path = run / "plan.json"
    old = checked(path) if path.exists() else {}
    if not old and a.root is None:
        raise ValueError(
            "Provide --root containing the prepared data on first invocation"
        )
    root = Path(a.root or old["root"]).resolve()
    c = (
        config_at(
            a.config or PROFILES / f"{a.profile or 'world_model_development'}.yaml"
        )
        if a.profile or a.config or not old
        else old["config"]
    )
    device = a.device or old.get("device", "auto")
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    pool = Pool.open(root)
    from .model import wm_settings
    from .readiness import gate_settings

    gate_settings(c)
    wm_settings(c)
    manifests = {p.name: file_hash(p) for p in (root / "data").glob("*.json")}
    item = {
        "experiment": "pusht_single_trajectory_v1",
        "root": str(root),
        "config": c,
        "device": device,
        "data_ids": pool.ids,
        "manifests": manifests,
        "source": source_hash(),
    }
    if old:
        # Keep the checkout-at-creation record. Stage-specific receipts validate
        # active dependencies independently when reusing the scientific parents.
        item["source"] = old["source"]
    plan = immutable(path, item)
    if not (run / "runtime.json").exists():
        write_json(run / "runtime.json", runtime())
    torch.set_num_threads(c["cpu_threads"])
    return pool, plan


def import_fit(pool, run, config, device, parent):
    """Reuse a completed fit when only downstream measurement or policy settings change."""
    from .model import load_teacher, wm_settings
    from tempfile import TemporaryDirectory
    import shutil

    parent = parent.resolve()
    if parent == run:
        raise ValueError("Provide a distinct completed parent run")
    p = checked(parent / "plan.json")
    cfg = wm_settings(config)
    if (
        p["data_ids"] != pool.ids
        or wm_settings(p["config"]) != cfg
        or device != p["device"]
    ):
        raise ValueError(
            "World import needs the same training data, normalizer, recipe and training device"
        )
    copies = {}
    for name in cfg["widths"]:
        old = parent / "world" / name
        dest = run / "world" / name
        load_teacher(pool, old / "selected.pt")
        f = checked(old / "fit.json")
        if dest.exists():
            if (
                checked(dest / "fit.json")["checksum"] != f["checksum"]
                or file_hash(dest / "selected.pt") != f["selected_sha256"]
            ):
                raise ValueError(f"Different fitted model at {dest}")
        else:
            dest.parent.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(dir=dest.parent) as tmp:
                stage = Path(tmp) / name
                shutil.copytree(old, stage)
                load_teacher(pool, stage / "selected.pt")
                stage.rename(dest)
        copies[name] = {"fit": f["checksum"], "model": f["selected_sha256"]}
    return immutable(
        run / "imported-world.json",
        {"parent": str(parent), "plan": p["checksum"], "fits": copies},
    )


def status(run):
    p = checked(run / "plan.json")
    print(
        f"{p['config']['profile']}   {run}\nData {p['root']}   training device {p['device']}"
    )
    for name in ("residual", "kinematic"):
        d = run / "world" / name
        if (d / "fit.json").exists():
            r = checked(d / "fit.json")
            print(
                f"{name}: {r['updates']} updates, selected {r['selected_update']} ({r['stop_reason']})"
            )
        elif (d / "last.pt").exists():
            last = torch.load(d / "last.pt", map_location="cpu", weights_only=True)
            print(f"{name}: resumable at update {last['step']}")
        else:
            print(f"{name}: pending")
    gate = run / "world/world_model_readiness.json"
    if gate.exists():
        r = checked(gate)
        print(f"Frozen {r['selected_model']} {r['checkpoint_hash']}")
        for b, v in r["by_B"].items():
            print(f"B={b}: {v['status']} {v['check_counts']}")
    for child in (
        "banks/development.json",
        "banks/object_contact_audit.json",
        "evaluation/final/perturbations.json",
        "proposer/manifest.json",
        "production/pilot/selection.json",
        "diagnostic/pilot/selection.json",
        "students/index.json",
        "diagnostic/students/index.json",
        "evaluation/development/index.json",
        "evaluation/final/index.json",
        "diagnostic/evaluation/development/index.json",
    ):
        if (run / child).is_file():
            print(child)


def experiment(a, run):
    from .banks import development_bank
    from .evaluation import eval_manifest, evaluate_policies
    from .model import train_models
    from .policy import fit_proposer, fit_students
    from .readiness import authorize, freeze_world
    from .report import render_policy_report
    from .teacher import candidate_bank, generate_labels, teacher_pilot
    from .wm_evaluation import evaluate_models
    from .wm_report import render_model_report

    damp = getattr(a, "diagnostic", False)
    split = getattr(a, "split", "development")
    if damp and split == "final":
        raise ValueError("Diagnostic evaluation requires the development split")
    if a.command in ("world-report", "teacher-report", "report"):
        from .report_teacher import render_teacher_report

        checked(run / "plan.json")
        if a.command == "world-report":
            print(render_model_report(run / "world"))
        else:
            print(render_teacher_report(run, diagnostic=damp))
            if a.command == "report":
                print(render_policy_report(run, diagnostic=damp, split=split))
        return 0
    pool, p = plan_at(a, run)
    c, device, world = p["config"], p["device"], run / "world"
    demo = pool.policy_view()
    if a.command == "plan":
        print(run / "plan.json")
        return 0
    steps = (
        list(STAGES[: STAGES.index(a.through) + 1])
        if a.command == "run"
        else [a.command]
    )
    raw_bank = run / "banks/development.json"
    use_object_contacts = c.get("contact_sensor") == "pusher_T"
    bank = run / "banks/object_development.json" if use_object_contacts else raw_bank
    for stage in steps:
        print(f"[{c['profile']}] {stage}   {run}", flush=True)
        groups = {
            "bank": ["bank"],
            "contact-audit": ["bank"],
            "import-world-fit": ["world-fit"],
            "world-fit": ["world-fit"],
            "world-evaluate": ["bank", "world-fit", "world-evaluate"],
            "freeze": ["bank", "world-fit", "world-evaluate"],
            "world": ["bank", "world-fit", "world-evaluate"],
            "proposer": ["policy"],
            "pilot-queries": ["bank", "world-fit", "world-evaluate", "policy"],
            "label-queries": [
                "bank",
                "world-fit",
                "world-evaluate",
                "policy",
                "teacher",
            ],
            "teacher": ["bank", "world-fit", "world-evaluate", "policy", "teacher"],
            "labels": ["bank", "world-fit", "world-evaluate", "policy", "teacher"],
            "students": ["bank", "world-fit", "world-evaluate", "policy", "teacher"],
            "evaluate": [
                "bank",
                "world-fit",
                "world-evaluate",
                "policy",
                "teacher",
                "evaluate",
            ],
        }
        for group in groups.get(stage, []):
            evidence = run / "implementation" / f"{group}.json"
            identity = {"plan": p["checksum"], "files": stage_source(group)}
            if (
                group == "bank"
                and evidence.exists()
                and checked(evidence)["files"] != identity["files"]
            ):
                # A conversion-only implementation change can leave the actual
                # physical bank identical. Prove it by independently executing
                # every branch, keeping the original scientific artifacts intact.
                from tempfile import TemporaryDirectory
                from rechunk.artifacts import digest

                old = checked(evidence)
                if old["plan"] != p["checksum"]:
                    raise ValueError(
                        "Physical bank belongs to a different experiment plan"
                    )
                cert = run / "implementation" / f"bank-replay-{digest(identity)}.json"
                observed = checked(raw_bank)
                if not cert.exists():
                    with TemporaryDirectory(dir=run) as tmp:
                        new = checked(development_bank(pool, Path(tmp), c))
                    if new["checksum"] != observed["checksum"]:
                        raise ValueError(
                            "Independent physical remeasurement changed the development bank"
                        )
                    immutable(
                        cert,
                        {
                            **identity,
                            "original": old["checksum"],
                            "bank": new["checksum"],
                            "reverification_control_ticks": new[
                                "physical_control_ticks"
                            ],
                        },
                    )
                proof = checked(cert)
                if (
                    proof["bank"] != observed["checksum"]
                    or proof["files"] != identity["files"]
                    or proof["original"] != old["checksum"]
                ):
                    raise ValueError(
                        "Physical bank reverification differs from its parents"
                    )
            else:
                immutable(evidence, identity)
        if stage == "import-world-fit":
            import_fit(pool, run, c, device, a.from_run)
        if stage in ("bank", "world", "contact-audit"):
            development_bank(pool, run, c)
            if use_object_contacts or stage == "contact-audit":
                from .collision_audit import object_contact_bank

                object_contact_bank(pool, run, c)
        if use_object_contacts and stage in ("evaluation-plan", "bank", "world"):
            audit = checked(run / "banks/object_contact_audit.json")
            for part in ("development", "final"):
                eval_manifest(
                    pool, c, run / "evaluation" / part, part, contact_audit=audit
                )
        elif stage == "evaluation-plan":
            raise ValueError("Planning requires the verified pusher–T contact sensor")
        if (
            not use_object_contacts
            and not damp
            and stage
            in (
                "teacher",
                "labels",
                "students",
                "evaluate",
                "pilot-queries",
                "label-queries",
            )
        ):
            print(
                "This older plan used aggregate collision callbacks. Use a pusher–T contact plan for production."
            )
            return 3
        if stage in ("world-fit", "world"):
            stop = getattr(a, "stop_after", None)
            if stop is not None and stop < 1:
                raise ValueError("--stop-after must be positive")
            trained = train_models(pool, world, c, device=device, stop_after=stop)
            if not all(trained.get(v, False) for v in c["wm"]["widths"]):
                print(
                    "Saved partial world fit. Repeat with the same run directory to resume."
                )
                return 2
        if stage in ("world-evaluate", "world"):
            evaluate_models(pool, world, c, bank)
        if stage in ("freeze", "world"):
            record = freeze_world(pool, world, c, bank)
            passed = any(b["status"] == "passed" for b in record["by_B"].values())
            print(
                f"Selected {record['selected_model']}  "
                + str({b: r["status"] for b, r in record["by_B"].items()})
            )
            if stage == "world" or not passed:
                render_model_report(world, track=True)
            if not passed and not (
                damp and a.command == "run" and a.through != "world"
            ):
                return 3
        if stage == "proposer":
            fit_proposer(run, pool, demo, c, device)
        if stage in (
            "pilot-queries",
            "label-queries",
            "teacher",
            "labels",
            "students",
            "evaluate",
        ):
            rec = checked(world / "world_model_readiness.json")
            if not damp and not any(
                b["status"] == "passed" for b in rec["by_B"].values()
            ):
                print(f"No horizon passed. See {world / 'world_model_readiness.json'}.")
                return 3
            verified_b = next(
                (int(b) for b, r in rec["by_B"].items() if r["status"] == "passed"),
                c["B_panel"][0],
            )
            authorize(pool, world, c, verified_b, diagnostic=damp)
        if stage in ("pilot-queries", "label-queries", "teacher", "labels"):
            candidate_bank(
                run,
                pool,
                demo,
                c,
                device,
                pilot=stage in ("pilot-queries", "teacher"),
                diagnostic=damp,
            )
        if stage == "teacher":
            path = teacher_pilot(run, pool, demo, c, diagnostic=damp)
            result = checked(path)
            if result["selected_B"] is None:
                print(f"No production-eligible teacher horizon. See {path}.")
                return 4
        if stage == "labels":
            generate_labels(run, pool, demo, c, diagnostic=damp)
        if stage == "students":
            fit_students(run, pool, demo, c, device, diagnostic=damp)
        if stage == "evaluate":
            evaluate_policies(pool, run, c, diagnostic=damp, split=split)
        if stage in ("teacher-report", "report"):
            from .report_teacher import render_teacher_report

            print(render_teacher_report(run, diagnostic=damp))
        if stage == "report":
            print(render_policy_report(run, diagnostic=damp, split=split))
    return 0


def main(argv=None):
    a = arguments(argv)
    if a.command == "scaling-report":
        from .report_scaling import render_scaling

        print(render_scaling(a.runs, a.output))
        return 0
    if a.command in ("inventory", "download", "collect", "prepare"):
        prepare_data(a)
        return 0
    run = a.run_dir.resolve()
    if a.command == "status":
        status(run)
        return 0
    with (
        locked(run),
        tracking_options(
            mode=a.wandb_mode, project=a.wandb_project, log_every=a.log_every
        ),
    ):
        return experiment(a, run)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, PermissionError, FileNotFoundError) as exc:
        sys.exit(str(exc))
