"""Plan, run, verify and rebuild geometric corrective-target experiments locally."""

import argparse
import importlib
import json
import os
from pathlib import Path
import sys
import tempfile

import imageio_ffmpeg
import torch
from rechunk.artifacts import file_hash, read
from .data import Data, SPECS, prepare
from .protocol import STAGES, checked, freeze, plan, receipt, stagepath, verify_plan


def doctor(root):
    if sys.version_info[:2] != (3, 11):
        raise RuntimeError("The pinned runtime requires Python 3.11")
    for package in (
        "numpy",
        "scipy",
        "pymunk",
        "pygame",
        "torch",
        "PIL",
        "yaml",
        "matplotlib",
        "zarr",
    ):
        importlib.import_module(package)
    import subprocess

    ff = imageio_ffmpeg.get_ffmpeg_exe()
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp) / "probe.mp4"
        cmd = [
            ff,
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc=size=64x64:rate=5",
            "-t",
            "0.4",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(path),
        ]
        subprocess.run(cmd, check=True)
        subprocess.run([ff, "-loglevel", "error", "-i", str(path), "-f", "null", "-"], check=True)
    return dict(
        python=sys.version.split()[0],
        torch=torch.__version__,
        cuda=torch.cuda.is_available(),
        ffmpeg=ff,
        mp4_roundtrip=True,
        data={k: (root / "data" / k / "manifest.json").is_file() for k in SPECS},
    )


def validate(run):
    p = verify_plan(run, code=False)
    c = p["config"]
    data = Data.open(c["task"], p["root"])
    if data.ids != p["data_ids"]:
        raise ValueError("data lineage mismatch")
    sel = (
        checked(run / "selection.json") if c["scope"] == "development" else p["selection"]["record"]
    )
    if (
        c["scope"] == "development"
        and sel["evidence_hash"]
        != checked(stagepath(run, c["seeds"][0], "screen") / "receipt.json")["checksum"]
    ):
        raise ValueError("Selection evidence no longer matches screen")
    bank_hashes = {}
    counts = {}
    for seed in c["seeds"]:
        parents = {"plan": p["checksum"]}
        for stage in STAGES[:-1]:
            if stage == "labels":
                parents["selection"] = sel["checksum"]
            d = stagepath(run, seed, stage)
            r = receipt(d, parents)
            if r is None:
                raise ValueError(f"Unfinished stage {d}")
            counts[f"{seed}/{stage}"] = len(r["files"])
            parents[stage] = r["checksum"]
            index = read(d / "index.json")
            for key in ("banks", "ccil_banks", "models", "proposers"):
                for entry in index.get(key, []):
                    if file_hash(run / entry["path"]) != entry["hash"]:
                        raise ValueError("changed artifact parent")
            for path in index.get("attempt_files", []):
                row = checked(run / path)
                if row["bank_path"] not in bank_hashes:
                    bank_hashes[row["bank_path"]] = file_hash(run / row["bank_path"])
                if (
                    row["data_ids"] != data.ids
                    or row["split"] != index["split"]
                    or row["episode_id"] not in data.split[row["split"]]
                    or bank_hashes[row["bank_path"]] != row["bank_hash"]
                    or row["accepted"] != (row["label"] is not None)
                    or (row["accepted"] and len(row["label"]["target"]) != c["H"])
                ):
                    raise ValueError(f"invalid attempt schema/lineage at {path}")
            if stage == "students":
                for entry in index["conditions"]:
                    if (
                        entry["status"] == "completed"
                        and file_hash(entry["checkpoint"]) != entry["checkpoint_hash"]
                    ):
                        raise ValueError("Missing selected policy")
    from .report import validate_report

    evidence = checked(run / "report_receipt.json")
    if evidence["parents"] != {
        str(seed): checked(stagepath(run, seed, "evaluate") / "receipt.json")["checksum"]
        for seed in c["seeds"]
    }:
        raise ValueError("Report input mismatch")
    return dict(stage_files=counts, media=validate_report(run / "report"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    default_root = Path(os.environ.get("RECHUNK_GEOMETRIC_ROOT", "artifacts/geometric"))
    for name in (
        "doctor",
        "prepare",
        "plan",
        "run",
        "select",
        "status",
        "report",
        "validate-artifacts",
    ):
        subp = sub.add_parser(name)
        if name in ("doctor", "prepare", "plan"):
            subp.add_argument("--root", type=Path, default=default_root)
        if name not in ("doctor", "prepare"):
            subp.add_argument("--run-dir", required=True, type=Path)
        if name == "prepare":
            subp.add_argument("--task", choices=SPECS, required=True)
        if name == "plan":
            subp.add_argument("--config", required=True, type=Path)
            subp.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
            subp.add_argument("--selection", type=Path)
            subp.add_argument("--parent-run", type=Path)
        if name == "run":
            subp.add_argument("--through", choices=STAGES, required=True)
            subp.add_argument("--resume", action="store_true")
        if name == "report":
            subp.add_argument("--rebuild", action="store_true")
    args = parser.parse_args()
    run = args.run_dir.resolve() if hasattr(args, "run_dir") else None
    if args.cmd == "doctor":
        result = doctor(args.root.resolve())
    elif args.cmd == "prepare":
        data = prepare(args.task, args.root)
        result = dict(
            task=data.task,
            path=str(data.root / "data" / data.task),
            ids=data.ids,
            episodes={k: len(v) for k, v in data.split.items()},
        )
    elif args.cmd == "plan":
        p = plan(args.config, args.root, run, args.device, args.selection, args.parent_run)
        result = {
            k: p[k]
            for k in (
                "checksum",
                "model_fits",
                "proposer_fits",
                "max_augmented_students_per_seed",
                "stage_order",
                "forecast_cost",
                "data_ids",
            )
        }
        result["run_dir"] = str(run)
    elif args.cmd == "run":
        from .pipeline import run_graph

        run_graph(run, args.through, args.resume)
        return
    elif args.cmd == "select":
        sel = freeze(run)
        result = {k: sel[k] for k in ("status", "B", "rule", "panels", "checksum")}
        if sel["status"] == "no_eligible_horizon":
            from .report import build_report

            result["diagnostic_report"] = str(build_report(run))
    elif args.cmd == "report":
        from .report import build_report

        verify_plan(run, code=False)
        result = dict(report=str(build_report(run)))
    elif args.cmd == "validate-artifacts":
        result = validate(run)
    else:
        p = checked(run / "plan.json")
        result = {"run_dir": str(run), "scope": p["config"]["scope"], "seeds": {}}
        for seed in p["config"]["seeds"]:
            rows = {}
            for s in STAGES[:-1]:
                d = stagepath(run, seed, s)
                rows[s] = (
                    "completed"
                    if (d / "receipt.json").exists()
                    else "partial"
                    if d.exists()
                    else "pending"
                )
                event = run / "progress" / str(seed) / (s + ".json")
                if rows[s] == "partial" and event.is_file():
                    info = read(event)
                    rows[s] = info["status"]
                    if rows[s] == "running" and not Path(f"/proc/{info['pid']}").exists():
                        rows[s] = "interrupted"
                    if info.get("error"):
                        rows[s + "_error"] = info["error"]
                if s in ("students", "labels") and (d / "index.json").exists():
                    from collections import Counter

                    rows[s + "_conditions"] = dict(
                        Counter(r["status"] for r in read(d / "index.json")["conditions"])
                    )
            result["seeds"][seed] = rows
        result["report"] = (
            str(run / "report/index.html") if (run / "report/index.html").exists() else "pending"
        )
    print(json.dumps(result, indent=2, default=str))


if __name__ == "__main__":
    main()
