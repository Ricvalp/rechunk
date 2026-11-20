"""Explicit, separate generic-image-pretraining benchmark, no task checkpoint imports."""

import argparse
import fcntl
import os
from pathlib import Path
import time

import torch
import yaml
from huggingface_hub import hf_hub_download

from rechunk.artifacts import digest, file_hash, read, runtime, write_json
from rechunk.data import Dataset
from .diagnostics import evaluate_recorded
from .screen import fixed_cases
from .training import train, load_predictor, lineage
from .visual import DINO_ID, DINO_REV


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["plan", "fit", "report"])
    parser.add_argument(
        "--config", type=Path, default=Path("configs/experiments/generic_pretraining_pilot.yaml")
    )
    parser.add_argument(
        "--root", type=Path, default=Path(os.environ.get("RECHUNK_ROOT", "artifacts"))
    )
    args = parser.parse_args()
    torch.set_num_threads(2)
    root = args.root
    cfg = yaml.safe_load(args.config.read_text())
    group = "generic_image_pretraining"
    uid = cfg["name"] + "-" + digest(cfg)[:12]
    directory = root / "manifests" / uid
    ds = Dataset.open(root, cfg["task"])
    options = cfg["model"]
    if cfg["group"] != "generic-image-pretraining" or options["family"] != "dino":
        raise ValueError("comparator must remain in the generic pretraining group")
    cap = cfg["caps"]
    if any(cfg["estimate"][k] > cap[k] for k in cap):
        raise ValueError("generic comparator exceeds resource caps")
    path = directory / "plan.json"
    cases = fixed_cases(ds, cfg["validation_cases"], cfg["seed"] + 902)
    spec = {
        "config": cfg,
        "config_hash": digest(cfg),
        **lineage(ds),
        "cases": cases,
        "encoder": {
            "repo": DINO_ID,
            "revision": DINO_REV,
            "pretraining": "DINOv2 LVD-142M",
            "file": "model.safetensors",
            "sha256": "ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1",
        },
        "jobs": [
            {
                "id": "fit",
                "dependencies": ["original_data", "pinned_generic_encoder"],
                "status": "planned",
            },
            {"id": "forecast", "dependencies": ["fit"], "status": "planned"},
            {"id": "visualize", "dependencies": ["forecast"], "status": "planned"},
        ],
    }
    if path.exists() and read(path) != spec:
        raise ValueError("plan signature mismatch")
    write_json(path, spec)
    print(path, flush=True)
    if args.stage == "plan":
        return
    with (directory / "writer.lock").open("a+") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        if args.stage == "fit":
            record = {**lineage(ds), "status": "running", "environment": runtime(), "config": cfg}
            weights = hf_hub_download(DINO_ID, "model.safetensors", revision=DINO_REV)
            if file_hash(weights) != spec["encoder"]["sha256"]:
                raise ValueError("official generic checkpoint checksum mismatch")
            fitfile = directory / "fit.json"
            write_json(fitfile, record)
            start = time.perf_counter()
            try:
                ck = train(ds, options, root / "checkpoints" / group / uid)
            except BaseException as e:
                write_json(fitfile, {**record, "status": "failed", "reason": str(e)})
                raise
            write_json(
                fitfile,
                {
                    **record,
                    "status": "completed",
                    "checkpoint": str(ck.relative_to(root)),
                    "sha256": file_hash(ck),
                    "seconds": time.perf_counter() - start,
                },
            )
            model = load_predictor(ck, options["device"])
            print("generic embedding fit done", flush=True)
            s = time.perf_counter()
            result = evaluate_recorded(
                ds,
                model,
                {
                    **cfg["condition"],
                    "cases": cases,
                    "model_name": "generic_DINOv2_JEPA",
                    "references": True,
                },
                root / "development_diagnostics" / group / uid,
            )
            write_json(
                directory / "forecast.json",
                {
                    **lineage(ds),
                    "status": "completed",
                    "seconds": time.perf_counter() - s,
                    "results": str(
                        (Path("development_diagnostics") / group / uid / "forecasts.json")
                    ),
                    "checkpoint_hash": model.checkpoint_hash,
                    "cases": result["cases"],
                },
            )
            print("GPU forecast complete", flush=True)
        else:
            from .visual_review import visual_review

            fit = read(directory / "fit.json")
            check = root / fit["checkpoint"]
            if file_hash(check) != fit["sha256"]:
                raise ValueError("trained checkpoint hash mismatch")
            out = root / "reports" / group / uid
            chosen = []
            for case in cases:
                if case["phase"] not in {r["phase"] for r in chosen}:
                    chosen.append(case)
                if len(chosen) == 2:
                    break
            index = visual_review(
                ds,
                {"selected": check},
                chosen,
                out,
                decoder_frames=cfg["decoder_frames"],
                horizon=10,
            )
            clips = read(index)["clips"]
            scores = root / read(directory / "forecast.json")["results"]
            val = read(scores)["summary"]["generic_DINOv2_JEPA"]["10"]
            links = "".join(
                f'<h2>{c["id"]}</h2><video controls preload="none" src="{c["mp4"]}" poster="{c["gif"]}"></video>'
                f'<p><a href="{c["record"]}">Pose, pixel and latent records</a></p>'
                for c in clips
            )
            stats = "".join(
                f"<tr><td>{metric}</td><td>{val[metric]['episode_mean']:.3f}</td></tr>"
                for metric in (
                    "position",
                    "block_position",
                    "angle_degrees",
                    "real_frame_readout_block_position",
                    "real_frame_readout_angle_degrees",
                )
            )
            (out / "index.html").write_text(
                '<!doctype html><html lang="en"><meta charset="utf-8"><title>Generic DINOv2 pilot</title>'
                "<style>body{font:16px system-ui;max-width:1000px;margin:2rem auto;color:#173143}video{width:100%}td{padding:.3em}</style>"
                "<h1>Generic-image-pretraining comparator</h1><p>Frozen DINOv2 ViT-S/14 features with a task-specific dynamics predictor and "
                f"real-frame pose readout trained on the same 185 original Push-T training episodes. This pilot used {options['steps']} "
                f"updates with batch {options['batch_size']} and one seed. The table reports errors ten native commands ahead on "
                f"{len(cases)} fixed original validation anchors with equal episode weight.</p><table>{stats}</table>"
                f'<p><a href="{os.path.relpath(scores, out)}">All horizons and simple references</a> · '
                f'<a href="{os.path.relpath(path, out)}">Training provenance and fixed cases</a></p>'
                "<p>Independent pixel readouts use real training frames. Layouts compare actual camera images, decoded real latents and recursive "
                "predictions. Generic pretraining remains separate from all strict-from-scratch tables.</p>"
                + links
                + "</html>"
            )
            write_json(
                directory / "visualize.json",
                {
                    "status": "completed",
                    "gallery": str((out / "index.html").relative_to(root)),
                    "cases": len(clips),
                    "sha256": file_hash(index),
                },
            )
            print(out / "index.html", flush=True)


if __name__ == "__main__":
    main()
