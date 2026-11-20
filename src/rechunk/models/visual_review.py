"""Train-only pixel readout for visualization, separate from latent dynamics and pose readout."""

from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from scipy.linalg import solve

from rechunk.artifacts import digest, file_hash, read, write_json
from rechunk.data import history
from rechunk.evaluation.common import physical_errors
from rechunk.models import forecast, load_predictor
from rechunk.models.training import check_original, lineage
from rechunk.models.visual import VisualPredictor
from rechunk.visualization.media import HEIGHT, WIDTH, PAPER, frame, label, movie


@torch.no_grad()
def _decoder(ds, model, out, budget, seed):
    dest = out / "rgb_decoder.npz"
    manifest = out / "rgb_decoder.json"
    signature = digest(
        {**lineage(ds), "checkpoint": model.checkpoint_hash, "budget": budget, "seed": seed}
    )
    if manifest.exists():
        meta = read(manifest)
        if meta["signature"] != signature or meta["sha256"] != file_hash(dest):
            raise ValueError("decoder cache provenance mismatch")
        return np.load(dest, allow_pickle=False)
    rng = np.random.default_rng(seed)
    ids = ds.split["train"]
    # Equal-probability episodes; no validation or test pixels enter this fit.
    chosen = []
    for e in ids:
        ds.require_train(e)
    order = {e: rng.permutation(len(ds.episode(e).obs)).tolist() for e in ids}
    while len(chosen) < budget and any(order.values()):
        for i in rng.permutation(ids):
            if order[i]:
                chosen.append((int(i), order[i].pop()))
                if len(chosen) == budget:
                    break
    all_z, all_pixels = [], []
    for start in range(0, len(chosen), 32):
        batch = chosen[start : start + 32]
        pixels = np.stack([ds.episode(e).images[t] for e, t in batch])
        all_z.append(model.encode(pixels[:, None])[:, 0].cpu().numpy())
        all_pixels.append(pixels.reshape(len(pixels), -1).astype("float32") / 255.0)
    X, Y = np.concatenate(all_z), np.concatenate(all_pixels)
    center = X.mean(0)
    base = Y.mean(0)
    X -= center
    Y -= base
    # Fixed ridge scaling. Fit a separate visualizer per frozen checkpoint.
    scale = max(float((X * X).sum() / max(min(X.shape), 1)), 1e-6)
    ridge = 0.001 * scale
    if X.shape[1] <= X.shape[0]:
        gram = X.T @ X
        gram.flat[:: len(gram) + 1] += ridge
        weights = solve(gram, X.T @ Y, assume_a="pos")
    else:
        gram = X @ X.T
        gram.flat[:: len(gram) + 1] += ridge
        weights = X.T @ solve(gram, Y, assume_a="pos")
    np.savez_compressed(dest, center=center, base=base, weights=weights)
    write_json(
        manifest,
        {
            **lineage(ds),
            "signature": signature,
            "source_ids": chosen,
            "source_split": "train",
            "sha256": file_hash(dest),
            "parent": model.checkpoint_hash,
            "ridge": ridge,
            "readout": "centered linear ridge to original RGB values",
        },
    )
    return np.load(dest, allow_pickle=False)


def _decode(z, d):
    return (
        np.rint(255 * ((z - d["center"]) @ d["weights"] + d["base"]).clip(0, 1))
        .astype(np.uint8)
        .reshape(-1, 96, 96, 3)
    )


def _panel(img, title, note):
    canvas = Image.new("RGB", (WIDTH, HEIGHT), PAPER)
    canvas.paste(
        Image.fromarray(img).resize((204, 204), Image.Resampling.NEAREST), ((WIDTH - 204) // 2, 30)
    )
    d = ImageDraw.Draw(canvas)
    label(d, (5, 2), title, 15)
    label(d, (8, 242), note, 13)
    return canvas


def visual_review(
    ds, checkpoints, cases, out_dir, *, device="cpu", horizon=16, decoder_frames=512, seed=601
):
    """checkpoints maps early/intermediate/selected to paths; cases are fixed validation (episode,t)."""
    check_original(ds)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    clips = []
    for stage, path in checkpoints.items():
        model = load_predictor(path, device)
        if not isinstance(model, VisualPredictor) or model.lineage != lineage(ds):
            raise ValueError("visual review requires a same-split visual predictor")
        directory = out / stage
        directory.mkdir(parents=True, exist_ok=True)
        with _decoder(ds, model, directory, decoder_frames, seed) as decoder:
            for case in cases:
                eid, t = (case["episode_id"], case["t"]) if isinstance(case, dict) else case
                if eid not in ds.split["validation"]:
                    raise ValueError("development visual review uses validation episodes only")
                ep = ds.episode(eid)
                n = min(horizon, len(ep.obs) - 1 - t)
                if n <= 0:
                    raise ValueError("no measured successor")
                idx = np.maximum(np.arange(t - model.L + 1, t + 1), 0)
                init = history(ep, t, model.L, ds.norm)[0]
                future = ep.images[t + 1 : t + n + 1]
                pred = forecast(ds, model, init, ep.actions[t : t + n], ep.images[idx])
                with torch.no_grad():
                    measured_z = model.encode(future[None])
                    real_poses = ds.norm.decode_obs(model.decode(measured_z))[0].cpu().numpy()
                    actual = measured_z[0].cpu().numpy()
                recon = _decode(actual, decoder)
                imag = _decode(pred["latent"], decoder)
                real_pose_err = physical_errors(ds.task, ep.obs[t + 1 : t + n + 1], real_poses)
                pred_pose_err = physical_errors(ds.task, ep.obs[t + 1 : t + n + 1], pred["native"])
                rgb_error = (
                    lambda x: ((x.astype("float32") - future) / 255.0).__pow__(2).mean((1, 2, 3))
                )
                re = rgb_error(recon)
                pe = rgb_error(imag)
                clip_id = f"{model.family}-{stage}-e{eid}-t{t}"
                mp4 = directory / (clip_id + ".mp4")
                with torch.no_grad():
                    initial_z = model.encode(ep.images[idx][None])[0].cpu().numpy()
                initial_recon = _decode(initial_z, decoder)
                train_seed = model.training_config["seed"]

                def frames():
                    for slot, at in enumerate(idx):
                        blank = Image.new("RGB", (WIDTH, HEIGHT), PAPER)
                        label(
                            ImageDraw.Draw(blank),
                            (8, 100),
                            "Forecast starts after the first command",
                            14,
                        )
                        for _ in range(2):
                            yield frame(
                                [
                                    _panel(
                                        ep.images[at],
                                        "Observed initialization",
                                        f"history slot {slot + 1}/{model.L}",
                                    ),
                                    _panel(
                                        initial_recon[slot],
                                        "Decoded observed context",
                                        "real-frame embedding",
                                    ),
                                    blank,
                                ],
                                f"Push-T   {clip_id}   train seed {train_seed}   context t={at}",
                                "Observed initial RGB history   •   no future image supplied to the forecast",
                            )
                    for j in range(n):
                        yield frame(
                            [
                                _panel(
                                    future[j],
                                    "Original recorded camera",
                                    f"recorded row {t + 1 + j}",
                                ),
                                _panel(
                                    recon[j],
                                    "Decoded held-out real features",
                                    f"readout RGB MSE {re[j]:.4f}",
                                ),
                                _panel(
                                    imag[j],
                                    "Decoded recursive forecast",
                                    f"forecast RGB MSE {pe[j]:.4f}",
                                ),
                            ],
                            f"Push-T   {clip_id}   train seed {train_seed}   native t={t + j + 1}   {j + 1} issued commands",
                            f"Measured versus predicted block error {real_pose_err['block_position'][j]:.2f} / "
                            f"{pred_pose_err['block_position'][j]:.2f} native units   •   same train-only pixel decoder",
                        )

                movie(mp4, frames())
                record = {
                    **lineage(ds),
                    "clip_id": clip_id,
                    "case_id": f"pusht-e{eid}-t{t}",
                    "episode_id": eid,
                    "t": t,
                    "source_split": "validation",
                    "training_seed": train_seed,
                    "decoder_seed": seed,
                    "context_times": idx,
                    "checkpoint_stage": stage,
                    "checkpoint_hash": model.checkpoint_hash,
                    "decoder_hash": file_hash(directory / "rgb_decoder.npz"),
                    "native_commands": ep.actions[t : t + n],
                    "future_reference_pose": ep.obs[t + 1 : t + n + 1],
                    "real_frame_pose": real_poses,
                    "predicted_pose": pred["native"],
                    "real_frame_readout_errors": real_pose_err,
                    "predicted_readout_errors": pred_pose_err,
                    "real_frame_RGB_MSE": re,
                    "predicted_RGB_MSE": pe,
                    "predicted_latents": pred["latent"],
                    "real_frame_latents": actual,
                    "native_rate_Hz": 10,
                }
                row_path = write_json(directory / (clip_id + ".json"), record)
                clips.append(
                    {
                        "id": clip_id,
                        "mp4": str(mp4.relative_to(out)),
                        "gif": str(mp4.with_suffix(".gif").relative_to(out)),
                        "record": str(row_path.relative_to(out)),
                        "stage": stage,
                        "case_id": record["case_id"],
                    }
                )
    return write_json(out / "gallery.json", {"clips": clips, **lineage(ds)})


def render_manifest(plan_path):
    from html import escape
    from rechunk.runner import Run
    from rechunk.data import Dataset

    run = Run(plan_path)
    if run.final:
        raise ValueError("visual review draws prespecified development examples")
    jobs = [
        j
        for j in run.jobs.values()
        if j["kind"] == "wm" and j["settings"]["family"] in ("lewm", "dino")
    ]
    for job in jobs:
        prefix = job["id"].rsplit("/", 1)[0]
        family = job["settings"]["family"]
        selected = run.output(job["id"], "model")
        conf = read(selected.parent / "training.json")["config"]
        early = selected.parent / "step_1.pt"
        middle = selected.parent / f"step_{max(1, conf['steps'] // 2)}.pt"
        key = prefix + "/recorded-" + family
        cases = read(run.output(key, "scores").parent / family / "forecast_cases.json")
        # Choose fixed distinct motion phases in original case order before
        # inspecting any forecast quality. Same cases for all checkpoints.
        chosen = []
        for item in cases:
            if item["phase"] not in {x["phase"] for x in chosen} and len(item["truth"]) >= 10:
                chosen.append(item)
            if len(chosen) == 3:
                break
        directory = run.root / "reports" / run.run_id / prefix / "visual_review"
        ds = Dataset.open(run.root, job["task"], run.c.get("train_limit"))
        idx = visual_review(
            ds,
            {"early": early, "intermediate": middle, "selected": selected},
            chosen,
            directory / family,
            horizon=16,
            decoder_frames=512,
        )
        clips = read(idx)["clips"]
        sections = []
        for clip in clips:
            ref = lambda field: escape(f"{family}/{clip[field]}", quote=True)
            sections.append(
                f'<section><h2>{escape(clip["id"])}</h2><video controls preload="none" poster="{ref("gif")}" src="{ref("mp4")}"></video>'
                f'<p><a href="{ref("record")}">Numerical record</a> · <a href="{ref("gif")}">GIF preview</a></p></section>'
            )
        page = directory / "index.html"
        page.write_text(
            '<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">'
            "<title>Push-T visual forecasts</title><style>body{font:16px system-ui;color:#172d3a;max-width:1000px;margin:2rem auto;padding:0 1rem}"
            "video{width:100%;height:auto}section{border-top:1px solid #bbc8cd}a{color:#135b83}</style>"
            "<h1>Push-T visual forecasts</h1><p>Recorded images, held-out real-feature RGB reconstructions and recursive forecasts at "
            "the same native timestamps. Pixel decoders fit 512 original training frames. The first eligible example in each of three "
            "distinct validation phases is shared across initialization, mid-training and validation-selected checkpoints.</p>"
            + "".join(sections)
            + "</html>"
        )
        print(page, flush=True)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=1)
    options = parser.parse_args()
    torch.set_num_threads(options.threads)
    render_manifest(options.plan)
