"""Visualize a saved Push-T continuation in task space and replay its final commands."""

import argparse
import os
from html import escape
from pathlib import Path
from urllib.parse import quote

from rechunk.artifacts import file_hash, read, write_json

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "artifacts/single_trajectory"
DEFAULT_RUN = BASE / "ivp_diagnostics/episode006_point3_repeat"
NAMES = {"local": "Kinematic world model", "dino": "Frozen DINO-WM"}


def source_link(path, out):
    return quote(os.path.relpath(path, out))


def image_link(path, alt):
    return f'<a href="{path}"><img loading="lazy" src="{path}" alt="{escape(alt)}"></a>'


def video_player(path, poster=None):
    cover = f' poster="{poster}"' if poster else ""
    webm = Path(path).with_suffix(".webm").name
    return (
        f'<video controls playsinline preload="metadata"{cover}>'
        f'<source src="{webm}" type="video/webm"><source src="{path}" type="video/mp4"></video>'
        f'<a class="direct" href="{path}">Open MP4</a>'
    )


def browser_versions(out, media):
    """Keep the original MP4 and also supply VP9 for browsers without H.264."""
    from rechunk.visualization.media import write_browser_webm

    index = out / "media_index.json"
    previous = read(index)["media"] if index.exists() else {}
    generated = []
    for path in (out / f for f in media if f.endswith(".mp4")):
        webm = path.with_suffix(".webm")
        generated.append(webm.name)
        if (
            previous.get(path.name) == file_hash(path)
            and webm.is_file()
            and previous.get(webm.name) == file_hash(webm)
        ):
            continue
        write_browser_webm(path)
    return generated


def gallery(run_dir, out):
    inputs = [run_dir / name for name in ("run.json", "physical_audit.json")]
    run, audit = (read(p) for p in inputs)
    times = (
        ("episode", "episode_id"),
        ("t", "anchor"),
        ("K", "k"),
        ("B", "b"),
        ("H", "horizon"),
        ("canonical_original", "reset_seed"),
    )
    if any(run[key] != audit[counterpart] for key, counterpart in times):
        raise ValueError(
            "The continuation and physical replay describe different cases."
        )
    hashes = {p.name: file_hash(p) for p in inputs}
    for report in ("rollouts.json", "model_forecasts.json", "integration.json"):
        receipt = read(out / report)
        if (receipt["run_sha256"], receipt["physical_audit_sha256"]) != (
            hashes["run.json"],
            hashes["physical_audit.json"],
        ):
            raise ValueError(f"{report} was generated from different input files.")
    rollouts = read(out / "rollouts.json")["models"]

    models = run["model_names"]
    cards = {"integration": [], "rollout": [], "forecast": []}
    media = []
    statuses = {}
    for model in models:
        name = NAMES[model]
        data = run["models"][model]
        trace = data["solver"]["trace"]
        nodes = [r for r in trace if r["accepted"]]
        success = data["status"] == "success"
        last = float(nodes[-1]["s"]) if nodes else None
        if success != (data.get("target") is not None) or (success and last != 1):
            raise ValueError(f"{name} has an inconsistent saved target or trace")
        statuses[model] = {"status": data["status"], "last_accepted_s": last}
        if nodes:
            start = (
                f"<h3>{name}</h3><p>{len(nodes) - 1} accepted advances · "
                f"{sum(not r['accepted'] for r in trace)} rejected trials · "
                f"last accepted <i>s</i> = {last:.6g}</p>"
            )
            still, video = f"integration_{model}.png", f"integration_{model}.mp4"
            media.extend((still, video))
            cards["integration"].append(
                start
                + image_link(still, f"Integration of {name} in the arena")
                + video_player(video)
            )
            figure = f"model_{model}_plane.png"
            media.append(figure)
            forecast = start + image_link(
                figure, f"World-model predictions along the integration for {name}"
            )
            if success:
                prediction_video = f"model_{model}_forecast.mp4"
                media.append(prediction_video)
                forecast += video_player(prediction_video)
            cards["forecast"].append(forecast)
        else:
            for section in ("integration", "forecast"):
                cards[section].append(
                    f"<h3>{name}</h3><p>No accepted integration node.</p>"
                )
        physical = rollouts[model]
        if success and physical["video"]:
            poster, video = physical["still"], physical["video"]
            media.append(video)
            if poster:
                media.append(poster)
            content = video_player(video, poster)
            if poster:
                content += f' · <a href="{poster}">Open rejoin frame</a>'
            if physical["status"] == "rendered_truncated":
                content += f"<p>The corrected branch terminated at physical step {physical['corrected_last_frame']}.</p>"
        elif success:
            content = (
                "<p>The simulator terminated before executing a corrective command.</p>"
            )
        else:
            content = (
                f"<p>{escape(data['status'])}. The solver returned no final chunk.</p>"
            )
        cards["rollout"].append(f"<h3>{name}</h3>{content}")

    command_figure = ""
    if any(v["last_accepted_s"] is not None for v in statuses.values()):
        media.append("command_paths.png")
        command_figure = (
            "<section><h2>Where each command moves as the prefix changes</h2>"
            "<p>Each corrective command is an absolute pusher target in the arena. "
            "The small plots follow the target’s displacement from its expert value, in pixels.</p>"
            + image_link(
                "command_paths.png",
                "Paths of the individual corrective commands in arena coordinates",
            )
            + "</section>"
        )
    for f in media:
        if not (out / f).is_file() or not (out / f).stat().st_size:
            raise FileNotFoundError(
                f"Missing media {out / f}. Render this run before building its gallery."
            )
    media.extend(browser_versions(out, media))

    def section(key, title, caption):
        items = "".join(f"<article>{card}</article>" for card in cards[key])
        return f'<section><h2>{title}</h2><p>{caption}</p><div class="grid">{items}</div></section>'

    rows = []
    for model in ("unchanged", *models):
        comparison = audit["comparisons"].get(model, {})
        r = comparison.get("rejoin")
        cells = (
            f"<td>{r['block_px']:.3f}</td><td>{r['angle_deg']:.3f}</td>"
            if r
            else '<td colspan="2">Unavailable</td>'
        )
        name = NAMES.get(model, "Edited prefix + unchanged commands")
        rows.append(f"<tr><th scope='row'>{name}</th>{cells}</tr>")
    k, b, horizon = (run[n] for n in ("K", "B", "H"))
    x, y = run["offset_xy"]
    run_url, audit_url = (source_link(p, out) for p in inputs)
    links = f'<a href="{run_url}">Solver trace</a> · <a href="{audit_url}">Physical replay data</a>'
    if (run_dir / "targets.csv").is_file():
        links += f' · <a href="{source_link(run_dir / "targets.csv", out)}">Native target coordinates (CSV)</a>'
    body = (
        f"<h1>Push-T corrective targets</h1><p>Episode {run['episode']:03d} · prefix edit "
        f"({x:+g}, {y:+g}) px per command · K = {k}, B = {b}, H = {horizon}</p>"
        + command_figure
        + section(
            "integration",
            "How the solution changes with s",
            "Each accepted value of <i>s</i> supplies a prefix and a corrective action chunk. "
            "The movie advances by accepted nodes. Each frame summarizes a physical replay from the same reset. "
            "At <i>s</i> = 0 the prefix is the expert’s. At <i>s</i> = 1 the full edit is applied.",
        )
        + section(
            "rollout",
            "Execute the final chunk in the simulator",
            f"Step 0 starts the prefix. At step {k} the pusher starts the {b} corrective commands. "
            f"Step {k + b} is the rejoin, before the next expert command. "
            f"The replay continues through step {k + horizon}.",
        )
        + "<h3>Physical T error against the expert at rejoin</h3>"
        "<table><thead><tr><th>Commands</th><th>Position (px)</th><th>Angle (°)</th></tr></thead><tbody>"
        + "".join(rows)
        + "</tbody></table>"
        + section(
            "forecast",
            "What the world model predicted",
            "Each solver holds its own predicted expert endpoint fixed. These panels show the model’s "
            "predictions for saved chunks. DINO-WM shows a decoded frame every five native commands "
            "with the pusher tracked by its analytic controller."
            if "dino" in models
            else "The kinematic model predicts a pose after each native command. Its solver holds its own "
            "predicted expert endpoint fixed.",
        )
        + f"<footer>{links}</footer>"
    )
    style = """
:root {color-scheme:light; font:16px/1.5 system-ui,sans-serif; color:#172d39; background:#fff}
body {margin:2rem auto; max-width:1420px; padding:0 clamp(16px,3vw,48px)}
h1,h2,h3 {line-height:1.2}
section,footer {margin-top:2rem; border-top:1px solid #bec9cd; padding-top:.7rem}
.grid {display:grid; grid-template-columns:repeat(auto-fit,minmax(min(520px,100%),1fr)); gap:1.5rem}
article {min-width:0} article h3 {margin-bottom:.4rem} article p {margin-top:.4rem}
img,video {display:block; width:100%; height:auto; margin:0 0 .65rem}
a {color:#185774} table {border-collapse:collapse; font-variant-numeric:tabular-nums}
th,td {padding:.4rem 1rem .4rem 0; text-align:left; border-bottom:1px solid #d5dfe2}
footer {margin-bottom:2rem}
"""
    html = (
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        f"<title>Push-T IVP · episode {run['episode']:03d}</title><style>{style}</style></head>"
        f"<body>{body}</body></html>"
    )
    (out / "index.html").write_text(html, encoding="utf-8")
    write_json(
        out / "media_index.json",
        {
            "inputs_sha256": hashes,
            "models": statuses,
            "media": {f: file_hash(out / f) for f in media},
        },
    )
    return out / "index.html"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=DEFAULT_RUN,
        help="Directory containing run.json and physical_audit.json",
    )
    parser.add_argument(
        "--out", type=Path, help="Default: task_space inside the input run"
    )
    parser.add_argument(
        "--base",
        type=Path,
        default=BASE,
        help="Single-trajectory artifact root containing frozen models and episode data",
    )
    parser.add_argument(
        "--device",
        choices=("cpu", "cuda"),
        help="DINO-WM forecast device; defaults to CUDA when available",
    )
    parser.add_argument(
        "--gallery-only",
        action="store_true",
        help="Rebuild the gallery from previously rendered media",
    )
    args = parser.parse_args()
    run_dir = args.run_dir.resolve()
    out = args.out.resolve() if args.out else run_dir / "task_space"
    out.mkdir(exist_ok=True, parents=True)
    if not args.gallery_only:
        os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
        os.environ.setdefault("MPLBACKEND", "Agg")
        import torch

        from rechunk.single_trajectory.ivp_command_figure import render_command_figure
        from rechunk.single_trajectory.ivp_integration_media import render_integration
        from rechunk.single_trajectory.ivp_model_media import render_model_media
        from rechunk.single_trajectory.ivp_rollout_media import render_rollouts

        print("Plotting corrective command paths ...", flush=True)
        render_command_figure(run_dir, out)
        print("Replaying accepted integration nodes in Push-T ...", flush=True)
        render_integration(run_dir, out)
        print("Rendering final simulator rollouts ...", flush=True)
        render_rollouts(run_dir, out)
        print("Rendering frozen-model predictions ...", flush=True)
        render_model_media(
            run_dir,
            out,
            base=args.base.resolve(),
            device=args.device or ("cuda" if torch.cuda.is_available() else "cpu"),
        )
    print(gallery(run_dir, out), flush=True)


if __name__ == "__main__":
    main()
