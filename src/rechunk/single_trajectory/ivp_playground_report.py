"""Write a self-contained HTML index of the physical evidence for a Push-T IVP."""

import math
import os
from html import escape
from pathlib import Path
from urllib.parse import quote

from rechunk.artifacts import file_hash, read
from rechunk.visualization.media import write_browser_webm

_MODEL_NAMES = {"local": "Kinematic world model", "dino": "Frozen DINO-WM"}

_STYLE = """
:root { color-scheme: light; font: 16px/1.5 system-ui,sans-serif; color: #172f39; }
body { margin: 2rem auto; padding: 0 1rem; max-width: 860px; }
h1,h2,h3 { line-height: 1.2; } h2 { margin-top: 2rem; }
a { color: #075784; } nav a { display: inline-block; margin: .15rem 1rem .15rem 0; }
th,td { padding: .45rem .8rem .45rem 0; text-align: left; border-bottom: 1px solid #d6dcdd; }
table { border-collapse: collapse; font-variant-numeric: tabular-nums; } .scroll {overflow-x: auto;}
section,footer { margin-top: 2rem; border-top: 1px solid #d6dcdd; }
img { display: block; width: 100%; height: auto; margin: .6rem 0; }
details { padding: .4rem 0; } summary { cursor: pointer; color: #075784; }
video { display: block; width: 100%; margin-top: .5rem; }
.params { color: #435c65; } footer { padding-top: 1rem; }
"""


def _link(path, media_dir, label):
    if not path.is_file() or path.stat().st_size == 0:
        raise FileNotFoundError(f"Missing IVP result: {path}")
    href = quote(os.path.relpath(path, media_dir), safe="/")
    return f'<a href="{href}">{escape(label)}</a>'


def _receipt(path, sources):
    report = read(path)
    if report["source_sha256"] != sources:
        raise ValueError(f"{path.name} was generated from a different solve or replay")
    return report


def _expected_file(media_dir, value, filename):
    if value != filename:
        raise ValueError(f"Expected media file {filename}, got {value!r}")
    return media_dir / filename


def _player(mp4, title):
    direct = _link(mp4, mp4.parent, "Open original MP4")
    webm = write_browser_webm(mp4)
    return (
        f"<details><summary>{escape(title)}</summary>"
        f'<video controls playsinline preload="metadata" aria-label="{escape(title)}">'
        f'<source src="{quote(webm.name)}" type="video/webm">'
        f'<source src="{quote(mp4.name)}" type="video/mp4"></video>{direct}</details>'
    )


def _stop_reason(solver):
    status = solver["status"]
    if status == "continuation_step_limit":
        return "The integration used its entire accepted-step budget."
    if status == "incompatible_direction":
        return "The available control directions could not cancel the endpoint change to the required tolerance."
    if status != "inadmissible":
        return ""
    details = solver.get("last_trial", {}).get("details", solver)
    explanations = {
        "prefix_min": "A prefix target fell below 0 px.",
        "prefix_max": "A prefix target exceeded 512 px.",
        "control_min": "A corrective target fell below 0 px.",
        "control_max": "A corrective target exceeded 512 px.",
        "visible_area": "The predicted T had too little visible area.",
        "axis_gap": "The predicted silhouette did not have a sufficiently distinct principal axis.",
        "axis_chart": "The predicted T orientation left the valid angle interval.",
        "edit_budget": "A trial corrective command exceeded its allowed displacement from the expert command.",
    }
    edit_margin = details.get("margins", {}).get("edit_budget")
    if edit_margin is not None and math.isfinite(edit_margin) and edit_margin < 0:
        explanations["edit_budget"] = (
            f"A trial corrective command exceeded its allowed displacement from the expert "
            f"command by {-edit_margin:.4g} px."
        )
    return " ".join(
        explanations.get(key, f"The trial violated the {escape(key)} constraint.")
        for key in details.get("failed", [])
    )


def _model_section(name, result, k, reports, media_dir):
    physical, integration = reports
    solver = result["solver"]
    success = solver["success"]
    trace = solver["trace"]
    accepted = [node for node in trace if node["accepted"]]
    final_s = accepted[-1]["s"] if accepted else None
    status = result["status"]
    if (
        status != physical["status"]
        or status != integration["solver_status"]
        or name != integration["model"]
        or success != (result["target"] is not None)
        or success != (physical["physical_branches"].get("corrected") == name)
        or (success and final_s != 1)
        or integration["accepted_nodes"] != len(accepted)
        or integration["rejected_trials"] != len(trace) - len(accepted)
    ):
        raise ValueError(f"Inconsistent solver or renderer records for {name}")

    status_label = "Reached s = 1" if success else f"Solve ended with {escape(status)}"
    position = (
        f"Last accepted <i>s</i> = {final_s:.6g}." if accepted else "No accepted nodes."
    )
    description = (
        f"{status_label}. {max(0, len(accepted) - 1)} accepted advances "
        f"(budget {solver['settings']['max_steps']}), "
        f"{len(trace) - len(accepted)} rejected trials (budget {solver['settings']['max_rejected']}). {position}"
    )
    elapsed = solver["work"]["wall_seconds"]
    seconds = solver["settings"].get("max_wall_seconds")
    description += f" Solver time {elapsed:.2f} s" + (
        f" (budget {seconds:g} s)." if seconds is not None else "."
    )
    description += (
        f" Euler–Heun command tolerance {solver['settings']['integration_atol']:g} px. "
        f"Model endpoint tolerance {solver['endpoint_tolerance']:g}."
    )
    if success:
        description += f" At s = 1 the largest absolute model endpoint error was {solver['residual_inf']:.4g}."
    figure = _expected_file(
        media_dir, physical["figure"], f"physical_overlay_{name}.png"
    )
    movie = _expected_file(media_dir, physical["video"], f"physical_overlay_{name}.mp4")
    if success:
        replay_title = (
            "Watch physical rollout of U(1)"
            if physical["last_relative_step"] > k
            else "Watch physical replay through termination"
        )
        still_title = "Open simulator figure"
    else:
        replay_title = "Watch edited prefix and unchanged continuation"
        still_title = "Open baseline simulator figure"
        description += (
            f" {_stop_reason(solver)} The solver returned no final corrective chunk."
        )
    players = [_player(movie, replay_title)]
    if integration["video"] is not None:
        path = _expected_file(
            media_dir, integration["video"], f"rejoin_over_s_{name}.mp4"
        )
        if file_hash(path) != integration["video_sha256"]:
            raise ValueError(f"Integration video hash differs from {path.name} receipt")
        title = (
            "Watch integration up to s = 1"
            if success
            else "Watch saved integration nodes"
        )
        players.append(_player(path, title))
    return (
        f"<section><h2>{_MODEL_NAMES[name]}</h2><p>{description}</p>"
        f"{''.join(players)}{_link(figure, media_dir, still_title)}"
        f'<a href="{figure.name}"><img src="{figure.name}" alt="Expert and edited simulator poses '
        f'for {_MODEL_NAMES[name]}" loading="lazy"></a></section>'
    )


def write_report(run_dir, media_dir) -> Path:
    """Save media_dir/index.html and return its absolute path."""
    run_dir, media_dir = Path(run_dir).resolve(), Path(media_dir).resolve()
    sources = {f: file_hash(run_dir / f) for f in ("run.json", "physical_audit.json")}
    run, audit = (read(run_dir / name) for name in sources)
    models = run["model_names"]
    common_keys = (
        ("episode", "episode_id"),
        ("t", "anchor"),
        ("K", "k"),
        ("B", "b"),
        ("H", "horizon"),
        ("canonical_original", "reset_seed"),
    )
    if any(run[key] != audit[other] for key, other in common_keys) or set(
        models
    ) != set(run["models"]):
        raise ValueError("Solver and simulator inputs are incomplete or inconsistent")

    k, b, horizon = (run[n] for n in ("K", "B", "H"))
    x, y = run["offset_xy"]
    query = audit["comparisons"]["unchanged"]["query"]
    text = (
        f"After {k} edited commands, the pusher was <strong>{query['pusher_px']:.2f} px</strong> "
        "from the expert in the simulator."
        if query is not None
        else "The physical comparison ended before all prefix commands were executed."
    )
    sections = []
    for name in models:
        reports = [
            _receipt(media_dir / f"{stem}_{name}.json", sources)
            for stem in ("physical_overlay", "rejoin_over_s")
        ]
        sections.append(
            _model_section(name, run["models"][name], k, reports, media_dir)
        )

    rows = []
    for name in ("unchanged", *models):
        if name != "unchanged" and not run["models"][name]["solver"]["success"]:
            continue
        row = audit["comparisons"][name]["rejoin"]
        cells = (
            f"<td>{row['block_px']:.2f} px</td><td>{row['angle_deg']:.2f}°</td>"
            if row
            else '<td colspan="2">Replay ended before rejoin</td>'
        )
        label = (
            "Edited prefix + original commands"
            if name == "unchanged"
            else _MODEL_NAMES[name] + " correction"
        )
        rows.append(f"<tr><th scope='row'>{label}</th>{cells}</tr>")
    links = [
        _link(run_dir / "targets.csv", media_dir, "Command coordinates (CSV)"),
        _link(run_dir / "run.json", media_dir, "Solver trace"),
        _link(run_dir / "physical_audit.json", media_dir, "Simulator data"),
    ]
    if (
        any(
            any(node["accepted"] for node in run["models"][m]["solver"]["trace"])
            for m in models
        )
        and (media_dir / "command_paths.png").is_file()
    ):
        links.insert(
            0,
            _link(
                media_dir / "command_paths.png",
                media_dir,
                "Corrective command paths",
            ),
        )
    episode = run["episode"]
    html = (
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        f"<title>Push-T corrective targets · episode {episode:03d}</title><style>{_STYLE}</style></head>"
        f"<body><main><h1>Push-T corrective targets</h1><p>Episode {episode:03d}, "
        f"archive step {run['t']}. Each prefix target was shifted by "
        f"({x:+g}, {y:+g}) px, a distance of {math.hypot(x, y):.2f} px.</p><p>{text}</p>"
        f'<p class="params">Prefix K = {k} · corrective commands B = {b} · '
        f"continuation H = {horizon} · "
        f"maximum change per corrective command {run['max_command_edit_px']:g} px · "
        f"{escape(run['endpoint_kind'])} endpoint</p>"
        f"<h2>Physical T error at rejoin</h2><p>Step 0 starts the prefix. "
        f"Step {k + b} is the planned rejoin, after the {b} corrective commands. "
        "The comparison uses the expert simulator pose at the same step.</p>"
        '<div class="scroll"><table><thead><tr><th>Commands</th><th>T position error</th>'
        f"<th>T angle error</th></tr></thead><tbody>{''.join(rows)}</tbody></table></div>"
        f"{''.join(sections)}</main><footer><nav>{' '.join(links)}</nav></footer></body></html>"
    )
    index = media_dir / "index.html"
    index.write_text(html, encoding="utf-8")
    return index
