"""Physical Push-T branches along a saved endpoint-continuation path."""

from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Polygon
from matplotlib.ticker import MaxNLocator
from PIL import Image

from rechunk.artifacts import file_hash, read, write_json
from rechunk.visualization.media import movie

from .ivp_diagnostic_audit import _replay, _same_prefix
from .wm_evaluation import COMPONENTS, native_errors

EXPERT, CORRECTED, UNCHANGED, COMMAND = "#435465", "#007d76", "#c16a2a", "#7848a1"
MODEL_LABELS = {"local": "Kinematic world model", "dino": "DINO-WM"}
OUTLINE = np.array(
    [
        [-60, 0],
        [60, 0],
        [60, 30],
        [15, 30],
        [15, 120],
        [-15, 120],
        [-15, 30],
        [-60, 30],
    ]
)


def _polygon(pose):
    theta = pose[4]
    co, si = np.cos(theta), np.sin(theta)
    return OUTLINE @ np.array([[co, si], [-si, co]]) + pose[2:4]


def _match_audit(branch, saved):
    if (branch["last_tick"], branch["termination"]) != (
        saved["last_tick"],
        saved["termination"],
    ):
        raise ValueError(
            "Native replay termination differs from the saved physical audit"
        )
    _same_prefix(branch, saved, branch["last_tick"])


def _node_replays(run, audit, model, reference, baselines):
    """Use the accepted controls as recorded, with a new seed reset per branch."""
    result = run["models"][model]
    solver = result["solver"]
    a, q, b = run["t"], run["q"], run["B"]
    expert_prefix, applied = map(
        np.asarray, (run["expert_prefix"], run["applied_prefix"])
    )
    continuation = np.asarray(run["expert_continuation"])
    prehistory = np.asarray(audit["branches"]["expert"]["actions"])[:a]
    if len(prehistory) != a:
        raise ValueError("Expert replay terminated before the prefix start")
    nodes = []
    for row in solver["trace"]:
        if not row["accepted"]:
            continue
        s, u = row["s"], np.asarray(row["U"])
        prefix = np.asarray(row["h"]).reshape(run["K"], 2)
        if not (0 <= s <= 1 and (s > nodes[-1]["s"] if nodes else s == 0)):
            raise ValueError("Accepted continuation nodes must increase from zero")
        np.testing.assert_allclose(
            prefix, expert_prefix + s * (applied - expert_prefix), atol=1e-10, rtol=0
        )
        if u.shape != (b, 2):
            raise ValueError("Accepted corrective chunk has incompatible dimensions")
        commands = np.concatenate((prehistory, prefix, u, continuation[b:]))
        if not np.isfinite(commands).all() or np.any((commands < 0) | (commands > 512)):
            raise ValueError("Invalid native controls in the saved IVP node")
        seed = int(audit["reset_seed"])
        key = prefix.tobytes()
        if key not in baselines:
            baselines[key] = _replay(
                seed, np.concatenate((prehistory, prefix, continuation)), set()
            )
        baseline = baselines[key]
        branch = _replay(seed, commands, set())
        _same_prefix(branch, reference, a)
        _same_prefix(branch, baseline, q)
        if s == 0:
            np.testing.assert_array_equal(u, continuation[:b])
            _match_audit(branch, reference)
        if s == 1 and solver["success"]:
            np.testing.assert_array_equal(u, result["corrective_actions"])
            _match_audit(branch, audit["branches"][model])
            _match_audit(baseline, audit["branches"]["unchanged"])
        nodes.append(
            {
                "s": s,
                "U": u,
                "corrected": branch,
                "unchanged": baseline,
                "model_residual": row["residual_inf"],
            }
        )
    if solver["success"] and (not nodes or nodes[-1]["s"] != 1):
        raise ValueError("Successful IVP solve has no accepted final node")
    return nodes


def _errors(reference, branch, anchor):
    n = min(reference["last_tick"], branch["last_tick"]) + 1
    return native_errors(
        np.asarray(branch["obs"])[anchor:n], np.asarray(reference["obs"])[anchor:n]
    )


def _geometry(run, reference, nodes):
    """Keep both graph scales fixed across the movie, using only native units."""
    a, rejoin = run["t"], run["q"] + run["B"]
    points = []
    peak = 0.0
    for node in nodes:
        points.append(node["U"])
        for branch in [reference, node["corrected"]]:
            poses = np.asarray(branch["obs"])[a : rejoin + 1]
            if len(poses):
                points.extend([poses[:, :2], poses[:, 2:4]])
                if branch["last_tick"] >= rejoin:
                    pose = poses[-1]
                    points.extend([_polygon(pose), [pose[:2] - 15, pose[:2] + 15]])
        for label in ["corrected", "unchanged"]:
            errors = _errors(reference, node[label], a)
            peak = max(peak, np.max(errors[:, 1], initial=0))
    points = np.concatenate(points)
    lo, hi = points.min(axis=0), points.max(axis=0)
    center = (hi + lo) / 2
    radius = max(hi - lo) * 0.55 + 7
    return (center - radius, center + radius), max(1e-3, 1.12 * peak)


def _arena(ax, run, reference, node, bounds):
    a, q, b = run["t"], run["q"], run["B"]
    for branch, color, line, width, z in [
        (reference, EXPERT, "--", 1, 5),
        (node["corrected"], CORRECTED, "-", 2.8, 3),
    ]:
        poses = np.asarray(branch["obs"])[a : q + b + 1]
        if len(poses):
            for coords in [poses[:, :2], poses[:, 2:4]]:
                ax.plot(*coords.T, color=color, ls=line, lw=width, zorder=z)
            if branch["last_tick"] >= q + b:
                pose = poses[-1]
                ax.add_patch(
                    Polygon(
                        _polygon(pose),
                        fill=False,
                        lw=width,
                        ls=line,
                        edgecolor=color,
                        zorder=z,
                    )
                )
                ax.add_patch(
                    Circle(
                        pose[:2],
                        15,
                        fill=False,
                        lw=width,
                        ls=line,
                        edgecolor=color,
                        zorder=z,
                    )
                )
                ax.scatter(*pose[2:4], s=10, marker="D", color=color, zorder=z)
    ax.plot(*node["U"].T, color=COMMAND, lw=0.8, alpha=0.7, zorder=6)
    ax.scatter(*node["U"].T, color=COMMAND, marker="x", s=18, linewidth=1.1, zorder=7)
    lo, hi = bounds
    ax.set(
        aspect="equal",
        xlim=(lo[0], hi[0]),
        ylim=(hi[1], lo[1]),
        xlabel="Arena x (px)",
        ylabel="Arena y (px)",
    )
    ax.xaxis.set_major_locator(MaxNLocator(5))
    ax.yaxis.set_major_locator(MaxNLocator(5))


def _position_plot(ax, run, reference, node, peak):
    k, b, h = run["K"], run["B"], run["H"]
    ax.axvspan(k, k + b, color="#e5eeed", zorder=-1)
    ax.axvline(k + b, color="#829599", lw=1)
    angles = {}
    for branch_name, color, ls in [
        ("unchanged", UNCHANGED, "--"),
        ("corrected", CORRECTED, "-"),
    ]:
        errors = _errors(reference, node[branch_name], run["t"])
        ax.plot(np.arange(len(errors)), errors[:, 1], ls=ls, color=color, lw=1.9)
        angles[branch_name] = (
            f"{errors[k + b, 2]:.3g}°" if k + b < len(errors) else "unavailable"
        )
        if k + b < len(errors):
            ax.scatter(
                k + b,
                errors[k + b, 1],
                s=25,
                color=color,
                zorder=5,
                edgecolors="white",
                linewidths=0.6,
            )
    ax.set(
        xlim=(0, k + h),
        ylim=(-0.025 * peak, peak),
        ylabel="T position error (px)",
        xlabel="Simulator step from prefix start",
    )
    ax.set_title(
        f"Rejoin angle error    {angles['corrected']} IVP  /  {angles['unchanged']} unchanged",
        fontsize=9,
        loc="left",
    )
    ax.set_xticks(np.unique([0, k, k + b, k + h]))
    ax.yaxis.set_major_locator(MaxNLocator(4, min_n_ticks=3))
    ax.grid(axis="y", color="#ccd5d7", linewidth=0.6)
    ax.spines[["top", "right"]].set_visible(False)


def _heading(fig, run, model, solver, n):
    count_text = f"{n - 1} accepted advances"
    if not solver["success"]:
        count_text += f"  ·  Partial integration ({solver['status'].replace('_', ' ')})"
    fig.suptitle(
        f"{MODEL_LABELS.get(model, model)}   ·   Push-T continuation",
        x=0.075,
        y=0.979,
        fontsize=17,
        weight="bold",
        color="#193441",
        ha="left",
    )
    fig.text(
        0.075,
        0.916,
        f"Episode {run['episode']:03d}   ·   Prefix edit ({run['offset_xy'][0]:g}, {run['offset_xy'][1]:g}) px"
        f"   ·   {count_text}",
        fontsize=10,
        color=EXPERT,
    )


def _legend(fig, x, y):
    handles = [
        Line2D([], [], lw=2.5, color=CORRECTED, label="IVP correction"),
        Line2D([], [], lw=1.4, ls="--", color=EXPERT, label="Expert"),
        Line2D([], [], marker="x", lw=0.8, color=COMMAND, label="Corrective targets"),
        Line2D(
            [],
            [],
            lw=1.8,
            ls="--",
            color=UNCHANGED,
            label="Same prefix + expert commands",
        ),
    ]
    fig.legend(
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(x, y),
        ncol=4,
        frameon=False,
        handlelength=2,
        fontsize=9,
        borderaxespad=0,
        columnspacing=1.5,
    )


def _render_static(path, run, model, solver, reference, nodes, bounds, peak):
    levels = np.array([node["s"] for node in nodes])
    ids = np.unique([0, np.argmin(np.abs(levels - levels[-1] / 2)), len(nodes) - 1])
    fig = Figure(figsize=(max(11, len(ids) * 4.2), 8.9))
    axes = fig.subplots(
        2, len(ids), squeeze=False, gridspec_kw={"height_ratios": [1.65, 1]}
    )
    fig.subplots_adjust(
        left=0.075, right=0.975, top=0.795, bottom=0.16, wspace=0.37, hspace=0.37
    )
    _heading(fig, run, model, solver, len(nodes))
    _legend(fig, 0.075, 0.884)
    for col, idx in enumerate(ids):
        node = nodes[idx]
        arena, error = axes[:, col]
        _arena(arena, run, reference, node, bounds)
        _position_plot(error, run, reference, node, peak)
        arena.set_title(
            f"Node {idx}    s = {node['s']:.4g}", fontsize=12, weight="bold", loc="left"
        )
    k, b = run["K"], run["B"]
    fig.text(
        0.075,
        0.066,
        f"Upper panels trace the pusher and T body origin from step 0 to {k + b}. Outlines give the physical poses at rejoin (step {k + b}).",
        color=EXPERT,
        fontsize=10,
    )
    fig.text(
        0.075,
        0.036,
        f"Lower panels compare the T body origin to the expert at each step. Shading covers the {b} corrected commands after prefix step {k}.",
        color=EXPERT,
        fontsize=10,
    )
    fig.savefig(path, dpi=145)


def _frames(run, model, solver, reference, nodes, bounds, peak, holds):
    fig = Figure(figsize=(11.2, 6), dpi=110)
    canvas = FigureCanvasAgg(fig)
    (arena, error) = fig.subplots(1, 2)
    fig.subplots_adjust(left=0.075, right=0.965, top=0.725, bottom=0.237, wspace=0.35)
    _heading(fig, run, model, solver, len(nodes))
    _legend(fig, 0.075, 0.871)
    k, b = run["K"], run["B"]
    fig.text(
        0.075,
        0.104,
        f"Each frame replays a full trajectory from reset. The outlines show the T and pusher at step {k + b}; crosses mark the {b} command targets.",
        fontsize=10,
        color=EXPERT,
    )
    fig.text(
        0.075,
        0.058,
        f"Movie time advances the integration parameter s. The graph shows physical time at 10 Hz; the shaded interval covers commands {k}–{k + b - 1}.",
        fontsize=10,
        color=EXPERT,
    )
    for index, (node, hold) in enumerate(zip(nodes, holds, strict=True)):
        arena.clear()
        error.clear()
        _arena(arena, run, reference, node, bounds)
        _position_plot(error, run, reference, node, peak)
        arena.set_title(
            f"Node {index}/{len(nodes) - 1}   ·   s = {node['s']:.5g}",
            color="#193441",
            weight="bold",
            loc="left",
        )
        canvas.draw()
        image = Image.fromarray(np.asarray(canvas.buffer_rgba())[:, :, :3].copy())
        for _ in range(hold):
            yield image


def render_integration(run_dir, out_dir):
    """Render one figure and movie per model on its own accepted solver mesh."""
    run_dir, out_dir = Path(run_dir), Path(out_dir)
    run = read(run_dir / "run.json")
    audit = read(run_dir / "physical_audit.json")
    if (
        run["episode"],
        run["canonical_original"],
        run["t"],
        run["K"],
        run["B"],
        run["H"],
    ) != (
        audit["episode_id"],
        audit["reset_seed"],
        audit["anchor"],
        audit["k"],
        audit["b"],
        audit["horizon"],
    ) or run["q"] != run["t"] + run["K"]:
        raise ValueError(
            "Saved solver trace and physics audit clocks or reset IDs disagree"
        )
    reference = audit["branches"]["expert"]
    out_dir.mkdir(parents=True, exist_ok=True)
    baselines, reports = {}, {}
    for model, result in run["models"].items():
        solver = result["solver"]
        nodes = _node_replays(run, audit, model, reference, baselines)
        report = {
            "status": solver["status"],
            "complete": solver["success"],
            "accepted_nodes": len(nodes),
            "rejected_trials": sum(not r["accepted"] for r in solver["trace"]),
            "nodes": [],
        }
        reports[model] = report
        if not nodes:
            continue
        bounds, peak = _geometry(run, reference, nodes)
        rejoin = run["K"] + run["B"]
        for node in nodes:
            record = {"s": node["s"], "model_residual_inf": node["model_residual"]}
            for name in ["unchanged", "corrected"]:
                errors = _errors(reference, node[name], run["t"])
                record[name] = {
                    "rejoin_error": dict(zip(COMPONENTS, errors[rejoin], strict=True))
                    if rejoin < len(errors)
                    else None,
                    "termination": node[name]["termination"],
                    "last_tick": node[name]["last_tick"],
                }
            report["nodes"].append(record)
        prefix = "integration_" + model
        png, mp4 = out_dir / (prefix + ".png"), out_dir / (prefix + ".mp4")
        _render_static(png, run, model, solver, reference, nodes, bounds, peak)
        fps = 10
        holds = [max(1, 50 // len(nodes))] * len(nodes)
        holds[0] += 5
        holds[-1] += 12
        movie(
            mp4,
            _frames(run, model, solver, reference, nodes, bounds, peak, holds),
            fps=fps,
            preview=False,
        )
        report.update(
            {
                "figure": png.name,
                "video": mp4.name,
                "fps": fps,
                "frame_counts_by_node": holds,
            }
        )
    write_json(
        out_dir / "integration.json",
        {
            "run_sha256": file_hash(run_dir / "run.json"),
            "physical_audit_sha256": file_hash(run_dir / "physical_audit.json"),
            "replay": "Fresh native simulation from original reset per physical branch, using the accepted h(s) and U(s), with the original expert tail. Steps in the plots are relative to the prefix start.",
            "models": reports,
        },
    )
    return reports
