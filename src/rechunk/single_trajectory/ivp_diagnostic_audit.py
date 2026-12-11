"""Physical replay and plots for exploratory Push-T endpoint-continuation solves."""

from pathlib import Path

import numpy as np

from rechunk.artifacts import digest, serial, write_json
from rechunk.environments.pusht import PushT

from .collision_audit import ObjectContacts
from .data import ANGLE_TOL, POSE_TOL, pose_error
from .wm_evaluation import COMPONENTS, native_errors


def _replay(seed, requested, render_ticks):
    """Start a new physics engine and retain its original action clock and contact cache."""
    env = PushT(seed)
    if render_ticks:
        import torch

        from .ivp_observable import IMAGE_SIZE, image_moments

        env.sim.render_size = IMAGE_SIZE
    contact = ObjectContacts(env)
    states, velocity = [env.state.copy()], [env.diagnostic_velocity()]
    issued, touches, walls = [], [], []
    moments = {}
    termination = None
    try:
        for tick, action in enumerate(requested):
            if env.done or env.steps != tick:
                raise RuntimeError("Invalid native branch clock")
            obs, _, done, info = contact.step(action)
            if not np.array_equal(info["issued_action"], action):
                raise ValueError(f"Native simulator clipped command at tick {tick}")
            states.append(obs.copy())
            velocity.append(env.diagnostic_velocity())
            issued.append(info["issued_action"])
            touches.append(contact.touch)
            walls.append(contact.wall)
            if env.steps in render_ticks:
                # This is the actual simulator RGB, with its native occlusion and rasterization.
                rgb = torch.from_numpy(env.render()).permute(2, 0, 1).double() / 255.0
                moments[env.steps] = image_moments(
                    rgb, torch.from_numpy(obs[:2])
                ).numpy()
            if done:
                termination = info["termination"]
                break
        return {
            "obs": np.asarray(states),
            "velocity": np.asarray(velocity),
            "actions": np.asarray(issued).reshape(-1, 2),
            "pusher_T_contact": touches,
            "wall_contact": walls,
            "termination": termination,
            "last_tick": env.steps,
            "rendered_moments": moments,
        }
    finally:
        contact.close()
        env.close()


def _same_prefix(arm, reference, tick):
    reached = min(arm["last_tick"], reference["last_tick"], tick)
    if reached < tick and (
        arm["last_tick"] != reference["last_tick"]
        or arm["termination"] != reference["termination"]
    ):
        raise ValueError("Shared prefix produced inconsistent native termination")
    for field in ("obs", "velocity", "actions", "pusher_T_contact", "wall_contact"):
        end = reached + 1 if field in ("obs", "velocity") else reached
        if not np.array_equal(arm[field][:end], reference[field][:end]):
            raise ValueError(
                f"Physical branches disagree on {field} through shared tick {reached}"
            )


def _projected_error(raw, reference):
    import torch

    from .ivp_observable import observable_margins, project_observable

    raw, reference = torch.from_numpy(raw), torch.from_numpy(reference)
    margins = observable_margins(raw, reference)
    difference = project_observable(raw, reference) - project_observable(
        reference, reference
    )
    valid = bool((margins >= 0).all() and difference.isfinite().all())
    return {
        "chart_valid": valid,
        "margins": margins.numpy(),
        "signed_difference": difference.numpy() if valid else None,
        "max_abs_px": float(difference.abs().max()) if valid else None,
    }


def audit_and_plot(
    out_dir,
    *,
    episode_id,
    reset_seed,
    anchor,
    states,
    actions_abs,
    altered_prefix,
    b,
    horizon,
    candidates,
    projected=False,
):
    """Audit model-accepted chunks and preserve every unavailable numerical or physical endpoint.

    Native observation at tick t precedes action t. The altered prefix occupies
    [anchor, q), a corrective block occupies [q, q+b), and the unchanged expert
    suffix occupies [q+b, q+horizon). Every branch replays from the seed.
    """
    out_dir = Path(out_dir)
    states, actions, altered_prefix = (
        np.asarray(x, dtype=np.float64) for x in (states, actions_abs, altered_prefix)
    )
    k = len(altered_prefix)
    query, end = anchor + k, anchor + k + horizon
    if (
        states.ndim != 2
        or states.shape[1] != 5
        or actions.ndim != 2
        or actions.shape[1] != 2
        or altered_prefix.shape != (k, 2)
        or not 1 <= b <= horizon
        or k == 0
        or anchor < 0
        or len(actions) < end
        or len(states) <= end
        or not np.isfinite(states[: end + 1]).all()
    ):
        raise ValueError(
            "Invalid Push-T native branch intervals or recording dimensions"
        )
    if set(candidates) & {"expert", "unchanged"}:
        raise ValueError("Model branch names collide with reference branches")
    control = actions[:end].copy()
    control[anchor:query] = altered_prefix
    arms = {"expert": actions[:end], "unchanged": control}
    unavailable = {}
    for model, u in candidates.items():
        if u is None:
            unavailable[model] = "no accepted corrective chunk"
            continue
        u = np.asarray(u, dtype=np.float64)
        if u.shape != (b, 2):
            raise ValueError(f"{model} provided a correction with the wrong length")
        modified = control.copy()
        modified[query : query + b] = u
        arms[model] = modified
    for name, commands in arms.items():
        if not np.isfinite(commands).all() or np.any((commands < 0) | (commands > 512)):
            raise ValueError(
                f"{name} contains a nonfinite or out-of-bounds absolute target"
            )
    deadlines = {"query": query, "rejoin": query + b, "tail": end}
    render_ticks = set(deadlines.values()) if projected else set()
    branches = {
        name: _replay(int(reset_seed), commands, render_ticks)
        for name, commands in arms.items()
    }
    expert = branches["expert"]
    n = expert["last_tick"] + 1
    max_xy, max_angle = pose_error(expert["obs"], states[:n])
    if max_xy > POSE_TOL or max_angle > ANGLE_TOL:
        raise ValueError(
            f"Recorded episode and native expert replay disagree ({max_xy} px, {max_angle} rad)"
        )
    comparisons = {}
    projected_errors = {}
    for name, branch in branches.items():
        _same_prefix(branch, expert, anchor)
        if name != "expert":
            _same_prefix(branch, branches["unchanged"], query)
        length = min(len(expert["obs"]), len(branch["obs"]))
        errors = native_errors(branch["obs"][:length], expert["obs"][:length])
        branch["error_vs_expert"] = dict(zip(COMPONENTS, errors.T, strict=True))
        comparisons[name] = {
            label: (
                dict(zip(COMPONENTS, errors[tick], strict=True))
                if tick < length
                else None
            )
            for label, tick in deadlines.items()
        }
        if projected:
            projected_errors[name] = {
                label: _projected_error(
                    branch["rendered_moments"][tick], expert["rendered_moments"][tick]
                )
                if tick < length
                else None
                for label, tick in deadlines.items()
            }
    report = serial(
        {
            "episode_id": int(episode_id),
            "reset_seed": int(reset_seed),
            "anchor": int(anchor),
            "k": k,
            "b": int(b),
            "horizon": int(horizon),
            "ticks": deadlines,
            "branches": branches,
            "unavailable": unavailable,
            "comparisons": comparisons,
            "rendered_projection": {
                "coordinates": "Native pusher x/y, visible T centroid x/y, covariance-axis angle relative to the expert axis at the same tick times the angle lever arm; all coordinates in arena px. The reference is measured on the independently rendered expert branch.",
                "comparisons": projected_errors,
            }
            if projected
            else None,
            "native_steps": sum(branch["last_tick"] for branch in branches.values()),
            "recording_digest": digest([states, actions]),
            "expert_replay_max_xy_px": max_xy,
            "expert_replay_max_angle_rad": max_angle,
            "branch_checks": "Verified equal native poses, hidden velocities, issued commands and object/wall contacts through the common start and through the shared altered prefix on the learner branches, up to native termination.",
            "units": "Absolute target and pose XY in 512-arena pixels, native pose angle in radians, shortest-arc angular error in degrees; obs[t] precedes actions[t]. Contact flags index the executed command.",
        }
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    plot_audit(report, out_dir / "physical_audit.png")
    write_json(out_dir / "physical_audit.json", report)
    return report


def plot_audit(report, dest):
    """Draw trajectories, errors and action edits solely from the saved physical replay."""
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D
    from matplotlib.patches import Polygon

    branches = report["branches"]
    names = {
        "expert": "Expert",
        "unchanged": "Unchanged",
        "local": "Kinematic correction",
        "dino": "DINO-WM correction",
    }
    colors = {
        "expert": "#293a46",
        "unchanged": "#bd5833",
        "local": "#157aa0",
        "dino": "#6c4a99",
    }
    styles = {"expert": "-", "unchanged": "--", "local": "-", "dino": ":"}
    fig = Figure(figsize=(13.2, 8.4))
    axes = fig.subplots(2, 3)
    fig.subplots_adjust(
        left=0.07, right=0.985, bottom=0.11, top=0.8, wspace=0.34, hspace=0.51
    )
    fig.suptitle(
        f"Push-T corrective commands   ·   Physical replay of episode {report['episode_id']:03d}",
        x=0.07,
        y=0.975,
        fontsize=19,
        weight="bold",
        ha="left",
        color="#203442",
    )
    a, k, b, h = (report[key] for key in ("anchor", "k", "b", "horizon"))
    fig.text(
        0.07,
        0.907,
        f"Native steps from prefix start     Prefix 0–{k}     ·     Correction {k}–{k + b}     ·     Shared expert tail {k + b}–{k + h}",
        fontsize=11,
        color="#506575",
    )
    legend = []
    for j, name in enumerate(branches):
        colors.setdefault(name, f"C{j % 10}")
        styles.setdefault(name, "-.")
        legend.append(
            Line2D(
                [],
                [],
                color=colors[name],
                ls=styles[name],
                lw=2.2,
                label=names.get(name, name),
            )
        )
    fig.legend(
        handles=legend,
        loc="upper left",
        bbox_to_anchor=(0.063, 0.885),
        frameon=False,
        ncol=len(legend),
        fontsize=10,
    )
    geo, block, angle, pusher, xedit, yedit = axes.flat
    titles = [
        "T and pusher at rejoin",
        "T position error",
        "T angular error",
        "Pusher position error",
        "Change in X target",
        "Change in Y target",
    ]
    for ax, title in zip(axes.flat, titles, strict=True):
        ax.set_title(title, fontsize=13, weight="bold", loc="left")
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=9)
    geo.set_aspect("equal", adjustable="datalim")
    geo.invert_yaxis()
    geo.set(xlabel="Arena X (px)", ylabel="Arena Y (px)")
    # The origin is at the center of the upper crossbar edge. The native renderer
    # maps increasing y downwards and uses the same rotation on the two rectangles.
    outline = np.array(
        [
            [-60, 0],
            [60, 0],
            [60, 30],
            [15, 30],
            [15, 120],
            [-15, 120],
            [-15, 30],
            [-60, 30],
        ],
        float,
    )
    target = a + k + b
    expert_actions = np.asarray(branches["expert"]["actions"])
    for name, br in branches.items():
        col, ls = colors[name], styles[name]
        states = np.asarray(br["obs"])
        if target < len(states):
            xy = states[target, 2:4]
            t = states[target, 4]
            rot = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
            geo.add_patch(
                Polygon(
                    outline @ rot.T + xy, closed=True, fill=False, lw=1.6, ec=col, ls=ls
                )
            )
            geo.plot(
                states[a + k : target + 1, 0],
                states[a + k : target + 1, 1],
                color=col,
                ls=ls,
                lw=1.3,
            )
            geo.plot(
                *states[target, :2],
                marker="o",
                markerfacecolor="none",
                markeredgecolor=col,
                ms=6,
            )
        if name == "expert":
            continue
        for ax, key in zip((pusher, block, angle), COMPONENTS, strict=True):
            y = np.asarray(br["error_vs_expert"][key])[a:]
            ax.plot(np.arange(len(y)), y, lw=2.1, color=col, ls=ls)
        # Compare actual issued commands with the corresponding expert targets.
        n = min(len(expert_actions), len(br["actions"]))
        delta = np.asarray(br["actions"])[a:n] - expert_actions[a:n]
        for j, ax in enumerate((xedit, yedit)):
            ax.stairs(
                delta[:, j],
                np.arange(len(delta) + 1),
                baseline=None,
                color=col,
                ls=ls,
                lw=2.0,
            )
    geo.autoscale_view()
    for ax, unit in (
        (block, "Distance (px)"),
        (angle, "Shortest angle (°)"),
        (pusher, "Distance (px)"),
        (xedit, "Target edit (px)"),
        (yedit, "Target edit (px)"),
    ):
        ax.set(xlabel="Native step from prefix start", ylabel=unit, xlim=(0, k + h))
        ax.axvspan(k, k + b, alpha=0.075, color="#66838f", lw=0, zorder=-2)
        ax.grid(axis="y", alpha=0.17)
        if ax in (block, angle, pusher):
            ax.set_ylim(bottom=0, top=max(1e-4, ax.get_ylim()[1]))
        else:
            ax.axhline(0, color="#637481", lw=0.6, zorder=0)
    footer = "Shading marks the corrective window. Errors and target edits are relative to the expert branch."
    missing = report["unavailable"]
    if missing:
        footer += (
            "  No accepted chunk for "
            + ", ".join(names.get(n, n) for n in missing)
            + "."
        )
    fig.text(
        0.07,
        0.049,
        "T outlines and pusher centers (circles) are drawn at rejoin. The paths in the arena show pusher motion over the corrective window.",
        fontsize=9.5,
        color="#506575",
    )
    fig.text(0.07, 0.024, footer, fontsize=9.5, color="#506575")
    fig.savefig(dest, dpi=145)
