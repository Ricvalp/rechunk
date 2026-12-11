"""Replay saved IVP nodes through the frozen model that produced each node."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from rechunk.artifacts import file_hash, read, write_json
from rechunk.reporting.trajectory_forecasts import _block_vertices
from rechunk.visualization.media import font, movie

from .ivp_explore import BASE, LocalEndpoint, load_record
from .ivp_observable import image_moments, native_moments, project_observable

NAMES = {"local": "Kinematic world model", "dino": "DINO-WM"}
INK = "#203345"
PUSH = "#19739d"
BLOCK = "#bd4e17"


@dataclass
class Forecast:
    steps: np.ndarray
    raw: np.ndarray
    images: list
    terminal_history: torch.Tensor | None


def _pose_image(pose):
    """Schematic of the predicted native pose using the original T outline."""
    im = Image.new("RGB", (512, 512), "#fafbfd")
    d = ImageDraw.Draw(im)
    goal = np.asarray([0, 0, 256, 256, np.pi / 4])
    for body, fill, edge in [
        (goal, "#e0f1df", "#b8d5b9"),
        (pose, "#a9b8cb", "#758699"),
    ]:
        verts = _block_vertices(body[None])[0]
        d.polygon([tuple(pt) for pt in verts], fill=fill, outline=edge, width=2)
    x, y = pose[:2]
    d.ellipse((x - 15, y - 15, x + 15, y + 15), fill="#a2cde1", outline=PUSH, width=2)
    return im


@torch.no_grad()
def _predict(name, adapter, record, anchor, commands, rejoin):
    """Include the measured anchor and each forecast on this adapter's native clock."""
    images = []
    raw = []
    terminal_history = None
    if name == "local":
        h = adapter.initial
        u = adapter.pool.norm.action(h.new_tensor(commands))
        steps = np.arange(len(commands) + 1)
        for j in steps:
            if j:
                h = adapter.model(h, u[j - 1])
            pose = adapter.pool.norm.decode_obs(h[6:12])
            raw.append(native_moments(pose).cpu().numpy())
            images.append(_pose_image(pose.cpu().numpy()))
            if j == rejoin:
                terminal_history = h.detach().cpu()
    else:
        u = adapter.position.new_tensor(commands)
        # DinoEndpoint reads an arbitrary sequence of complete five-command groups.
        # Each sampled endpoint gets exactly the same measured three-frame history.
        steps = np.arange(0, len(commands) + 1, 5)
        for j in steps:
            if j == 0:
                observed = np.asarray(record["rgb"][anchor])
                rgb = u.new_tensor(observed).permute(2, 0, 1) / 255
                pusher = adapter.position
            else:
                pusher, rgb = adapter.predict(u[:0], u[:j])
            raw.append(image_moments(rgb, pusher).cpu().numpy())
            images.append(
                Image.fromarray(
                    (rgb.permute(1, 2, 0) * 255).round().byte().cpu().numpy()
                )
            )
    return Forecast(steps, np.stack(raw), images, terminal_history)


def _endpoint(forecast, run, reference):
    j = int(np.flatnonzero(forecast.steps == run["K"] + run["B"])[0])
    if run["endpoint_kind"] == "full-history":
        return forecast.terminal_history.numpy()
    return project_observable(torch.from_numpy(forecast.raw[j]), reference).numpy()


def _space_figure(path, name, run, samples, expert, status):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    cols = len(samples)
    fig, grid = plt.subplots(
        2,
        cols,
        squeeze=False,
        figsize=(max(8.0, 4.1 * cols), 7.7),
        gridspec_kw={"height_ratios": [2.4, 1]},
        sharey="row",
    )
    fig.subplots_adjust(
        left=0.09, right=0.985, top=0.81, bottom=0.14, hspace=0.48, wspace=0.14
    )
    head = f"{NAMES[name]}   |   Open-loop forecasts at saved IVP nodes"
    fig.suptitle(
        head, x=0.09, y=0.977, ha="left", fontsize=16, fontweight="bold", color=INK
    )
    k, b = run["K"], run["B"]
    rejoin = k + b
    cadence = (
        "Decoded RGB every 5 commands; analytic pusher"
        if name == "dino"
        else "Native pose forecast every command"
    )
    dx, dy = run["offset_xy"]
    fig.text(
        0.09,
        0.912,
        f"Episode {run['episode']:03}   ·   prefix {k}   ·   edit ({dx:+g}, {dy:+g}) px   ·   correction {b}   ·   {cadence}",
        color=INK,
        fontsize=9.7,
    )
    legend = [
        Line2D([], [], color=PUSH, lw=2, label="Pusher center"),
        Line2D([], [], color=BLOCK, lw=2, label="Visible T centroid"),
        *[
            Line2D(
                [],
                [],
                color=INK,
                linestyle="none",
                marker=marker,
                markersize=6,
                label=label,
            )
            for marker, label in [
                ("o", "Anchor"),
                ("s", f"After prefix ({k})"),
                ("D", f"Rejoin ({rejoin})"),
            ]
        ],
    ]
    fig.legend(
        handles=legend,
        loc="upper left",
        bbox_to_anchor=(0.084, 0.90),
        ncol=5 if cols >= 2 else 3,
        frameon=False,
        handlelength=1.3,
        columnspacing=1.3,
        fontsize=9,
    )
    j = int(np.flatnonzero(expert.steps == rejoin)[0])
    query = int(np.flatnonzero(expert.steps == k)[0])
    for col, (node, branch, residual) in enumerate(samples):
        top, bottom = grid[:, col]
        s = node["s"]
        top.set_title(f"s = {s:.4g}" + ("   (expert)" if s == 0 else ""))
        top.imshow(
            branch.images[j],
            extent=(-0.5, 511.5, 511.5, -0.5),
            interpolation="bilinear",
        )
        top.set(xlim=(0, 512), ylim=(512, 0), aspect="equal")
        top.set_xticks([0, 128, 256, 384, 512])
        top.set_yticks([0, 128, 256, 384, 512])
        top.set_xlabel("Arena x (px)")
        if not col:
            top.set_ylabel("Arena y (px)")
            bottom.set_ylabel("Distance (px)")
        for offset, color in [(0, PUSH), (2, BLOCK)]:
            positions = branch.raw[: j + 1, offset : offset + 2]
            top.plot(*positions.T, color=color, linewidth=1.6)
            for i, marker in [(0, "o"), (query, "s"), (j, "D")]:
                top.plot(
                    *positions[i],
                    marker=marker,
                    markersize=5.5,
                    color=color,
                    markeredgecolor="white",
                    markeredgewidth=0.7,
                )
            distance = np.linalg.norm(
                branch.raw[:, offset : offset + 2] - expert.raw[:, offset : offset + 2],
                axis=-1,
            )
            bottom.plot(branch.steps, distance, color=color, marker=".", linewidth=1.65)
        bottom.axvspan(0, k, color="#eaeff3", zorder=-2)
        bottom.axvline(rejoin, color=INK, lw=0.85, ls="--")
        bottom.set(xlim=(0, branch.steps[-1]), xlabel="Commands from prefix start")
        ticks = sorted({0, k, rejoin, int(branch.steps[-1])})
        bottom.set_xticks(ticks)
        bottom.grid(axis="y", alpha=0.18)
        bottom.set_title("Distance from expert forecast", fontsize=10)
        unit = "norm. units" if run["endpoint_kind"] == "full-history" else "px-scaled"
        bottom.text(
            0.5,
            -0.46,
            f"Rejoin residual (max coord.)   {residual:.5g} {unit}",
            transform=bottom.transAxes,
            ha="center",
            fontsize=8.5,
            color=INK,
        )
    grid[1, 0].set_ylim(bottom=0, top=max(0.02, grid[1, 0].get_ylim()[1]))
    failed = f"   ·   Solver stopped: {status}" if status != "success" else ""
    fig.text(
        0.09,
        0.024,
        f"Upper panels show the model at rejoin; the green T marks the goal. "
        f"Lower panels compare the same tick to s = 0.{failed}",
        fontsize=9,
        color=INK,
        wrap=True,
    )
    fig.savefig(path, dpi=145, bbox_inches="tight", pad_inches=0.17)
    plt.close(fig)


def _video_frames(name, run, expert, branch):
    size = 390
    rejoin = run["K"] + run["B"]
    dx, dy = run["offset_xy"]
    for i, step in enumerate(branch.steps):
        im = Image.new("RGB", (860, 582), "#f6f8fa")
        d = ImageDraw.Draw(im)
        d.text(
            (24, 12), f"{NAMES[name]}   /   Corrective rollout", font=font(23), fill=INK
        )
        if step == 0:
            phase = "shared anchor"
        elif step <= run["K"]:
            phase = "prefix ends" if step == run["K"] else "prefix"
        elif step <= rejoin:
            phase = "rejoin" if step == rejoin else "corrective block"
        else:
            phase = "expert tail"
        d.text(
            (24, 47),
            f"Episode {run['episode']:03}   ·   edit ({dx:+g}, {dy:+g}) px   ·   command count {step}   ·   "
            f"{step / 10:.1f} s   ·   {phase}",
            font=font(17),
            fill=INK,
        )
        for f, x, title in [
            (expert, 24, "Expert commands   ·   s = 0"),
            (branch, 446, "Edited prefix + U(1)   ·   s = 1"),
        ]:
            y = 116
            d.text((x, 84), title, font=font(17), fill=INK)
            im.paste(
                f.images[i].resize((size, size), Image.Resampling.BILINEAR), (x, y)
            )
            d.rectangle((x, y, x + size - 1, y + size - 1), outline="#c1cbd2")
            for offset, color in [(0, PUSH), (2, BLOCK)]:
                # Match the pixel-centre convention of visible_moments and PIL's resampler.
                arr = (
                    (f.raw[: i + 1, offset : offset + 2] + 0.5) * size / 512
                    - 0.5
                    + [x, y]
                )
                pts = [tuple(row) for row in arr]
                if i:
                    d.line(pts, fill=color, width=2)
                cx, cy = pts[-1]
                d.ellipse((cx - 3, cy - 3, cx + 3, cy + 3), fill=color, outline="white")
        d.text((24, 519), "Pusher center", fill=PUSH, font=font(16))
        d.text((160, 519), "Visible T centroid", fill=BLOCK, font=font(16))
        note = (
            "Decoded RGB every 5 commands  |  analytic pusher"
            if name == "dino"
            else "Native pose forecast every command"
        )
        d.text((400, 519), note, fill=INK, font=font(15))
        dist = np.linalg.norm(
            (branch.raw[i, :4] - expert.raw[i, :4]).reshape(2, 2), axis=-1
        )
        d.text(
            (24, 548),
            f"Distance from expert forecast at this tick    Pusher  {dist[0]:.4g} px    ·    Visible T centroid  {dist[1]:.4g} px",
            fill=INK,
            font=font(16),
        )
        yield im


@torch.no_grad()
def render_model_media(
    run_dir: Path, out_dir: Path, *, base=None, device="cuda"
) -> dict:
    """Write visualizations of actual model forecasts and verify the saved terminal equality."""
    run_dir, out_dir = Path(run_dir), Path(out_dir)
    base = BASE if base is None else Path(base)
    run = read(run_dir / "run.json")
    record, family, source_sha = load_record(base, run["episode"])
    if (
        source_sha != run["source_sha256"]
        or family["canonical_original"] != run["canonical_original"]
    ):
        raise ValueError("Saved IVP and model replay source differ")
    torch.set_num_threads(1)
    out_dir.mkdir(parents=True, exist_ok=True)
    t, k, b = run["t"], run["K"], run["B"]
    pe, pa, cont = (
        np.array(run[n])
        for n in ("expert_prefix", "applied_prefix", "expert_continuation")
    )
    np.testing.assert_array_equal(pe, record["actions_abs"][t : t + k])
    np.testing.assert_array_equal(cont, record["actions_abs"][t + k : t + k + run["H"]])
    receipt = {
        "run_sha256": file_hash(run_dir / "run.json"),
        "physical_audit_sha256": file_hash(run_dir / "physical_audit.json"),
        "source_sha256": source_sha,
        "episode": run["episode"],
        "archive_anchor": t,
        "relative_rejoin": k + b,
        "endpoint_kind": run["endpoint_kind"],
        "models": {},
    }
    for name in run["model_names"]:
        row = run["models"][name]
        accepted = [item for item in row["solver"]["trace"] if item.get("accepted")]
        summary = receipt["models"][name] = {
            "status": row["solver"]["status"],
            "accepted_nodes_including_initial": len(accepted),
            "samples": [],
            "figure": None,
            "forecast_video": None,
        }
        if not accepted:
            continue
        if name == "local":
            adapter = LocalEndpoint(base, record, t, run["endpoint_kind"])
            sha_key = "sha256"
        elif name == "dino":
            from .dino_endpoint import DinoEndpoint

            adapter = DinoEndpoint(base / "dino_pretrained", record, t, device)
            sha_key = "checkpoint_sha256"
        else:
            raise ValueError(f"Unknown IVP world model {name}")
        checkpoint = row["model_info"][sha_key]
        if adapter.metadata[sha_key] != checkpoint:
            raise ValueError(f"{name} checkpoint differs from the solve")
        summary["checkpoint_sha256"] = checkpoint
        atol = 2e-6 if run["endpoint_kind"] == "projected" else 1e-10
        summary["endpoint_replay_agreement_atol"] = atol
        ref_raw = torch.tensor(row["expert_unprojected_features"], dtype=torch.float64)
        expert = _predict(name, adapter, record, t, np.concatenate((pe, cont)), k + b)
        target = np.array(row["expert_endpoint"])
        np.testing.assert_allclose(
            _endpoint(expert, run, ref_raw), target, atol=atol, rtol=0
        )
        levels = np.array([node["s"] for node in accepted])
        picks = sorted({int(np.argmin(abs(levels - s))) for s in (0, 0.5, 1)})
        samples = []
        for idx in picks:
            node = accepted[idx]
            s = node["s"]
            prefix = pe + s * (pa - pe)
            np.testing.assert_allclose(
                np.reshape(node["h"], pe.shape), prefix, atol=1e-10, rtol=0
            )
            if s == 0:
                np.testing.assert_array_equal(node["U"], cont[:b])
                branch = expert
            else:
                controls = np.concatenate((prefix, node["U"], cont[b:]))
                branch = _predict(name, adapter, record, t, controls, k + b)
            endpoint = _endpoint(branch, run, ref_raw)
            resid = float(np.max(abs(endpoint - target)))
            np.testing.assert_allclose(resid, node["residual_inf"], atol=atol, rtol=0)
            samples.append((node, branch, resid))
            summary["samples"].append(
                {
                    "s": s,
                    "endpoint": endpoint.tolist(),
                    "recomputed_residual_inf": resid,
                    "saved_residual_inf": node["residual_inf"],
                    "observed_anchor_and_forecast_steps": branch.steps.tolist(),
                    "pusher_xy": branch.raw[:, :2].tolist(),
                    "visible_T_centroid_xy": branch.raw[:, 2:4].tolist(),
                }
            )
        if row["solver"]["success"]:
            node, branch, _ = samples[-1]
            if node["s"] != 1.0:
                raise ValueError("Successful IVP has no terminal node")
            np.testing.assert_array_equal(node["U"], row["corrective_actions"])
            np.testing.assert_allclose(
                _endpoint(branch, run, ref_raw),
                row["model_corrected_endpoint"],
                atol=atol,
                rtol=0,
            )
            path = out_dir / f"model_{name}_forecast.mp4"
            movie(
                path,
                _video_frames(name, run, expert, branch),
                fps=2 if name == "dino" else 10,
                preview=False,
            )
            summary["forecast_video"] = path.name
        path = out_dir / f"model_{name}_plane.png"
        _space_figure(path, name, run, samples, expert, row["status"])
        summary["figure"] = path.name
    write_json(out_dir / "model_forecasts.json", receipt)
    return receipt
