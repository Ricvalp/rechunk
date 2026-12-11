"""Rebuild forecast tables, plots, synchronized native-action videos from saved arrays."""

import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw

from rechunk.artifacts import file_hash, write_json
from rechunk.geometric.protocol import checked
from rechunk.visualization.media import (
    HEIGHT,
    PAPER,
    PRED,
    WIDTH,
    frame,
    label,
    movie,
    panel,
)

from .protocol import stream
from .wm_evaluation import COMPONENTS, native_errors


def trajectory_frames(row, obs, pred, u):
    n = len(u)
    for i in range(n + 1):
        cs = row.get("contacts")
        sensor = "Pusher–T" if row.get("contact_sensor") == "pusher_T" else "Collision"
        touch = "Contact unmeasured"
        if cs is not None and np.isfinite(cs[i]) and cs[i] >= 0:
            touch = (
                f"{sensor} during preceding tick"
                if cs[i]
                else f"{sensor} absent on preceding tick"
            )
        errors = native_errors(pred[i], obs[i])
        # A divergent predictor may leave the field of view. Display the measured scene
        # and a visible status message, keeping the original numerical errors in the artifact.
        valid = (
            np.isfinite(pred[: i + 1]).all() and np.abs(pred[: i + 1, :4]).max() < 1e6
        )
        measured = panel(
            "pusht",
            "Push-T poses",
            obs,
            i,
            pred=pred if valid else None,
            command=u[i - 1] if i else None,
            subtitle=touch if valid else "Divergent forecast off screen",
        )
        graph = Image.new("RGB", (WIDTH, HEIGHT), PAPER)
        d = ImageDraw.Draw(graph)
        label(d, (8, 3), "Issued absolute targets", 15)
        for j, name in enumerate(("X", "Y")):
            top = 36 + 95 * j
            label(d, (7, top + 22), name, 14)
            d.rectangle((29, top, 308, top + 63), outline="#a1acb1")
            pts = [
                (30 + (k + 0.5) * 277 / n, top + 62 - 60 * float(p) / 512)
                for k, p in enumerate(u[:, j])
            ]
            if len(pts) > 1:
                d.line(pts, fill="#65727b", width=2)
            if i:
                x, y = pts[i - 1]
                d.line((x, top, x, top + 63), fill=PRED)
                d.ellipse((x - 3, y - 3, x + 3, y + 3), fill=PRED)
        label(d, (30, 228), f"Command 0 to {n - 1}     rows span 0 to 512 px", 12)
        yield frame(
            [measured, graph],
            f"{row['id']}  |  {row['distribution']}  |  observation {i}/{n}",
            f"Blue measured   Orange predicted   Red target   Green task goal   |   Pusher {errors[0]:.2f} px   Block {errors[1]:.2f} px   Angle {errors[2]:.2f} deg",
        )


def training_preview(data, model, path, cfg):
    """Fixed episode and start clock selected independently of the checkpoint and architecture."""
    import torch

    from .model import rollout

    n = max(cfg["horizons"])
    eligible = [e for e in data.split["validation"] if len(data.episode(e).actions) > n]
    if not eligible:
        return None
    e = min(eligible, key=lambda v: stream("world-model-preview", cfg["seed"], v))
    ep = data.episode(e)
    t = 1 + stream("preview-clock", e, cfg["seed"]) % (len(ep.actions) - n)
    h = torch.as_tensor(
        data.history(e, t), device=next(model.parameters()).device, dtype=torch.float32
    )
    u = ep.actions[t : t + n]
    obs = ep.obs[t : t + n + 1]
    with torch.inference_mode():
        tr = rollout(model, h, h.new_tensor(data.norm.action(u)))
        pred = np.r_[obs[:1], data.norm.decode_obs(tr[:, 6:12]).cpu().numpy()]
    cs = None if ep.contacts is None else ep.contacts[t : t + n + 1]
    row = {
        "id": f"episode {e} t={t}",
        "distribution": "fixed validation sequence",
        "contacts": cs,
    }
    frames = [
        f
        for j, f in enumerate(trajectory_frames(row, obs, pred, u))
        if j % 2 == 0 or j == n
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=200, loop=0)
    return path


def _write_csv(path, rows):
    if not rows:
        path.write_text("")
        return
    with path.open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _forecasts(ev, ready):
    from .readiness import quantile, weights

    bins = defaultdict(list)
    for r in ev["scores"]:
        dims = [("all", "all")] + [("cohort", c) for c in r["cohorts"]]
        if r["magnitude"] is not None:
            dims.append(("requested_magnitude", r["magnitude"]))
        if r["prefix_scale"] is not None:
            dims.append(("interpolation_scale", r["prefix_scale"]))
        for dim, val in dims:
            # Final full-episode endpoints have different lengths and are compared across families.
            horizon = (
                "full"
                if r["distribution"] == "full_episode" and r["horizon"] == r["length"]
                else r["horizon"]
            )
            bins[r["model"], r["distribution"], horizon, dim, val].append(r)
    g = ready["protocol"]["gate"]
    result = []
    for (model, distribution, h, dim, val), rows in bins.items():
        w, no, ng = weights(rows)
        caps = (
            g["one_step_caps"]
            if h == 1
            else g["endpoint_caps"]
            if h != "full" and h <= ready["protocol"]["H"] + ready["protocol"]["K"]
            else g["follow_caps"]
        )
        for typ in ("end", "peak"):
            x = np.asarray([r[typ] for r in rows], float)
            for i, comp in enumerate(COMPONENTS):
                v = np.where(np.isfinite(x[:, i]), x[:, i], np.inf)
                result.append(
                    {
                        "model": model,
                        "distribution": distribution,
                        "horizon": h,
                        "stratum": dim,
                        "level": val,
                        "measure": typ,
                        "component": comp,
                        "rows": len(rows),
                        "origins": no,
                        "groups": ng,
                        "mean": w @ v,
                        "median": quantile(v, w, 0.5),
                        "p90": quantile(v, w, 0.9),
                        "p95": quantile(v, w, 0.95),
                        "catastrophic_count": int(
                            (v > caps[i] * g["catastrophic_multiplier"]).sum()
                        ),
                        "catastrophic_threshold": caps[i]
                        * g["catastrophic_multiplier"],
                    }
                )
    return result


def _sensitivities(ev):
    from .readiness import quantile, weights

    out = []
    for model, records in ev["responses"].items():
        bins = defaultdict(list)
        for r in records:
            bins[r["B"], r["kind"], r["origin_kind"], r["epsilon"], r["regime"]].append(
                r
            )
        for (b, kind, origin, eps, regime), rows in bins.items():
            w, no, ng = weights(rows)
            for comp in ("block", "translation", "rotation", "pusher", "last_command"):
                stats = [r["metrics"][comp] for r in rows]
                active = [r for r in rows if not r["metrics"][comp]["near_zero"]]
                wa = weights(active)[0]
                out.append(
                    {
                        "model": model,
                        "B": b,
                        "kind": kind,
                        "origin": origin,
                        "epsilon": eps,
                        "regime": regime,
                        "component": comp,
                        "rows": len(rows),
                        "origins": no,
                        "groups": ng,
                        "near_zero": len(rows) - len(active),
                        "median_observed": quantile(
                            [v["observed"] for v in stats], w, 0.5
                        ),
                        "median_predicted": quantile(
                            [v["predicted"] for v in stats], w, 0.5
                        ),
                        "median_cosine": quantile(
                            [r["metrics"][comp]["cosine"] for r in active], wa, 0.5
                        ),
                        "median_relative": quantile(
                            [r["metrics"][comp]["relative_error"] for r in active],
                            wa,
                            0.5,
                        ),
                        "p95_relative": quantile(
                            [r["metrics"][comp]["relative_error"] for r in active],
                            wa,
                            0.95,
                        ),
                        "finite_plus_block_median_px": quantile(
                            [r["finite_errors_plus"][1] for r in rows], w, 0.5
                        ),
                        "finite_minus_block_median_px": quantile(
                            [r["finite_errors_minus"][1] for r in rows], w, 0.5
                        ),
                    }
                )
    return out


def _plots(out, rows, sens, ready, ev):
    selected = ready["selected_model"]
    # Physical terminal cases have different lengths. Only fixed horizons yield a
    # comparable developmental curve. Unsynchronized last endpoints remain in the CSV.
    scheduled = {
        h for decision in ready["by_B"].values() for h in decision["required_horizons"]
    }
    fig, axes = plt.subplots(2, 3, figsize=(12, 7), layout="constrained")
    for line, distribution in enumerate(("recorded", "perturbed")):
        for i, comp in enumerate(COMPONENTS):
            ax = axes[line, i]
            for model in sorted({r["model"] for r in rows}):
                curve = sorted(
                    (r["horizon"], r["p95"])
                    for r in rows
                    if r["model"] == model
                    and r["distribution"] == distribution
                    and r["horizon"] in scheduled
                    and r["stratum"] == "all"
                    and r["measure"] == "end"
                    and r["component"] == comp
                )
                if curve:
                    ax.plot(
                        *zip(*curve),
                        marker=".",
                        lw=2 if model == selected else 1,
                        label=model.replace("_", " "),
                    )
            ax.set(
                yscale="symlog",
                xlabel="Executed commands",
                ylabel=f"p95 {comp.replace('_', ' ')}",
                title=f"{distribution.capitalize()}  ·  {comp.split('_')[0]}",
            )
            ax.grid(alpha=0.25)
    axes[-1, 0].legend(fontsize=7)
    fig.savefig(out / "forecast_horizons.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(12, 4), layout="constrained")
    for i, comp in enumerate(COMPONENTS):
        ax = axes[i]
        for m in sorted(
            set(ready["protocol"]["B_panel"])
            | {ready["protocol"]["K"] + ready["protocol"]["H"]}
        ):
            series = sorted(
                (r["level"], r["p95"])
                for r in rows
                if r["horizon"] == m
                and r["model"] == selected
                and r["component"] == comp
                and r["stratum"] == "requested_magnitude"
                and r["distribution"] == "perturbed"
                and r["measure"] == "end"
            )
            if series:
                ax.plot(*zip(*series), ".-", label=f"{m} commands")
        ax.set(
            xlabel="Requested prefix offset (px)",
            ylabel=f"p95 {comp.replace('_', ' ')}",
        )
        ax.grid(alpha=0.25)
    axes[0].legend(fontsize=8)
    fig.suptitle(f"{selected} on physically executed perturbed prefixes")
    fig.savefig(out / "perturbation_accuracy.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(12, 4), layout="constrained")
    for ax, comp in zip(axes, ("translation", "rotation", "block"), strict=True):
        points = [
            r
            for r in sens
            if r["model"] == selected
            and r["component"] == comp
            and r["regime"] == "sustained"
            and r["median_cosine"] is not None
        ]
        epsilons = ready["protocol"]["gate"]["sensitivity_epsilons"]
        for b, k, orig in sorted({(r["B"], r["kind"], r["origin"]) for r in points}):
            values = {
                r["epsilon"]: r["median_cosine"]
                for r in points
                if (r["B"], r["kind"], r["origin"]) == (b, k, orig)
            }
            ax.plot(
                epsilons,
                [values.get(e, np.nan) for e in epsilons],
                ".-",
                label=f"B{b} {k} {orig}",
            )
        ax.set_xticks(epsilons)
        ax.set_xlim(min(epsilons) - 0.65, max(epsilons) + 0.65)
        if not points:
            ax.text(
                0.5,
                0.4,
                "No nonzero sustained-contact responses",
                ha="center",
                transform=ax.transAxes,
                fontsize=8,
            )
        ax.axhline(
            ready["protocol"]["gate"]["median_cosine"], ls="--", color="grey", lw=1
        )
        ax.set(
            xlabel="Centered perturbation (px)",
            ylabel="Median JVP cosine",
            title=comp.capitalize(),
            ylim=(-1.05, 1.05),
        )
    if axes[0].lines[:-1]:
        axes[0].legend(fontsize=6, ncol=2)
    fig.suptitle(
        "Sustained contact · nonzero physical responses only · gaps indicate missing or near-zero evidence"
    )
    fig.savefig(out / "physical_responses.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(9, 4), layout="constrained")
    for model in ev["variants"]:
        curve = checked(out.parent / model / "fit.json")["curve"]
        for ax, name in zip(axes, ("train/loss", "validation/loss"), strict=True):
            pts = [(r["step"], r[name]) for r in curve if name in r]
            if pts:
                ax.plot(*zip(*pts), ".-", label=model)
            ax.set(xlabel="Optimizer updates", ylabel=name, yscale="log")
            ax.legend()
    fig.savefig(out / "learning_curves.png", dpi=150)
    plt.close(fig)


def _track_report(dest, ready, selected, forecasts):
    from rechunk.geometric.tracking import track_fit

    model = ready["selected_model"]
    config = {
        "checkpoint": ready["checkpoint_hash"],
        "contract": ready["contract"],
        "domain": ready["domain"],
        "selected_model": model,
        "calibration": ready["protocol"]["gate"],
        "evaluation": ready["evaluation"],
    }
    metrics = {}
    for b, item in ready["by_B"].items():
        metrics[f"B{b}/admissible"] = int(item["status"] == "passed")
        for status, n in item["check_counts"].items():
            metrics[f"B{b}/{status}"] = n
        for scope, check in item["checks"].items():
            for key in (
                "origins",
                "groups",
                "joint_rate",
                "median_cosine",
                "median_relative",
            ):
                if check.get(key) is not None:
                    metrics[f"B{b}/{scope}/{key}"] = check[key]
    h = ready["protocol"]["K"] + ready["protocol"]["H"]
    for row in forecasts:
        if row["horizon"] == h and row["measure"] == "end" and row["stratum"] == "all":
            metrics[
                f"h{h}/{row['model']}/{row['distribution']}/p95_{row['component']}"
            ] = row["p95"]
    files = {
        f"plots/{key}": dest / (key + ".png")
        for key in (
            "forecast_horizons",
            "physical_responses",
            "perturbation_accuracy",
            "learning_curves",
        )
    }
    files.update({f"videos/{key}": dest / (key + ".mp4") for key, _ in selected})
    with track_fit(
        dest,
        job_type="world-model-readiness",
        name=f"physical-readiness-{model}",
        config=config,
        total=None,
        signature=ready["checksum"],
        step_metric="screen",
    ) as log:
        log.log(0, metrics, media=files)
        log.summary(
            {
                "selected_model": model,
                "checkpoint_hash": ready["checkpoint_hash"],
                "admitted_horizons": sum(
                    v["status"] == "passed" for v in ready["by_B"].values()
                ),
            }
        )


def render_model_report(out, *, track=False):
    out = Path(out)
    ev = checked(out / "development_evaluation.json")
    ready = checked(out / "world_model_readiness.json")
    if (
        ready["evaluation"] != ev["checksum"]
        or file_hash(out / "forecasts.npz") != ev["arrays_sha256"]
    ):
        raise ValueError("Report parents disagree")
    dest = out / "report"
    dest.mkdir(exist_ok=True)
    fs = _forecasts(ev, ready)
    sens = _sensitivities(ev)
    _write_csv(dest / "forecast_metrics.csv", fs)
    _write_csv(dest / "sensitivity_metrics.csv", sens)
    _plots(dest, fs, sens, ready, ev)
    model = ready["selected_model"]
    h = ready["protocol"]["K"] + ready["protocol"]["H"]
    targets = [
        r
        for r in ev["scores"]
        if r["model"] == model
        and r["distribution"] in ("perturbed", "contact_balanced", "interpolation")
        and r["horizon"] == h
    ]
    if not targets:
        targets = [
            r
            for r in ev["scores"]
            if r["model"] == model
            and r["distribution"] == "recorded"
            and r["horizon"] == h
        ]
    targets.sort(
        key=lambda r: (
            np.max(
                np.asarray(r["end"], float) / ready["protocol"]["gate"]["endpoint_caps"]
            ),
            r["id"],
        )
    )
    selected = []
    if targets:
        selected = [
            (
                "fixed_random",
                min(targets, key=lambda r: stream("fixed-media", r["id"])),
            ),
            *[
                (name, targets[int((len(targets) - 1) * q)])
                for q, name in ((0.5, "median"), (0.9, "high"), (1.0, "worst"))
            ],
        ]
    meta = {
        r["id"]: dict(r, contact_sensor=ev.get("contact_sensor"))
        for r in ev["media_cases"]
    }
    with np.load(out / "forecasts.npz", allow_pickle=False) as arrays:
        for name, r in selected:
            case = r["id"]
            movie(
                dest / (name + ".mp4"),
                trajectory_frames(
                    meta[case],
                    arrays[case + "_truth"],
                    arrays[case + "_" + model],
                    arrays[case + "_actions"],
                ),
            )
    selections = {name: r["id"] for name, r in selected}
    write_json(
        dest / "media_selection.json",
        {
            "selected": selections,
            "horizon": h,
            "rule": "p0.50/p0.90/max by worst component divided by its endpoint cap, and separately fixed hash",
        },
    )
    lines = [
        "# Push-T world-model development",
        "",
        f"Selected model **{model}**. Checkpoint `{ready['checkpoint']}`, SHA-256 `{ready['checkpoint_hash']}`.",
        "",
        ready["selection_rule"],
        "",
        (
            f"Contact cohorts use independently replayed pusher–T collision pairs. Physical audit `{ev['contact_audit']}`."
            if ev.get("contact_sensor") == "pusher_T"
            else "This preliminary report uses aggregate collision callbacks that can include wall interactions. Object-contact admission requires the separate paired-collision audit."
        ),
        "",
        "| B | Required horizons | Decision | Passed / failed / insufficient checks |",
        "|---:|---|---|---|",
    ]
    for b, r in ready["by_B"].items():
        nums = [
            str(r["check_counts"].get(k, 0))
            for k in ("passed", "failed", "insufficient_evidence")
        ]
        lines.append(
            f"| {b} | {r['required_horizons']} | **{r['status']}** | {' / '.join(nums)} |"
        )
    lines += [
        "",
        "## Error at the end of the learner prefix plus target chunk",
        "",
        f"Endpoint p95 after {h} commands, with equal weight per family and origin. Each tuple is pusher px, block px, and shortest angle in degrees.",
        "",
    ]
    for dist in ("recorded", "perturbed", "interpolation", "contact_balanced"):
        cells = [
            next(
                (
                    r
                    for r in fs
                    if r["model"] == model
                    and r["distribution"] == dist
                    and r["horizon"] == h
                    and r["stratum"] == "all"
                    and r["measure"] == "end"
                    and r["component"] == c
                ),
                None,
            )
            for c in COMPONENTS
        ]
        if all(cells):
            lines.append(
                f"- {dist}: {', '.join(format(r['p95'], '.3g') for r in cells)} ({cells[0]['origins']} origins, {cells[0]['groups']} groups)."
            )
    lines += [
        "",
        "## Physical response at the correction endpoint",
        "",
        "Recorded origins, direct edits, sustained contact. Translation and rotation are also tabulated separately in the CSV. The table shows nonzero combined block responses at the smallest and largest declared perturbations. The switch column gives the family-weighted fraction of cases whose positive and negative endpoints both satisfy the native caps.",
        "",
        "| B | Epsilon (px) | Active origins / families | Near-zero rows | Median cosine | Median relative error | Switch joint pass |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    limits = ready["protocol"]["gate"]["sensitivity_epsilons"]

    def fmt(x):
        return "—" if x is None else format(x, ".3g")

    for b, decision in ready["by_B"].items():
        for eps in sorted({min(limits), max(limits)}):
            stable = decision["checks"][f"stable/action/eps{eps:g}/block"]
            switch = decision["checks"][f"switch/action/eps{eps:g}"]
            fraction = fmt(switch["joint_rate"])
            lines.append(
                f"| {b} | {eps:g} | {stable['origins']} / {stable['groups']} | {stable['near_zero_count']} | {fmt(stable['median_cosine'])} | {fmt(stable['median_relative'])} | {fraction} ({switch['origins']} origins) |"
            )
    lines += [
        "",
        f"Autodiff checks on selected weights passed {sum(r['passed'] for r in ev['implementation'][model]['rows'])} of {len(ev['implementation'][model]['rows'])} history/command directions. Physical derivatives are judged against the independently executed branches above.",
        "",
        "## Baselines on identical perturbed commands",
        "",
        "| Predictor | Pusher p95 (px) | Block p95 (px) | Angle p95 (deg) |",
        "|---|---:|---:|---:|",
    ]
    for name in sorted({r["model"] for r in fs}):
        rows = {
            r["component"]: r
            for r in fs
            if r["model"] == name
            and r["distribution"] == "perturbed"
            and r["measure"] == "end"
            and r["stratum"] == "all"
            and r["horizon"] == h
        }
        if len(rows) == 3:
            lines.append(
                f"| {name} | "
                + " | ".join(fmt(rows[c]["p95"]) for c in COMPONENTS)
                + " |"
            )
    lines += [
        "",
        f"[Per-horizon errors and tails](forecast_metrics.csv) · [Physical response strata](sensitivity_metrics.csv) · [Every gate decision](../world_model_readiness.json). Catastrophic counts are raw rows above {ready['protocol']['gate']['catastrophic_multiplier']:g} times the corresponding component cap. Gate intervals resample independent families. One-sided physical responses, contact timing and implementation FD errors are saved in the evaluation JSON.",
        "",
        f"The physical-response audit includes {len(ev['responses'][model])} complete branches and {len(ev['unavailable'])} unavailable sampling attempts. Counts include repeated scales on the same origin. Development selection uses no final test trajectory.",
        "",
        "## Next experiment",
        "",
        "Verify timing and replay residuals in the source compatibility report first. Inspect missing groups and native contact cohorts before increasing training. Compare the two validation curves and fixed videos to distinguish undertrained fits from errors concentrated at contact switches. A persistent error for nearly identical histories under matched commands motivates a separate observability study. The short workflow cannot identify a causal limit on model accuracy.",
        "",
        "## Media",
        "",
        *[f"- [{name}](./{name}.mp4), case `{row['id']}`." for name, row in selected],
    ]
    (dest / "readiness.md").write_text("\n".join(lines) + "\n")
    if track:
        _track_report(dest, ready, selected, fs)
    return dest / "readiness.md"
