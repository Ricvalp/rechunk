"""Rebuild paired policy comparison plots and videos from immutable numerical results."""

import csv
from collections import defaultdict
from html import escape

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from rechunk.artifacts import digest, write_json
from rechunk.geometric.protocol import checked
from rechunk.visualization.media import frame, movie, panel


def _mean(values):
    values = [v for v in values if v is not None]
    return float(np.mean(values)) if values else None


def render_policy_report(run, *, diagnostic=False, split="development"):
    base = run / "diagnostic" if diagnostic else run
    directory = base / "evaluation" / split
    index = checked(directory / "index.json")
    protocol = checked(directory / "perturbations.json")
    if (
        index["protocol"] != protocol["checksum"]
        or protocol["data_ids"] != checked(run / "plan.json")["data_ids"]
    ):
        raise ValueError("Mismatched report parents")
    out = base / "report" / split
    out.mkdir(parents=True, exist_ok=True)
    by = defaultdict(list)
    pairs = defaultdict(dict)
    metadata = {}
    comparisons = {}
    phases = defaultdict(list)
    for entry in index["cases"]:
        path = directory / entry["path"]
        row = checked(path)
        if row["checksum"] != entry["checksum"]:
            raise ValueError(f"Changed policy case {path}")
        c = row["case"]
        key = c["id"]
        metadata[key] = c
        small = {
            k: v
            for k, v in row.items()
            if k
            not in (
                "poses",
                "steps",
                "issued",
                "intended",
                "nominal",
                "requested_offsets",
                "coverage",
                "contact",
                "calls",
                "applied_offsets",
            )
        }
        comparisons[(row["seed"], key, row["condition"])] = small
        by[(row["seed"], row["condition"], c["mode"], c["magnitude"])].append(small)
        phases[
            (
                row["seed"],
                row["condition"],
                c["mode"],
                c["domain"],
                c["phase"],
                c["magnitude"],
            )
        ].append(small)
        pairs[(row["seed"], c["id"])][row["condition"]] = path
    summary = []
    for (seed, condition, mode, mag), rows in sorted(by.items()):
        valid = [
            r for r in rows if r["exposure"] == ("nominal" if mag == 0 else "full")
        ]
        control = "fm_single_demo_unchanged"
        delta = []
        for r in valid:
            rr = comparisons.get((seed, r["case"]["id"], control))
            if rr and (
                rr["exposure"] == r["exposure"]
                and r["recovered"] is not None
                and rr["recovered"] is not None
            ):
                delta.append(int(r["recovered"]) - int(rr["recovered"]))
        summary.append(
            {
                "seed": seed,
                "condition": condition,
                "mode": mode,
                "magnitude": mag,
                "n": len(rows),
                "fully_exposed_or_nominal": len(valid),
                "partial": sum(r["exposure"] == "partial" for r in rows),
                "unexposed": sum(r["exposure"] == "unexposed" for r in rows),
                "unreplayable": sum(r["unreplayable"] for r in rows),
                "timeouts": sum(bool(r.get("timeout")) for r in rows),
                "completion": _mean(r.get("success") for r in valid),
                "all_available_completion": _mean(r.get("success") for r in rows),
                "recoveries": sum(r.get("recovered") is True for r in valid),
                "recovery": _mean(r.get("recovered") for r in valid),
                "recovery_censored": sum(r.get("censored", True) for r in valid),
                "mean_confirmed_ticks": _mean(r.get("recovery_steps") for r in valid),
                "mean_final_coverage": _mean(r.get("final_coverage") for r in valid),
                "mean_episode_max_coverage": _mean(
                    r.get("max_coverage") for r in valid
                ),
                "mean_post_max_coverage": _mean(
                    r.get("post_max_coverage") for r in valid
                ),
                "mean_post_final_coverage": _mean(
                    r.get("post_final_coverage") for r in valid
                ),
                "paired_to_unchanged": len(delta),
                "paired_recovery_delta": _mean(delta),
            }
        )
    write_json(out / "rates.json", summary)
    with (out / "rates.csv").open("w") as f:
        if summary:
            w = csv.DictWriter(f, fieldnames=summary[0].keys())
            w.writeheader()
            w.writerows(summary)
    with (out / "phase-outcomes.csv").open("w") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "seed",
                "condition",
                "mode",
                "domain",
                "phase",
                "offset_px",
                "scheduled",
                "full_or_nominal",
                "recovery_fraction",
                "task_completion_fraction",
                "mean_confirmed_ticks",
            ]
        )
        for key, rows in sorted(phases.items()):
            ok = [
                r
                for r in rows
                if r["exposure"] == ("nominal" if key[-1] == 0 else "full")
            ]
            writer.writerow(
                [
                    *key,
                    len(rows),
                    len(ok),
                    _mean(r.get("recovered") for r in ok),
                    _mean(r.get("success") for r in ok),
                    _mean(r.get("recovery_steps") for r in ok),
                ]
            )
    fig, axes = plt.subplots(2, 3, figsize=(14, 7), layout="constrained")
    conditions = sorted({r["condition"] for r in summary})
    colors = plt.get_cmap("tab10")
    for mode, axrow in zip(("matched", "closed_loop"), axes, strict=False):
        for metric, ax in zip(
            ("recovery", "completion", "mean_confirmed_ticks"), axrow, strict=False
        ):
            for i, cond in enumerate(conditions):
                rows = [
                    r
                    for r in summary
                    if r["condition"] == cond
                    and r["mode"] == mode
                    and r[metric] is not None
                ]
                for j, seed in enumerate(sorted({r["seed"] for r in rows})):
                    group = sorted(
                        [r for r in rows if r["seed"] == seed],
                        key=lambda r: r["magnitude"],
                    )
                    ax.plot(
                        [r["magnitude"] for r in group],
                        [r[metric] for r in group],
                        ".-",
                        c=colors(i % 10),
                        alpha=0.75,
                        label=(
                            cond.removeprefix("fm_single_demo").lstrip("_")
                            or "demo only"
                        )
                        if j == 0
                        else None,
                    )
            ax.set(
                title=f"{mode.replace('_', ' ')} · {metric.replace('_', ' ')}",
                xlabel="Target offset (px)",
            )
            if metric != "mean_confirmed_ticks":
                ax.set_ylim(-0.03, 1.03)
            else:
                ax.set_ylabel("Ticks after intervention, observed recoveries")
            if not ax.lines:
                ax.text(
                    0.5,
                    0.5,
                    "No confirmed recoveries"
                    if metric == "mean_confirmed_ticks"
                    else "No eligible exposures",
                    transform=ax.transAxes,
                    ha="center",
                    va="center",
                    color="0.35",
                    fontsize=9,
                )
                ax.set_xlim(
                    min(protocol["settings"]["magnitudes"]) - 1,
                    max(protocol["settings"]["magnitudes"]) + 1,
                )
            if split == "final":
                ax.axvspan(
                    max(protocol["settings"]["magnitudes"]) + 0.5,
                    max(protocol["settings"]["extrapolation_magnitudes"]) + 0.5,
                    color="0.8",
                    alpha=0.2,
                    label="extrapolation",
                )
            ax.grid(alpha=0.2)
    if axes[0, 0].lines:
        axes[0, 0].legend(fontsize=7)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"policy-outcomes.{ext}", dpi=140)
    plt.close(fig)
    reference = np.asarray(protocol["reference_observations"])
    # Deterministic paired comparisons chosen independently of outcomes.
    media = []
    for mode in ("closed_loop", "matched"):
        selected = [
            (key, entries)
            for key, entries in pairs.items()
            if metadata[key[1]]["mode"] == mode and metadata[key[1]]["magnitude"] > 0
        ]
        if not selected:
            continue
        key, entries = min(
            selected,
            key=lambda item: (
                item[0][0],
                digest(
                    {
                        k: v
                        for k, v in metadata[item[0][1]].items()
                        if k not in ("id", "mode")
                    }
                ),
            ),
        )
        names = [
            n
            for n in (
                "fm_single_demo",
                "fm_single_demo_unchanged",
                "fm_single_demo_continuation",
                "fm_single_demo_direct",
            )
            if n in entries
        ]
        rows = [checked(entries[n]) for n in names]
        rows = [r for r in rows if r["poses"]]
        if not rows:
            continue

        def frames(rows=rows, mode=mode, key=key):
            for i in range(0, max(len(r["poses"]) for r in rows), 2):
                stop = len(reference) - 1
                tiles = [
                    panel(
                        "pusht",
                        "Recorded expert",
                        reference,
                        min(i, stop),
                        subtitle=f"last recorded pose at {stop}"
                        if i > stop
                        else "demonstrated motion",
                    )
                ]
                for r in rows:
                    index = min(i, len(r["poses"]) - 1)
                    tiles.append(
                        panel(
                            "pusht",
                            r["condition"].replace("fm_single_demo", "FM"),
                            r["poses"],
                            index,
                            reference=reference,
                            command=r["issued"][index - 1] if index else None,
                            subtitle="terminal hold"
                            if i >= len(r["poses"])
                            else "target offset active"
                            if r["case"]["t"]
                            < i
                            <= r["case"]["t"] + protocol["settings"]["pulse_len"]
                            else "native execution",
                        )
                    )
                yield frame(
                    tiles,
                    f"{split} · {mode} · seed {key[0]} · command {i}",
                    f"Offset {rows[0]['case']['magnitude']:g} px · intervention starts at {rows[0]['case']['t']} · green outline: goal T; green path: expert pusher",
                )

        dest = out / (mode + ".mp4")
        movie(dest, frames(), fps=5, preview=False)
        media.append(dest.name)
    title = (
        ("Diagnostic" if diagnostic else "Frozen policy")
        + " Push-T "
        + split
        + " comparison"
    )
    html = f"<html><meta charset='utf-8'><title>{title}</title><h1>{title}</h1><p>One source trajectory. Each curve uses one student seed. Magnitudes use full exposures or nominal controls. Recovery time conditions on confirmed recoveries. Counts and censored cases are in the table.</p><img width='100%' src='policy-outcomes.png'><p><a href='rates.csv'>Seed-level numerical results</a></p>"
    html += "".join(
        f"<h2>{escape(m)}</h2><video controls width='85%' src='{escape(m)}'></video>"
        for m in media
    )
    html += (
        "<a href='phase-outcomes.csv'>Domain and phase breakdown</a><p>Unavailable conditions: "
        + escape(str(index["unavailable"]))
        + "</p></html>"
    )
    (out / "index.html").write_text(html)
    return out / "index.html"
