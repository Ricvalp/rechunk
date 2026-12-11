"""Rebuild correction coverage, solver work and physical audit figures from saved results."""

import csv
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from rechunk.artifacts import write_json
from rechunk.geometric.protocol import checked
from rechunk.reporting.trajectory_forecasts import _block_vertices


def render_teacher_report(run, *, diagnostic=False):
    base = Path(run) / ("diagnostic" if diagnostic else "production")
    selection = checked(base / "pilot" / "selection.json")
    out = base / "teacher_report"
    out.mkdir(parents=True, exist_ok=True)
    records = []
    result_counts = []
    example = None
    example_B = selection["selected_B"]
    if example_B is None:
        example_B = min(
            (int(b) for b, v in selection["by_B"].items() if v["status"] == "evaluated"),
            default=None,
        )
    for stage in ("pilot", "augmentation"):
        source = base / stage
        for ip in sorted(source.glob("B*/index.json"), key=lambda p: int(p.parent.name[1:])):
            ix = checked(ip)
            if diagnostic != ix["diagnostic"]:
                raise ValueError("Mixed teacher diagnostic scope")
            for m, stat in ix["methods"].items():
                a = stat["audit_counts"]
                n = stat["audited"]
                examples = []
                for cid, h in stat["audit_hashes"].items():
                    p = ip.parent / "audit" / m / (cid + ".json")
                    v = checked(p)
                    if h != v["checksum"]:
                        raise ValueError("Physical audit checksum differs from teacher index")
                    if "unchanged" in v["branches"] and "expert" in v["branches"]:
                        examples.append((cid, p))
                for category, key in [
                    ("solver", "solver_statuses"),
                    ("rejection", "rejection_reasons"),
                    ("physical_audit", "audit_statuses"),
                ]:
                    result_counts.extend(
                        dict(
                            stage=stage,
                            B=ix["B"],
                            method=m,
                            category=category,
                            outcome=reason,
                            count=count,
                        )
                        for reason, count in stat[key].items()
                    )
                severity = [v for v in stat["all_severity_px"] if v is not None]
                accepted_severity = [v for v in stat["accepted_severity_px"] if v is not None]
                if (
                    examples
                    and example is None
                    and m == "continuation"
                    and stage == "pilot"
                    and ix["B"] == example_B
                ):
                    example = sorted(examples)[0][1]
                records.append(
                    dict(
                        stage=stage,
                        B=ix["B"],
                        method=m,
                        attempts=stat["attempts"],
                        accepted=stat["accepted"],
                        fraction_accepted=stat["coverage"],
                        median_severity_px=float(np.median(severity)) if severity else None,
                        accepted_median_severity_px=float(np.median(accepted_severity))
                        if accepted_severity
                        else None,
                        audited=n,
                        physically_useful=a["physical_useful"],
                        relevant_prefixes=a["deployment_relevant"],
                        native_simulator_steps=stat["physical_native_steps"],
                        model_transitions=stat["total_model_transitions"],
                        solver_wall_seconds=stat["solver_work"].get("wall_seconds", 0.0),
                    )
                )
    write_json(
        out / "outcomes.json",
        dict(selection=selection, diagnostic=diagnostic, rows=records, counts=result_counts),
    )
    if not records:
        (out / "report.md").write_text(
            f"# Geometric teacher\n\nHorizon selection returned `{selection['status']}`. No horizon entered the solve pilot.\n"
        )
        return out
    with (out / "outcomes.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=records[0])
        writer.writeheader()
        writer.writerows(records)
    with (out / "outcome_counts.csv").open("w") as f:
        writer = csv.DictWriter(
            f, fieldnames=["stage", "B", "method", "category", "outcome", "count"]
        )
        writer.writeheader()
        writer.writerows(result_counts)
    fig, axes = plt.subplots(1, 3, figsize=(11.8, 3.8), layout="constrained")
    colors = ["#09608e", "#bc542e"]
    for j, m in enumerate(("continuation", "direct")):
        rows = [r for r in records if r["stage"] == "pilot" and r["method"] == m]
        bs = [r["B"] for r in rows]
        for ax, vals in zip(
            axes,
            (
                [r["fraction_accepted"] for r in rows],
                [r["physically_useful"] / r["audited"] if r["audited"] else np.nan for r in rows],
                [r["model_transitions"] / r["attempts"] for r in rows],
            ),
            strict=True,
        ):
            ax.plot(np.asarray(bs) + (j - 0.5) * 0.17, vals, marker="o", color=colors[j], label=m)
            ax.set(xticks=bs, xlabel="Corrective commands B")
            ax.spines[["top", "right"]].set_visible(False)
    axes[0].set(
        ylabel="Fraction of all attempted queries",
        title="Accepted model labels",
        ylim=(-0.05, 1.05),
    )
    axes[1].set(
        ylabel="Fraction of preselected audits", title="Physical benefit", ylim=(-0.05, 1.05)
    )
    axes[2].set(ylabel="Mean forward transitions / query", title="Total model work")
    axes[0].legend(frameon=False)
    fig.suptitle("Development-only teacher diagnostic" if diagnostic else "Geometric teacher pilot")
    fig.savefig(out / "coverage_and_work.png", dpi=160)
    plt.close(fig)
    extra = ""
    if example is not None:
        audit = checked(example)
        r = checked(example.parents[2] / "continuation" / example.name)
        if r["id"] != audit["id"]:
            raise ValueError("Teacher and physical audit IDs differ")
        K, B = r["K"], r["B"]
        fig, (scene, drift) = plt.subplots(1, 2, figsize=(10, 4.7), layout="constrained")
        ref = np.asarray(audit["branches"]["expert"]["obs"])
        palette = {"expert": "#3f4a54", "unchanged": "#bc542e", "corrected": "#008768"}
        for k in ("expert", "unchanged", "corrected"):
            if k not in audit["branches"]:
                continue
            obs = np.asarray(audit["branches"][k]["obs"])
            color = palette[k]
            scene.plot(obs[:, 0], obs[:, 1], color=color, label=k, lw=1.8)
            scene.scatter(obs[0, 0], obs[0, 1], color=color, marker="o", s=18)
            if len(obs) > K + B:
                pts = _block_vertices(obs[K + B : K + B + 1])[0]
                scene.fill(pts[:, 0], pts[:, 1], edgecolor=color, facecolor="none", lw=1.5)
            if len(obs) > K:
                scene.scatter(obs[K, 0], obs[K, 1], marker="x", c=color, s=32)
                if k != "expert":
                    end = min(len(obs), len(ref))
                    err = np.linalg.norm(obs[K:end, 2:4] - ref[K:end, 2:4], axis=1)
                    drift.plot(np.arange(len(err)), err, color=color, label=k, lw=1.8)
        scene.legend(frameon=False)
        scene.set_aspect("equal")
        scene.invert_yaxis()
        scene.set(
            xlabel="Arena x (px)", ylabel="Arena y (px)", title="Pusher paths and endpoint T poses"
        )
        drift.axvline(B, c=".38", ls=":", lw=1.2, label="rejoin deadline")
        drift.legend(frameon=False)
        drift.set(
            xlabel="Commands since learner query",
            ylabel="Block-origin error (px)",
            title="Distance to the physical expert branch",
        )
        heading = "Accepted" if audit["accepted"] else "Rejected"
        fig.suptitle(
            f"{heading} continuation attempt · demo {r['episode_id']} · t={r['q'] - K}, K={K}, B={B}"
        )
        fig.savefig(out / "physical_example.png", dpi=160)
        plt.close(fig)
        extra = (
            f"\nThe lexicographically first independently audited candidate at displayed B={example_B} was `{audit['id']}`. "
            f"Audit status was `{audit['status']}`. The example shows actual simulator states. Lines in the arena trace the pusher, x marks the query, and each T outline is the block pose at the rejoin deadline. "
            f"Stored rejection reasons were `{', '.join(audit['reasons']) or 'none'}`.\n"
        )
    (out / "report.md").write_text(
        "# Geometric teacher\n\n"
        f"Scope is `{'diagnostic' if diagnostic else 'production'}`. Selection returned `{selection['status']}` with B = {selection['selected_B']}. "
        "The CSV separates pilot and augmentation, with denominators for both numerical acceptance and physical usefulness. "
        "A missing bounded candidate cannot count as a physical benefit. Model transition counts include support checks and both numerical and post-solve replays. "
        "Solver wall time excludes the independent simulator audit. The student executes K commands before replanning. The audit evaluates the complete B-command correction.\n"
        + extra
        + "\n## Pilot solver outcomes\n\n| B | Method | Solver status | Queries |\n|---:|---|---|---:|\n"
        + "".join(
            f"| {r['B']} | {r['method']} | `{r['outcome']}` | {r['count']} |\n"
            for r in result_counts
            if r["stage"] == "pilot" and r["category"] == "solver"
        )
        + "\nThe rejection and physical-audit counts are in `outcome_counts.csv`. A query can violate several acceptance checks.\n"
    )
    return out
