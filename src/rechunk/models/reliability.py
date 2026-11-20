"""Episode-disjoint empirical spread/error calibration for the actual central predictor."""

import argparse
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from rechunk.artifacts import file_hash, read, write_json
from rechunk.data import Dataset
from .training import lineage


def _bin_spec(rows):
    spread = np.array([r[0] for r in rows])
    error = np.array([r[1] for r in rows])
    edges = np.quantile(spread, [1 / 3, 2 / 3])
    bins = np.searchsorted(edges, spread, side="right")
    # If essentially constant spread collapses a bin, fall back to the whole
    # episode-disjoint calibration sample for that bin.
    limits = [
        np.quantile(error[bins == i], 0.9) if (bins == i).sum() >= 8 else np.quantile(error, 0.9)
        for i in range(3)
    ]
    return edges, limits


def _stats(rows):
    grouped = defaultdict(list)
    by_case = {}
    for r in rows:
        grouped[r["episode_id"]].append(r["covered"])
        by_case[(r["case_id"], r["distribution"])] = True
    return {
        "comparisons": len(rows),
        "cases": len({k[0] for k in by_case}),
        "source_episodes": len(grouped),
        "episode_mean_coverage": float(np.mean([np.mean(v) for v in grouped.values()])),
        "case_pooled_coverage": float(np.mean([r["covered"] for r in rows])),
        "median_rms_error": float(np.median([r["error"] for r in rows])),
    }


def make_reliability(ds, cal_path, audit_index, out, final_records=None):
    c = read(cal_path)
    if c["dataset_hash"] != ds.dataset_hash or c["normalizer_hash"] != ds.norm_hash:
        raise ValueError("calibration incompatible with active dataset")
    rows = c.get("disagreement_validation", [])
    if not rows:
        return None

    @lru_cache(maxsize=None)
    def model(excluded_episode, horizon):
        fit = [
            (r["spread"][horizon - 1], r["central_error"][horizon - 1])
            for r in rows
            if r["episode_id"] != excluded_episode
        ]
        if len(fit) < 8:
            raise ValueError("too few episode-disjoint pairs for the declared three-bin rule")
        return _bin_spec(fit)

    points = []

    def add(source, eid, case, phase, dist, h, spread, error):
        edges, limits = model(eid, h)
        k = int(np.searchsorted(edges, spread, side="right"))
        bound = limits[k]
        points.append(
            {
                "source": source,
                "episode_id": eid,
                "case_id": case,
                "phase": phase,
                "horizon": h,
                "distribution": dist,
                "spread": float(spread),
                "error": float(error),
                "bin": k,
                "conditional_p90_error": float(bound),
                "covered": bool(error <= bound),
            }
        )

    for r in rows:
        for j, (s, e) in enumerate(zip(r["spread"], r["central_error"]), 1):
            add(
                "validation_recorded",
                r["episode_id"],
                f"e{r['episode_id']}-t{r['t']}",
                r["phase"],
                "expert",
                j,
                s,
                e,
            )
    if final_records is not None:
        state_file, spread_file = final_records
        state_cases = {r["case_id"]: r for r in read(state_file)}
        for row in read(spread_file):
            h = row["horizon"]
            if h > len(rows[0]["spread"]):
                continue
            case = state_cases[row["case_id"]]
            if (
                case["episode_id"] not in ds.split["test"]
                or row["episode_id"] != case["episode_id"]
            ):
                raise ValueError("expected aligned test forecast cases")
            # These jobs have the same fixed input windows and independent predictor histories.
            name = c["config"].get("central", "state")
            pred = ds.norm.obs(np.array(case["predictions"][name][h - 1]))
            truth = ds.norm.obs(np.array(case["truth"][h - 1]))
            add(
                "test_recorded",
                case["episode_id"],
                case["case_id"],
                case["phase"],
                "expert_test",
                h,
                row["metrics"]["disagreement_rms"],
                float(np.sqrt(np.mean((pred - truth) ** 2))),
            )
    for entry in read(audit_index):
        path = audit_index.parent / entry["file"]
        if file_hash(path) != entry["sha256"]:
            raise ValueError("audit case payload checksum changed")
        case = read(path)
        if case["status"] != "completed":
            continue
        if case["candidate"]["world_model_checkpoint_hash"] != c["central_hash"]:
            raise ValueError("audit central model differs from calibrated predictor")
        for dist, r in case["local"].items():
            if r.get("ensemble_rms") is None or r.get("predicted") is None:
                continue
            truth = ds.norm.obs(np.asarray(r["actual"]))
            central = ds.norm.obs(np.asarray(r["predicted"])[: len(truth)])
            errors = np.sqrt(((truth - central) ** 2).mean(-1))
            for j, (s, e) in enumerate(zip(r["ensemble_rms"], errors), 1):
                add(
                    "physical_" + case["source"],
                    case["episode_id"],
                    case["id"],
                    case["phase"],
                    dist,
                    j,
                    s,
                    e,
                )
    out.mkdir(exist_ok=True, parents=True)
    write_json(out / "observations.json", points)
    groups = defaultdict(list)
    phase_rows = defaultdict(list)
    for r in points:
        groups[(r["source"], r["distribution"], r["horizon"])].append(r)
        phase_rows[(r["source"], r["phase"], r["horizon"])].append(r)
    summary = [
        {"source": k[0], "distribution": k[1], "horizon": k[2], **_stats(v)}
        for k, v in sorted(groups.items())
    ]
    phases = [
        {"source": k[0], "phase": k[1], "horizon": k[2], **_stats(v)}
        for k, v in sorted(phase_rows.items())
    ]
    write_json(
        out / "summary.json",
        {
            **lineage(ds),
            "central_hash": c["central_hash"],
            "calibration_hash": file_hash(cal_path),
            "audit_index_hash": file_hash(audit_index),
            "case_count": len(read(audit_index)),
            "rule": "Exclude query source episode. On remaining validation cases, fit three equal-frequency spread bins per horizon. "
            "Use within-bin 90th percentile central observation RMS. Pool across bins if fewer than eight examples.",
            "distribution_horizons": summary,
            "phase_horizons": phases,
        },
    )
    levels = sorted({r["horizon"] for r in points})
    chosen_h = sorted(set([1, min(4, max(levels)), max(levels)]))
    fig, axes = plt.subplots(
        1, len(chosen_h), figsize=(4.3 * len(chosen_h), 3.8), layout="constrained", squeeze=False
    )
    dist_order = (
        ["expert", "expert_test", "F", "R", "optimizer"]
        if final_records is not None
        else ["expert", "F", "R", "optimizer"]
    )
    for ax, h in zip(axes[0], chosen_h):
        for dist in dist_order:
            rr = [r for r in points if r["distribution"] == dist and r["horizon"] == h]
            if rr:
                ax.scatter(
                    [r["spread"] for r in rr],
                    [r["error"] for r in rr],
                    label=dist,
                    alpha=0.58,
                    s=13,
                )
        ax.set(
            xlabel="Ensemble RMS spread",
            ylabel="Central normalized pose RMS error",
            title=f"Lead {h} commands",
        )
        ax.grid(alpha=0.18)
    axes[0, -1].legend(fontsize=8)
    fig.suptitle("Validation and physical forecast errors for the selected central model")
    for ext in ("pdf", "png"):
        fig.savefig(out / ("spread." + ext), dpi=150)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), layout="constrained")
    for dist in dist_order:
        for src in sorted({r["source"] for r in summary if r["distribution"] == dist}):
            series = [r for r in summary if r["source"] == src and r["distribution"] == dist]
            axes[0].plot(
                [r["horizon"] for r in series],
                [r["episode_mean_coverage"] for r in series],
                marker=".",
                label=f"{src}: {dist}",
            )
    for phase in sorted({r["phase"] for r in phases}):
        series = [
            r
            for r in phases
            if r["source"]
            == ("test_recorded" if final_records is not None else "validation_recorded")
            and r["phase"] == phase
        ]
        if series:
            axes[1].plot(
                [r["horizon"] for r in series],
                [r["episode_mean_coverage"] for r in series],
                marker=".",
                label=phase,
            )
    for ax, title in zip(
        axes, ["By natural command distribution", "Recorded commands by reference phase"]
    ):
        ax.axhline(0.9, color="gray", ls="--", label="nominal 90%")
        ax.set(
            xlabel="Native forecast horizon",
            ylabel="Episode-mean coverage",
            ylim=(-0.03, 1.04),
            title=title,
        )
        ax.grid(alpha=0.2)
        ax.legend(fontsize=7, ncols=2)
    for ext in ("pdf", "png"):
        fig.savefig(out / ("coverage." + ext), dpi=150)
    plt.close(fig)
    end = max(levels)
    final = [r for r in summary if r["horizon"] == end and r["distribution"] in dist_order]
    table = "".join(
        f"<tr><td>{r['source']}</td><td>{r['distribution']}</td><td>{r['comparisons']}</td>"
        f"<td>{r['source_episodes']}</td><td>{100 * r['episode_mean_coverage']:.1f}%</td><td>{r['median_rms_error']:.3g}</td></tr>"
        for r in final
    )
    (out / "index.html").write_text(
        '<!doctype html><html lang="en"><meta charset="utf-8"><title>Empirical forecast reliability</title>'
        "<style>body{font:16px system-ui;color:#173143;max-width:1000px;margin:2rem auto}img{width:100%}td,th{text-align:left;padding:.4em}</style>"
        f"<h1>{ds.task} · empirical forecast reliability</h1><p>The central teacher generated each point forecast. Each ensemble member propagated "
        "the same commands from the real anchor through its own predicted history. At each horizon we used validation episodes to estimate the "
        "90th percentile central error within three spread bins. We excluded the query’s source episode when fitting each bin and percentile. "
        "Conditional coverage is an empirical measurement on the indicated cohort. An envelope can fail on coherent shared modeling errors.</p>"
        f"<h2>Coverage after {end} issued commands</h2><table><tr><th>Source</th><th>Commands</th><th>Measured</th><th>Episodes</th>"
        f"<th>Episode-mean coverage</th><th>Median error</th></tr>{table}</table>"
        "<p>Each source episode contributes equally in coverage averages. Each physical case contributes one endpoint per command distribution "
        "and horizon when reached. Distributions sharing a physical starting case remain paired. Source A denotes verified demonstration replay. "
        "Source B uses a separate baseline rollout aligned to a nearby reference before execution. The development references can overlap validation episodes.</p>"
        '<img src="spread.png" alt="Central error against ensemble spread at three horizons"><a href="spread.pdf">Export figure</a>'
        '<img src="coverage.png" alt="Coverage by horizon, distribution and phase"><a href="coverage.pdf">Export figure</a>'
        '<p><a href="summary.json">Coverage, denominators and provenance</a> · <a href="observations.json">All case measurements</a></p></html>'
    )
    return out / "index.html"


def main():
    from rechunk.runner import Run

    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", required=True, type=Path)
    opts = parser.parse_args()
    run = Run(opts.plan)
    if (
        run.final
        and read(run.plan_path.parent / "frozen.json")["config_hash"] != run.plan["config_hash"]
    ):
        raise ValueError("confirmation requires its matching development freeze receipt")
    for job in run.jobs.values():
        if job["kind"] != "audit" or run.record(job["id"])["status"] != "completed":
            continue
        prefix = job["id"].rsplit("/", 1)[0]
        ds = Dataset.open(run.root, job["task"], run.c.get("train_limit"))
        out = run.root / "reports" / run.run_id / prefix / "reliability"
        fc = None
        if run.final:
            central = run.c.get("central", "state")
            sp = run.output(prefix + "/recorded-" + central, "scores")
            en = run.output(prefix + "/recorded-ensemble", "scores")
            a, b = read(sp)[central], read(en)["ensemble"]
            if (
                a["split"] != "test"
                or b["split"] != "test"
                or a["central_hash"] != file_hash(run.output(prefix + "/wm-" + central, "model"))
            ):
                raise ValueError("wrong final forecast model or split")
            fc = (sp.parent / central / a["cases_file"], en.parent / "ensemble" / b["metrics_file"])
        result = make_reliability(
            ds,
            run.root / "calibration" / run.run_id / prefix / "teacher_calibration.json",
            run.output(job["id"], "cases"),
            out,
            final_records=fc,
        )
        if result:
            print(result, flush=True)


if __name__ == "__main__":
    main()
