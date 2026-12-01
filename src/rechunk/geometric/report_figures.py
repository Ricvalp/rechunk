"""Publication figures from compact numerical records and selected physical traces."""

import hashlib
import textwrap
from collections import Counter, defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PALETTE = {
    "continuation": "#007c82",
    "direct": "#b95d20",
    "geodesic": "#6c4a9d",
    "one_shot": "#ae3f5a",
    "ccil_block_disturbed_action": "#4568a0",
    "unchanged_at_continuation": "#748b57",
    "unchanged": "#748b57",
    "demo": "#26496c",
}


def color(name):
    if name in PALETTE:
        return PALETTE[name]
    return plt.get_cmap("tab20")(int(hashlib.sha256(name.encode()).hexdigest()[:6], 16) % 20)


def short(name):
    return (
        name.replace("ccil_block_disturbed_action", "CCIL block")
        .replace("unchanged_at_continuation", "unchanged")
        .replace("_", " ")
    )


def empty(ax, message):
    ax.text(
        0.5,
        0.52,
        textwrap.fill(message, width=36),
        fontsize=9,
        transform=ax.transAxes,
        ha="center",
        va="center",
        wrap=True,
        color="#506071",
    )
    ax.set_xticks([])
    ax.set_yticks([])


def finite(v):
    return v is not None and np.isfinite(v)


def save(fig, out, name):
    fig.savefig(out / f"{name}.png", dpi=145, bbox_inches="tight")
    fig.savefig(
        out / f"{name}.pdf", bbox_inches="tight", metadata={"CreationDate": None, "ModDate": None}
    )
    plt.close(fig)
    return name


def _cohorts(rows, config):
    return [
        r
        for r in rows
        if r["stage"] == "screen"
        and r["family"] == "fm"
        and abs(r["radius"] - config["edit_radius"]) < 1e-8
        and (r.get("sigma") is None or np.isclose(r["sigma"], config.get("ccil_sigma", 0.05)))
        and r["method"] != "unchanged_at_continuation"
    ]


def teacher_figures(out, records, config):
    rows = _cohorts(records, config)
    groups = defaultdict(list)
    for r in rows:
        groups[(r["kind"], r["B"], r["method"])].append(r)
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), layout="constrained")
    fig.suptitle("Development teacher screen · FM proposals", x=0.02, ha="left", weight="bold")
    ax, dev, work, fail = axes.ravel()
    cells = sorted({(k, b) for k, b, _ in groups})
    methods = sorted({m for _, _, m in groups})
    for j, m in enumerate(methods):
        x = []
        y = []
        for i, (k, b) in enumerate(cells):
            rr = groups.get((k, b, m), [])
            if rr:
                x.append(i + 0.09 * (j - (len(methods) - 1) / 2))
                y.append(np.mean([r["accepted"] for r in rr]))
        ax.scatter(x, y, label=short(m), color=color(m), s=27)
    ax.set_xticks(range(len(cells)), [f"{a}\nB{b}" for a, b in cells])
    ax.set_ylim(-0.04, 1.04)
    ax.set(title="Useful labels / all attempted queries", ylabel="Acceptance fraction")
    if methods:
        ax.legend(fontsize=7, ncol=2)
    if not groups:
        empty(ax, "No validation attempts were recorded")
    for m in methods:
        aligned = [
            r
            for r in rows
            if r["kind"] == "neural" and r["method"] == m and r["B"] == config.get("report_B", 4)
        ]
        rr = [r for r in aligned if finite(r["deviation"])]
        if rr and m != "ccil_block_disturbed_action":
            rr = sorted(rr, key=lambda r: r["deviation"])
            parts = np.array_split(np.arange(len(rr)), min(5, len(rr)))
            xx, yy = [], []
            for indices in parts:
                xx.append(np.mean([rr[i]["deviation"] for i in indices]))
                yy.append(np.mean([rr[i]["accepted"] for i in indices]))
            dev.plot(xx, yy, "o-", ms=4, color=color(m), label=short(m))
        if aligned:
            timed = sorted(
                (r["seconds"], int(r["accepted"])) for r in aligned if finite(r["seconds"])
            )
            if timed:
                times, achieved = zip(*timed, strict=True)
                work.step(
                    [0, *times],
                    [0, *(np.cumsum(achieved) / len(aligned))],
                    where="post",
                    color=color(m),
                    label=short(m),
                )
    dev.set(
        title=f"Neural B{config.get('report_B', 4)} · baseline prefix deviation",
        xlabel="Mean normalized query displacement",
        ylabel="Useful fraction",
        ylim=(-0.04, 1.04),
    )
    if not dev.lines:
        empty(dev, "No measured neural prefix deviations")
    work.set(
        title=f"Neural B{config.get('report_B', 4)} · cost across all attempts",
        xlabel="Recorded completion cost per query (seconds)",
        ylabel="Useful fraction",
        ylim=(-0.04, 1.04),
    )
    if not work.lines:
        empty(work, "No timed neural attempts")
    else:
        work.legend(fontsize=7)
    reasons = Counter(r["reason"] for r in rows if not r["accepted"])
    if reasons:
        names, counts = zip(*reasons.most_common(8), strict=True)
        fail.barh([short(x) for x in names][::-1], counts[::-1], color="#60768a")
        fail.set_xlabel("Attempts · mutually exclusive primary reason")
    else:
        empty(fail, "No primary rejection recorded")
    fail.set_title("Validation rejections at the primary edit radius")
    for axis in (ax, dev, work):
        axis.grid(axis="y", alpha=0.22)
    return save(fig, out, "teacher-screen")


def dynamics_figure(out, forecasts, task):
    keys = (
        ["angle_rad", "omega_rad_s"]
        if task == "pendulum_recovery"
        else ["pusher_px", "block_px", "angle_deg"]
    )
    fig, axes = plt.subplots(1, len(keys), figsize=(4.3 * len(keys), 3.7), layout="constrained")
    fig.suptitle(
        "Original validation forecasts · open-loop demonstration commands",
        x=0.02,
        ha="left",
        weight="bold",
    )
    for key, ax in zip(keys, axes, strict=True):
        for (kind, seed), vals in sorted(forecasts.items()):
            v = [x for x in vals if finite(x["mean"].get(key))]
            ax.plot(
                [x["horizon"] for x in v],
                [x["mean"][key] for x in v],
                "o-",
                ms=4,
                color=color(kind),
                label=f"{kind} · {seed}",
            )
        ax.set(
            xlabel="Native horizon (commands)",
            ylabel="Mean absolute error",
            title=key.replace("_", " "),
        )
        if ax.lines:
            ax.legend(fontsize=7)
            ax.set_yscale("symlog", linthresh=1e-11)
        else:
            empty(ax, "No validation forecasts saved")
    return save(fig, out, "world-models")


def solver_figure(out, examples):
    fig, axes = plt.subplots(2, 3, figsize=(12, 7), layout="constrained")
    r = examples.get("continuation")
    fig.suptitle(
        "Continuation · artificial deformation parameter s\n" + example_label(r),
        x=0.02,
        ha="left",
        weight="bold",
    )
    trace = (r or {}).get("solver") or {}
    nodes = []
    for saved in trace.get("trace", []):
        point = {**(saved.get("details") or {}), **saved}
        if "tangent_point_residual_inf" in point:
            point.setdefault("residual_inf", point["tangent_point_residual_inf"])
        nodes.append(point)
    if not nodes and trace.get("status") == "incompatible_direction" and "singular_values" in trace:
        nodes = [
            {
                **trace,
                "s": 0.0,
                "accepted": False,
                "residual_inf": trace.get("tangent_point_residual_inf"),
            }
        ]
    accepted = [p for p in nodes if p.get("accepted") and "U" in p and "s" in p]
    a, b, c, d, e, f = axes.flat
    for ax, key, title in (
        (a, "residual_inf", "Endpoint residual (infinity norm)"),
        (b, "compatibility_residual", "Directional compatibility residual"),
        (c, "ds", "Trial step in deformation parameter"),
    ):
        for ok, marker in ((True, "o"), (False, "x")):
            rr = [
                p
                for p in nodes
                if p.get("accepted") == ok and finite(p.get(key)) and finite(p.get("s"))
            ]
            if rr:
                ax.plot(
                    [p["s"] for p in rr],
                    [p[key] for p in rr],
                    marker,
                    ms=4,
                    label="accepted" if ok else "failed lift / rejected",
                    color="#007c82" if ok else "#ac4335",
                )
        threshold = (
            "compatibility_tolerance"
            if key == "compatibility_residual"
            else "endpoint_tolerance"
            if key == "residual_inf"
            else None
        )
        if threshold:
            values = [
                (p["s"], p.get(threshold, trace.get(threshold)))
                for p in nodes
                if finite(p.get("s")) and finite(p.get(threshold, trace.get(threshold)))
            ]
            if values:
                ax.plot(
                    *zip(*values, strict=True),
                    ".--",
                    lw=1,
                    ms=5,
                    color="#59646a",
                    label="Numerical threshold",
                )
        if ax.lines:
            ax.legend(fontsize=7)
        else:
            empty(
                ax,
                "No trial step before termination"
                if key == "ds"
                else "No values recorded before termination",
            )
        ax.set(title=title, xlabel="s")
        ax.set_yscale("symlog", linthresh=1e-12)
        ax.set_ylim(bottom=0)
    for ok in (True, False):
        rr = [p for p in nodes if p.get("accepted") == ok and p.get("singular_values")]
        for j, p in enumerate(rr):
            values = p["singular_values"]
            d.scatter(
                np.full(len(values), p["s"]),
                values,
                color="#357786" if ok else "#ac4335",
                marker="o" if ok else "x",
                s=16,
                label=(("accepted" if ok else "failed lift") + f" · rank {p.get('rank', '?')}")
                if j == 0
                else None,
            )
        thresholds = [(p["s"], p["rank_threshold"]) for p in rr if finite(p.get("rank_threshold"))]
        if thresholds:
            d.plot(
                *zip(*thresholds, strict=True), ".--", color="#505862", lw=1, label="SVD threshold"
            )
    if d.collections:
        d.legend(fontsize=7)
    else:
        empty(d, "No evaluated singular spectrum")
    margins_nodes = accepted or ([trace["last_valid"]] if trace.get("last_valid") else [])
    for key in ("action_box", "edit", "support"):
        pts = [(p.get("s"), p.get("margins", {}).get(key)) for p in margins_nodes]
        pts = [x for x in pts if all(finite(v) for v in x)]
        if pts:
            e.plot(*zip(*pts, strict=True), "o-", ms=3, label=key)
    if e.lines:
        e.legend(fontsize=7)
    else:
        empty(e, "No measured admissibility margins")
    if len(accepted) > 1:
        u = np.asarray([p["U"] for p in accepted])
        if u.ndim >= 2:
            arr = u.reshape(len(u), -1)
            img = f.imshow(arr, aspect="auto", cmap="coolwarm", origin="lower")
            f.set_yticks(
                [0, len(u) - 1] if len(u) > 1 else [0],
                [f"{accepted[i]['s']:.2g}" for i in ([0, len(u) - 1] if len(u) > 1 else [0])],
            )
            fig.colorbar(img, ax=f, label="Normalized action")
    else:
        empty(f, "No accepted deformation step")
    d.set(title="Full singular spectrum", xlabel="s", ylabel="Singular value")
    d.set_yscale("symlog", linthresh=1e-12)
    e.set(title="Bound and support margins", xlabel="s", ylabel="Margin in its native metric")
    f.set(
        title="Action sequence along the accepted path",
        xlabel="Physical action index × component",
        ylabel="Accepted s (rows in trace order)",
    )
    d.set_ylim(bottom=0)
    return save(fig, out, "continuation")


def geodesic_figure(out, examples):
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.8), layout="constrained")
    fig.suptitle(
        "Joint geodesic · constrained mesh refinement\n" + example_label(examples.get("geodesic")),
        x=0.02,
        ha="left",
        weight="bold",
    )
    sol = (examples.get("geodesic") or {}).get("solver") or {}
    meshes = sol.get("meshes", [])
    for ax, (target, title) in zip(
        axes,
        [
            ("energy", "Mesh energy"),
            ("interpolation_defect", "Maximum chord defect"),
            ("stationarity_inf", "Projected stationarity"),
        ],
        strict=True,
    ):
        usable = [m for m in meshes if finite(m.get(target))]
        if usable:
            ax.plot(
                [m["intervals"] for m in usable],
                [m[target] for m in usable],
                "o-",
                color=color("geodesic"),
                label="last reported",
            )
            if target == "energy":
                ax.plot(
                    [m["intervals"] for m in usable],
                    [m.get("initial_energy", np.nan) for m in usable],
                    "s--",
                    color=color("continuation"),
                    label="same-mesh initialization",
                )
                ax.legend(fontsize=7)
            ax.set_xlabel("Mesh intervals N")
        else:
            empty(ax, sol.get("status", "No geodesic mesh result").replace("_", " "))
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.2)
    for ax in axes:
        ax.set_ylim(bottom=0)
    axes[0].ticklabel_format(useOffset=False, style="plain")
    energies = [m.get("energy") for m in meshes if finite(m.get("energy"))]
    if energies:
        axes[0].text(
            0.03,
            0.05,
            f"Final E = {energies[-1]:.8g}"
            + (f"\nLast mesh ΔE = {energies[-1] - energies[-2]:+.2g}" if len(energies) > 1 else ""),
            transform=axes[0].transAxes,
            fontsize=8,
        )
    return save(fig, out, "geodesic")


def physical_figure(out, physical):
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 4), layout="constrained")
    fig.suptitle(
        "Physical teacher audit · independently restored common queries",
        x=0.02,
        ha="left",
        weight="bold",
    )
    pred, quality, follow = axes
    controls = {
        (r["seed"], r["family"], r["model_kind"], r["source_window_id"], r["B"]): r
        for r in physical
        if r["branch"] == "unchanged" and finite(r["predicted_rms"]) and finite(r["endpoint_rms"])
    }
    if controls:
        pred.scatter(
            [r["predicted_rms"] for r in controls.values()],
            [r["endpoint_rms"] for r in controls.values()],
            facecolors="none",
            edgecolors=color("unchanged"),
            s=33,
            label="Unchanged policy-query control",
        )
    for method in sorted({r["method"] for r in physical}):
        rows = [r for r in physical if r["method"] == method and r["branch"] == "teacher"]
        pairs = [
            (r["predicted_rms"], r["endpoint_rms"])
            for r in rows
            if finite(r["predicted_rms"]) and finite(r["endpoint_rms"])
        ]
        if pairs:
            pred.scatter(
                *zip(*pairs, strict=True),
                s=23,
                alpha=0.72,
                color=color(method),
                label=short(method),
            )
        for ax, key in ((quality, "endpoint_rms"), (follow, "follow_rms")):
            points = [
                (r.get("unchanged_" + key), r.get(key))
                for r in rows
                if finite(r.get("unchanged_" + key)) and finite(r.get(key))
            ]
            if points:
                ax.scatter(
                    *zip(*points, strict=True),
                    s=22,
                    alpha=0.72,
                    color=color(method),
                    label=short(method),
                )
    for ax in axes:
        if ax.collections:
            upper = max(ax.get_xlim()[1], ax.get_ylim()[1], 1e-8)
            ax.plot([0, upper], [0, upper], color="#87919a", ls="--", lw=1)
            ax.set_aspect("equal", adjustable="box")
            ax.legend(fontsize=6)
        else:
            empty(ax, "No measured correction with paired errors")
    pred.set(
        title="Model prediction vs physical endpoint",
        xlabel="Model RMS, normalized history",
        ylabel="Physical RMS, normalized history",
    )
    quality.set(
        title="Endpoint error vs unchanged",
        xlabel="Physical unchanged RMS",
        ylabel="Physical correction RMS",
    )
    follow.set(
        title="Recorded-suffix error vs unchanged",
        xlabel="Physical unchanged RMS",
        ylabel="Physical correction RMS",
    )
    return save(fig, out, "physical-rejoining")


def performance_figure(out, uncertainty, seeds):
    fig, axes = plt.subplots(2, 3, figsize=(13, 8), layout="constrained", sharex="col")
    fig.suptitle(
        "Trained policies · individual seeds and equal-weight mean ±1 SE",
        x=0.02,
        ha="left",
        weight="bold",
    )
    modes = (
        ("nominal", "Nominal"),
        ("matched", "Matched history"),
        ("closed_loop", "Closed-loop disturbed · full exposure"),
    )
    marks = ("o", "s", "^", "D", "v", "P", "X")
    for col, (mode, title) in enumerate(modes):
        metric = "full_exposure_success_rate" if mode == "closed_loop" else "success_rate"
        delta = "paired_full_exposure_delta" if mode == "closed_loop" else "paired_success_delta"
        rows = [
            r
            for r in uncertainty
            if r["mode"] == mode and r["metric"] in (metric, delta) and r["n_observed"]
        ]
        names = sorted({(r["family"], r["model_kind"], r["condition"]) for r in rows})
        for row_idx, key in enumerate((metric, delta)):
            ax = axes[row_idx, col]
            relevant = [r for r in rows if r["metric"] == key]
            for i, seed in enumerate(seeds):
                x = []
                y = []
                for r in relevant:
                    if seed in r["seed_estimates"]:
                        x.append(
                            names.index((r["family"], r["model_kind"], r["condition"]))
                            + (0.05 * (i - (len(seeds) - 1) / 2))
                        )
                        y.append(r["seed_estimates"][seed])
                if x:
                    ax.scatter(
                        x,
                        y,
                        s=25,
                        marker=marks[i % len(marks)],
                        color=plt.get_cmap("tab10")(i % 10),
                        label=f"Seed {seed}",
                        zorder=3,
                    )
            for r in relevant:
                idx = names.index((r["family"], r["model_kind"], r["condition"]))
                if r["se"] is not None:
                    ax.errorbar(
                        idx,
                        r["mean"],
                        yerr=r["se"],
                        fmt="_",
                        color="#182c38",
                        capsize=4,
                        lw=1.6,
                        zorder=4,
                    )
            if relevant and row_idx == 0:
                ax.legend(fontsize=7, ncol=min(3, len(seeds)))
            if not relevant:
                empty(
                    ax,
                    "No measured " + ("success estimate" if row_idx == 0 else "student–demo pair"),
                )
            if row_idx == 0:
                ax.set_title(title)
            else:
                ax.axhline(0, color="#70808b", ls=":", lw=1)
            ax.set_ylabel("Success fraction" if row_idx == 0 else "Paired success Δ vs demo")
            lower, upper = ax.get_ylim()
            ax.set_ylim(min(-0.04 if row_idx == 0 else -1.04, lower), max(1.04, upper))
            ax.grid(axis="y", alpha=0.2)
        axes[1, col].set_xticks(
            range(len(names)),
            [f"{a} / {short(c)} / {b}" for a, b, c in names],
            rotation=60,
            ha="right",
            fontsize=7,
        )
    return save(fig, out, "student-performance")


def pendulum_figure(out, case, audits):
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
    fig.suptitle("Pendulum · physical common-query recovery", x=0.02, ha="left", weight="bold")
    phase, angles, omega, torque = axes.ravel()
    vals = case.get("traces", []) if case else []
    lines = {}
    for title, tr in vals:
        for name, b in tr.get("branches", {}).items():
            if isinstance(b, dict) and b.get("poses"):
                lines.setdefault(title if name == "teacher" else name, b)
        ex = tr.get("expert")
        if ex is not None and len(ex):
            if isinstance(ex, dict):
                ex = ex.get("poses", [])
            reference = np.asarray(ex).reshape(-1)
            t = np.arange(tr.get("start_step", 0), tr.get("start_step", 0) + len(reference))
            angles.plot(t, reference, ls="--", color="#557954", label="recorded demonstration")
            if len(reference) > 1:
                phase.plot(
                    reference[1:],
                    np.diff(reference) / 0.1,
                    ls="--",
                    color="#557954",
                    label="recorded demonstration",
                )
            break
    for title, tr in vals[1:]:
        for name, b in tr.get("branches", {}).items():
            if isinstance(b, dict) and b.get("poses"):
                lines.setdefault(title if name == "teacher" else name, b)
    for name, b in lines.items():
        vals = np.asarray(b["poses"])[:, 0]
        times = np.asarray(b["steps"])
        v = np.asarray(b.get("velocities", [])).reshape(-1)
        if len(v) != len(vals):
            v = np.r_[np.nan, np.diff(vals) / 0.1]
        phase.plot(vals, v, color=color(name), label=short(name), lw=1.5)
        phase.plot(vals[0], v[0], "o", ms=4, color=color(name))
        angles.plot(times, vals, color=color(name), lw=1.3)
        omega.plot(times, v, color=color(name), lw=1.3)
        cmds = np.asarray(b.get("applied", [])).reshape(-1)
        if len(cmds):
            torque.step(times[: len(cmds)], cmds, where="post", color=color(name), lw=1.3)
    for ax in axes.ravel():
        if not ax.lines:
            empty(ax, "No saved physical case trace")
    for ok in (False, True):
        rr = [
            r
            for r in audits
            if bool(r.get("accepted")) == ok
            and r["method"] == "continuation"
            and r.get("query_theta_rad") is not None
        ]
        if rr:
            phase.scatter(
                [r["query_theta_rad"] for r in rr],
                [r["query_omega_rad_s"] for r in rr],
                marker="o" if ok else "x",
                s=18,
                color="#1f7664" if ok else "#ac4a3e",
                label="Audited query · " + ("accepted" if ok else "rejected"),
            )
    phase.set(title="Phase portrait", xlabel="Angle (rad)", ylabel="Angular velocity (rad/s)")
    if phase.lines:
        phase.legend(fontsize=6)
    angles.set(title="Angle", xlabel="Physical command step", ylabel="rad")
    omega.set(title="Angular velocity", xlabel="Physical command step", ylabel="rad/s")
    torque.set(title="Applied torque", xlabel="Physical command step", ylabel="Native torque")
    torque.axhline(8, ls=":", color="#888")
    torque.axhline(-8, ls=":", color="#888")
    if vals is not None and case and case["traces"]:
        tr = case["traces"][0][1]
        for ax in (angles, omega, torque):
            if tr.get("target_step") is not None:
                ax.axvline(tr["target_step"], ls=":", color="#777")
    return save(fig, out, "pendulum-dynamics")


def quality_figure(out, quality):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), layout="constrained")
    fig.suptitle(
        "Audited useful labels · natural and paired cohorts", x=0.02, ha="left", weight="bold"
    )
    for ax, key, title in zip(
        axes,
        ("mean_endpoint_rms", "mean_follow_rms"),
        ("Terminal history", "Recorded follow-through"),
        strict=True,
    ):
        points = [r for r in quality if finite(r[key])]
        for m in sorted({r["method"] for r in points}):
            for role, marker in (("natural", "o"), ("paired", "x")):
                rr = [
                    r
                    for r in points
                    if r["method"] == m and (r["cohort"] == "natural") == (role == "natural")
                ]
                if rr:
                    ax.scatter(
                        [r["coverage"] for r in rr],
                        [r[key] for r in rr],
                        color=color(m),
                        marker=marker,
                        label=short(m) + " " + role,
                    )
        if points:
            ax.legend(fontsize=6, ncol=2)
            ax.set_yscale("symlog", linthresh=1e-10)
        else:
            empty(ax, "No accepted labels with complete physical measurements")
        ax.set(
            title=title,
            xlabel="Fraction of all audited proposals",
            ylabel="Mean normalized physical RMS",
            xlim=(-0.04, 1.04),
        )
    for ax in axes:
        ax.set_ylim(bottom=0)
    return save(fig, out, "cohort-quality")


def strata_figure(out, strata, perfs):
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), layout="constrained")
    fig.suptitle(
        "Disturbance and paired effects · fixed physical protocol", x=0.02, ha="left", weight="bold"
    )
    for axis, mode in zip(axes[:2], ("matched", "closed_loop"), strict=True):
        rr = [
            r
            for r in strata
            if r["mode"] == mode
            and r["condition"] == "demo"
            and r["available"]
            and r["exposure"] in ("nominal", "full")
        ]
        groups = defaultdict(list)
        for r in rr:
            groups[(r["seed"], r["family"], r["scheduled_phase"])].append(r)
        for (seed, fam, t), items in sorted(groups.items(), key=lambda z: str(z[0])):
            items = sorted(items, key=lambda r: r["bias"])
            axis.plot(
                [i["bias"] for i in items],
                [i["success_rate"] for i in items],
                "o-",
                ms=3,
                label=f"{fam} s{seed} · " + (f"t={t}" if t is not None else "contact trigger"),
            )
        if groups:
            axis.legend(fontsize=6, ncol=2)
        else:
            empty(axis, "No available nominal or fully exposed baseline cases")
        axis.set(
            title=mode.replace("_", " ") + " · demo policies",
            xlabel="Signed torque bias or Push-T magnitude (px)",
            ylabel="Success fraction",
            ylim=(-0.04, 1.04),
        )
    axis = axes[2]
    rr = [r for r in perfs if r["condition"] != "demo" and finite(r["paired_success_delta"])]
    conditions = sorted({r["condition"] for r in rr})
    for i, c in enumerate(conditions):
        items = [r for r in rr if r["condition"] == c]
        axis.scatter(
            i + np.linspace(-0.08, 0.08, len(items)),
            [r["paired_success_delta"] for r in items],
            s=15,
            color=color(c),
        )
    if not rr:
        empty(axis, "No augmented condition has paired physical measurements")
    else:
        axis.set_xticks(
            range(len(conditions)),
            [short(k) for k in conditions],
            rotation=65,
            ha="right",
            fontsize=7,
        )
    axis.axhline(0, color="#808080", ls=":", lw=1)
    axis.set(
        title="Matched case IDs vs demo",
        ylabel="Paired success fraction difference",
        ylim=(-1.04, 1.04),
    )
    return save(fig, out, "policy-strata")


def path_figure(out, examples):
    fig, axes = plt.subplots(1, 3, figsize=(11.6, 3.8), layout="constrained")
    fig.suptitle(
        "Solver feasibility and work along saved deformations", x=0.02, ha="left", weight="bold"
    )
    sol = (examples.get("geodesic") or {}).get("solver") or {}
    for mesh in sol.get("meshes", []):
        nodes = mesh.get("nodes", [])
        if nodes and all("h" in z and "U" in z for z in nodes):
            hs = np.asarray([z["h"] for z in nodes])
            us = np.asarray([z["U"] for z in nodes]).reshape(len(nodes), -1)
            axes[0].plot(
                np.linalg.norm(hs - hs[0], axis=1),
                np.linalg.norm(us - us[0], axis=1),
                ".-",
                label="N=" + str(mesh["intervals"]),
            )
        its = [i for i in mesh.get("iterations", []) if finite(i.get("node_residual_inf"))]
        if its:
            axes[1].plot(
                [i["iteration"] for i in its],
                [i["node_residual_inf"] for i in its],
                ".-",
                label="N=" + str(mesh["intervals"]),
            )
    trace = ((examples.get("continuation") or {}).get("solver") or {}).get("trace", [])
    accepted = [r for r in trace if r.get("accepted") and "rank" in r]
    if accepted:
        axes[2].step(
            [r["s"] for r in accepted],
            [r["rank"] for r in accepted],
            where="post",
            label="Retained rank",
        )
        axes[2].plot(
            [r["s"] for r in accepted],
            np.cumsum([len(r.get("corrections", [])) for r in accepted]),
            ".-",
            label="Cumulative corrector iterations",
        )
    for ax in axes:
        if ax.lines:
            ax.legend(fontsize=7)
        else:
            empty(ax, "No measured path or iteration at this stage")
    axes[0].set(
        title="Joint feasible mesh nodes",
        xlabel="Normalized history displacement",
        ylabel="Normalized B-action displacement",
    )
    axes[1].set(
        title="Constrained iteration residual",
        xlabel="Optimizer iteration",
        ylabel="Node equality infinity norm",
        yscale="symlog",
    )
    axes[2].set(
        title="Continuation along s", xlabel="Artificial source parameter s", ylabel="Count"
    )
    axes[1].set_ylim(bottom=0)
    return save(fig, out, "solver-feasibility")


def example_label(row):
    if not row:
        return "No numerical case at this horizon"
    s = row.get("solver") or {}
    return (
        f"{row['family'].upper()} · {row['model_kind']} ({row.get('privilege', 'model')}) · seed {row['seed']} · "
        f"B{row['B']} · episode {row['episode_id']}, t={row['t']} · solver {s.get('status', 'unavailable')}"
    )


def cost_curves(out, rows, config):
    groups = defaultdict(list)
    for row in _cohorts(rows, config):
        if row["kind"] == "neural" and row["B"] == config["report_B"]:
            groups[(row["seed"], row["method"])].append(row)
    summaries = []
    fig, axes = plt.subplots(3, 2, figsize=(11, 9), layout="constrained")
    fig.suptitle(
        f"Retrospective completion thresholds · validation FM / neural / B{config['report_B']}",
        x=0.02,
        ha="left",
        weight="bold",
    )
    for (seed, method), rr in sorted(groups.items()):
        for col, field in enumerate(("seconds", "transitions")):
            completed = [r for r in rr if finite(r[field])]
            if not completed:
                continue
            thresholds = np.unique(
                np.r_[0, np.quantile([r[field] for r in completed], np.linspace(0, 1, 16))]
            )
            points = []
            for cutoff in thresholds:
                done = [r for r in completed if r[field] <= cutoff]
                numerical = [r["solver_residual"] for r in done if finite(r["solver_residual"])]
                p = dict(
                    seed=seed,
                    method=method,
                    metric=field,
                    cutoff=float(cutoff),
                    attempts=len(rr),
                    finished=len(done),
                    useful=sum(r["accepted"] for r in done),
                    outputs=len(numerical),
                    median_residual=float(np.median(numerical)) if numerical else None,
                )
                p["coverage"] = p["useful"] / len(rr)
                points.append(p)
                summaries.append(p)
            for i, key in enumerate(("coverage", "median_residual", "outputs")):
                measured = [p for p in points if p[key] is not None]
                if measured:
                    axes[i, col].step(
                        [p["cutoff"] for p in measured],
                        [p[key] for p in measured],
                        where="post",
                        color=color(method),
                        label=f"{short(method)} · {seed}",
                    )
    for col, name in enumerate(
        ("Recorded wall seconds per query", "Recorded model transitions per query")
    ):
        for i, key in enumerate(
            (
                "Useful fraction of all attempts",
                "Conditional median endpoint residual",
                "Outputs with measured residual",
            )
        ):
            ax = axes[i, col]
            if not ax.lines:
                empty(ax, "No measured outputs at this threshold")
            elif i == 0:
                ax.legend(fontsize=6, ncol=2)
            ax.set(xlabel=name, ylabel=key)
            if i == 1:
                ax.set_yscale("symlog", linthresh=1e-10)
            ax.set_ylim(bottom=0)
            if i == 0:
                ax.set_ylim(0, 1.04)
    return save(fig, out, "cost-curves"), summaries


def query_phase_figure(out, audits):
    rows = [
        r
        for r in audits
        if r.get("query_theta_rad") is not None
        and r["method"] in ("continuation", "direct", "geodesic", "one_shot")
    ]
    methods = sorted({r["method"] for r in rows}) or ["No physical teacher records"]
    kinds = sorted({r["model_kind"] for r in rows}) or ["unavailable"]
    fig, axes = plt.subplots(
        len(kinds),
        len(methods),
        figsize=(3.0 * len(methods) + 1, 2.65 * len(kinds) + 1),
        sharex=True,
        sharey=True,
        squeeze=False,
        layout="constrained",
    )
    fig.suptitle(
        "Audited physical queries and recorded demonstrations", x=0.02, ha="left", weight="bold"
    )
    for ki, kind in enumerate(kinds):
        for mi, method in enumerate(methods):
            ax = axes[ki, mi]
            rr = [r for r in rows if r["model_kind"] == kind and r["method"] == method]
            for r in rr:
                x = np.asarray(r.get("demonstration_phase_path", []))
                if len(x):
                    ax.plot(x[:, 0], x[:, 1], color="#aebdb4", alpha=0.7, lw=1)
            for ok, marker, ink in ((False, "x", "#af493a"), (True, "o", "#117962")):
                v = [r for r in rr if r["accepted"] == ok]
                if v:
                    ax.scatter(
                        [r["query_theta_rad"] for r in v],
                        [r["query_omega_rad_s"] for r in v],
                        s=30,
                        marker=marker,
                        color=ink,
                        label=f"{'accepted' if ok else 'rejected'} ({len(v)})",
                    )
            if rr:
                ax.legend(fontsize=7)
            else:
                empty(ax, "No audited common query")
            if ki == len(kinds) - 1:
                ax.set_xlabel("Angle (rad)")
            if mi == 0:
                ax.set_ylabel("Angular velocity (rad/s)")
            ax.set_title(f"{kind} · {short(method)}", fontsize=10)
    return save(fig, out, "pendulum-query-phase")
