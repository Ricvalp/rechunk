"""Publication figures from compact numerical records and selected physical traces."""

import hashlib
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
        message,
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
            achieved = sum(r["accepted"] for r in aligned) / len(aligned)
            times = [r["seconds"] for r in aligned if finite(r["seconds"])]
            if times:
                work.scatter(np.mean(times), achieved, color=color(m), label=short(m), s=40)
    dev.set(
        title=f"Neural B{config.get('report_B', 4)} · baseline prefix deviation",
        xlabel="Mean normalized query displacement",
        ylabel="Useful fraction",
        ylim=(-0.04, 1.04),
    )
    if not dev.lines:
        empty(dev, "No measured neural B4 prefix deviations")
    work.set(
        title=f"Neural B{config.get('report_B', 4)} · cost across all attempts",
        xlabel="Mean seconds per attempt incl. initialization",
        ylabel="Useful fraction",
        ylim=(-0.04, 1.04),
    )
    if not work.collections:
        empty(work, "No timed neural B4 attempts")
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
        "Continuation · artificial deformation parameter s", x=0.02, ha="left", weight="bold"
    )
    trace = (r or {}).get("solver") or {}
    nodes = trace.get("trace", [])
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
                    label="accepted" if ok else "rejected",
                )
        if ax.lines:
            ax.legend(fontsize=7)
        else:
            empty(ax, "No values recorded before termination")
        ax.set(title=title, xlabel="s")
        ax.set_yscale("symlog", linthresh=1e-12)
    if accepted:
        for p in accepted:
            spectrum = p.get("singular_values", [])
            if spectrum:
                d.scatter(np.full(len(spectrum), p["s"]), spectrum, c="#357786", s=12)
        for key in ("action_box", "edit", "support"):
            pts = [(p["s"], p.get("margins", {}).get(key)) for p in accepted]
            pts = [x for x in pts if finite(x[1])]
            if pts:
                e.plot(*zip(*pts, strict=True), ".-", label=key)
        if e.lines:
            e.legend(fontsize=7)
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
        for ax in (d, e, f):
            empty(ax, "No accepted continuation nodes")
    d.set(title="Full singular spectrum", xlabel="s", ylabel="Singular value", yscale="symlog")
    e.set(title="Bound and support margins", xlabel="s", ylabel="Margin in its native metric")
    f.set(
        title="Action sequence along the accepted path",
        xlabel="Physical action index × component",
        ylabel="Accepted s (rows in trace order)",
    )
    return save(fig, out, "continuation")


def geodesic_figure(out, examples):
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.8), layout="constrained")
    fig.suptitle("Joint geodesic · constrained mesh refinement", x=0.02, ha="left", weight="bold")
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


def performance_figure(out, rollouts):
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.7), layout="constrained")
    fig.suptitle(
        "Policy performance · one point per training seed and condition",
        x=0.02,
        ha="left",
        weight="bold",
    )
    for axis, title in zip(
        axes, ("Nominal", "Matched history", "Closed-loop disturbed"), strict=True
    ):
        rows = [
            r
            for r in rollouts
            if r.get("physical_available", True)
            and r.get("success") is not None
            and (
                r["mode"] == "matched"
                if title == "Matched history"
                else r["mode"] == "closed_loop"
                and (r.get("bias", 0) == 0) == (title == "Nominal")
                and (title != "Nominal" or r.get("nominal_primary", True))
                and (title != "Closed-loop disturbed" or r.get("exposure") == "full")
            )
        ]
        groups = defaultdict(list)
        for r in rows:
            groups[
                (
                    str(r["family"]) + " / " + short(r["condition"]) + " / " + str(r["model_kind"]),
                    r["seed"],
                )
            ].append(
                float(
                    r.get("nominal_success", r["success"]) if title == "Nominal" else r["success"]
                )
            )
        names = sorted({k[0] for k in groups})
        for i, n in enumerate(names):
            vals = [np.mean(v) for (key, _), v in groups.items() if key == n]
            x = np.linspace(-0.08, 0.08, len(vals)) if len(vals) > 1 else [0]
            axis.scatter(i + np.asarray(x), vals, color=color(n), s=22)
        if not groups:
            empty(axis, "No available measured rollout for this setting")
        axis.set_xticks(range(len(names)), names, rotation=70, ha="right", fontsize=6)
        axis.set(
            title=title + (" · full exposure" if title == "Closed-loop disturbed" else ""),
            ylabel="Success fraction",
            ylim=(-0.04, 1.04),
        )
        axis.grid(axis="y", alpha=0.22)
    return save(fig, out, "student-performance")


def pendulum_figure(out, case):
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
    return save(fig, out, "solver-feasibility")
