"""Render the solver clock and the native execution clock from saved student-audit records."""

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from rechunk.artifacts import read, write_json
from .media import HEIGHT, WIDTH, PAPER, OLD, PRED, REAL, frame, label, movie, panel


def _command_plot(axis, values, original, emitted, bounds, clock, task):
    image = Image.new("RGB", (WIDTH, HEIGHT), PAPER)
    paint = ImageDraw.Draw(image)
    label(paint, (8, 4), f"Future command {'xy'[axis]} · native", 16)
    x0, x1, y0, y1 = 40, 313, 39, 209
    lo, hi = bounds
    n = len(values)

    def point(j, v):
        return (x0 + (x1 - x0) * j / max(n - 1, 1), y1 - (y1 - y0) * (v - lo) / max(hi - lo, 1e-9))

    paint.rectangle((x0, y0, x1, y1), outline="#c7d1d0")
    if lo < 0 < hi:
        y = point(0, 0)[1]
        paint.line((x0, y, x1, y), fill="#cdd4d2")
    label(paint, (3, y0 - 6), f"{hi:.2g}", 11)
    label(paint, (3, y1 - 5), f"{lo:.2g}", 11)
    for series, color, width in ((original, OLD, 3), (emitted, REAL, 1), (values, PRED, 3)):
        if len(series):
            coords = [point(j, v) for j, v in enumerate(np.asarray(series)[:, axis])]
            if len(coords) > 1:
                paint.line(coords, fill=color, width=width)
            for x, y in coords:
                paint.ellipse((x - 2, y - 2, x + 2, y + 2), fill=color)
    label(paint, (x0, 215), f"q={clock}", 12)
    label(paint, (x1 - 38, 215), f"q+{n - 1}", 12)
    label(
        paint,
        (9, 245),
        "Absolute pusher target" if task == "pusht" else "Acceleration (workspace units/s²)",
        13,
    )
    return image


def generation_frames(task, cases, cfg):
    first = next(iter(cases.values()))
    modern = first["teacher_and_reference"]
    q = modern["physical_time"] + modern["K"]
    # Each method has exactly the same M, noise, physical case and teacher cache in this view.
    max_iters = max(len(v["generation"]["computational_times"]) for v in cases.values())
    for i in range(max_iters + 1):
        ix = min(i, max_iters - 1)
        panels = []
        for method, row in cases.items():
            g = row["generation"]
            vals = np.asarray(g["native_unprojected_iterates"])
            emitted = np.asarray(g["projected_chunk"])
            original = np.asarray(g["source_cache"])
            if method.startswith("F") or method == "DP":
                original = np.empty((0, 2))
            idx = min(ix, len(vals) - 1)
            values = emitted if i == max_iters else vals[idx]
            bounds = np.concatenate((vals.reshape(-1, 2), emitted, original))
            axis_panels = []
            for ax in (0, 1):
                lo, hi = bounds[:, ax].min(), bounds[:, ax].max()
                pad = max((hi - lo) * 0.07, 0.1)
                axis_panels.append(
                    _command_plot(ax, values, original, emitted, (lo - pad, hi + pad), q, task)
                )
            panels.extend(axis_panels)
            for p in axis_panels:
                label(ImageDraw.Draw(p), (175, 4), method, 16, REAL)
        end = i == max_iters
        solver_state = "legal projection" if end else f"Euler iterate {ix}/{max_iters - 1}"
        heading = (
            f"{task}  {first['example_id']}  seed {cfg['seed']}  H{cfg['H']} K{cfg['K']} B{cfg['B']}  "
            f"physical q={q} held fixed  ·  {solver_state}"
        )
        image = frame(
            panels,
            heading,
            "Orange current command sequence   ·   Violet retained suffix   ·   Blue final projected sequence",
        )
        for _ in range(3 if not end else 6):
            yield image


def execution_frames(task, method, row, cfg):
    base = row["teacher_and_reference"]
    comp = row["comparison"]
    alternatives = [
        ("Unchanged expert", base["unchanged"], base["unchanged"].get("predicted")),
        (
            "Teacher correction",
            base["teacher"],
            base["teacher"].get("predicted") if base["teacher"] else None,
        ),
    ]
    for key, title in (
        ("predicted_history", f"{method} · predicted history"),
        ("actual_history", f"{method} · actual history"),
    ):
        if key in comp:
            branch = comp[key]["actual_rejoin"]
            pred = comp[key]["predicted_rejoin"]
            alternatives.append((title, branch, pred["native"] if pred else None))
    alternatives = [item for item in alternatives if item[1] is not None]
    length = max(len(b["native"]) for _, b, _ in alternatives)
    K = base["K"]
    for i in range(length + 1):
        panels = []
        for title, b, p in alternatives:
            obs = [base["initial"], *b["native"]]
            forecast = [base["initial"], *p] if p is not None else None
            beyond = i > len(b["native"])
            stage = (
                "terminal hold"
                if beyond
                else "common prefix"
                if i <= K
                else "corrective window"
                if i <= K + row["B"]
                else "expert follow-through"
            )
            score = b["metrics"]["G"] if b.get("metrics") else None
            note = stage + (
                f" · final G {score:.3g}" if score is not None else " · incomplete endpoint"
            )
            u = b["issued"][i - 1] if 0 < i <= len(b["issued"]) else None
            panels.append(
                panel(
                    task,
                    title,
                    obs,
                    i,
                    pred=forecast,
                    reference=base["reference"],
                    command=u,
                    subtitle=note,
                )
            )
        yield frame(
            panels,
            f"{task}  {row['example_id']}  Source {base['source']}  seed {cfg['seed']}  "
            f"H{cfg['H']} K{K} B{row['B']}  ·  native command {base['physical_time'] + i}",
            "Blue physical execution   ·   Orange learned prediction   ·   Green reference   ·   "
            + ("Accepted teacher example" if row["accepted"] else "Rejected teacher example"),
        )


def student_media(task, eval_stage_outputs, directory, cfg):
    """Render one fixed-random, shared held-out case from the actually evaluated students."""
    directory = Path(directory)
    index = eval_stage_outputs.get("student-imitation")
    if index is None:
        return []
    meta = read(index)
    # Show the two augmented students when available; otherwise inspect their trained baselines.
    methods = [m for m in ("F+C", "R+C") if m in meta["methods"]]
    if "R+E" in meta["methods"]:
        methods = [m for m in ("R+C", "R+E") if m in meta["methods"]]
    elif "R+C-p10" in meta["methods"]:
        methods = [m for m in ("R+C-p10", "R+C", "R+C-p50") if m in meta["methods"]]
    if not methods:
        methods = [m for m in ("F", "R") if m in meta["methods"]]
    if not methods:
        return []
    rows = {
        m: {r["example_id"]: r for r in read(eval_stage_outputs["student-" + m])["rows"]}
        for m in methods
    }
    ids = sorted(set.intersection(*(set(by_id) for by_id in rows.values())))
    if not ids:
        return []
    case_id = str(np.random.default_rng(2911).choice(ids))
    cases = {m: rows[m][case_id] for m in methods}
    path = write_json(
        directory / (case_id + "-student-record.json"),
        dict(
            case_id=case_id,
            selection="fixed random seed 2911",
            cases=cases,
            source_kind="student_imitation_evaluation",
            split=meta["split"],
        ),
    )
    video = movie(
        directory / (case_id + "-generation.mp4"), generation_frames(task, cases, cfg), fps=8
    )
    products = [dict(title=f"Computational generation · {case_id}", video=video, record=path)]
    for m in methods:
        video = movie(
            directory / (case_id + "-student-" + m + ".mp4"),
            execution_frames(task, m, cases[m], cfg),
            fps=6,
        )
        products.append(
            dict(title=f"Physical teacher and {m} executions · {case_id}", video=video, record=path)
        )
    return products
