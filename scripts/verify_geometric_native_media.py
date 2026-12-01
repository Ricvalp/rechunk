"""Recompute saved geometric smoke outcomes and inspect a detached copy of its publication.

Run from the repository root with its locked Python environment. No simulator, teacher,
world model or policy is called. The training normalizer and original dataset are read-only.
"""

import argparse
from collections import Counter, defaultdict
import csv
from html.parser import HTMLParser
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
from urllib.parse import urlparse

import imageio_ffmpeg
import numpy as np
from PIL import Image

from rechunk.artifacts import file_hash, read
from rechunk.geometric.data import Data


def same(x, y, limit=1e-10):
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    assert x.shape == y.shape and np.isfinite(x).all() and np.isfinite(y).all(), (x, y)
    delta = float(np.max(np.abs(x - y), initial=0))
    assert delta <= limit, (x, y, delta, limit)
    return delta


def history(data, poses, controls, at):
    # The normalized target is the COMPLETE previous/current-observation + last-command history.
    return np.r_[
        data.norm.obs(poses[at - 1]), data.norm.obs(poses[at]), data.norm.action(controls[at - 1])
    ]


def native(task, poses, expert, at):
    slots = slice(at - 1, at + 1)
    delta = poses[slots] - expert[slots]
    if task == "pendulum_recovery":
        return {
            "angle_rad": float(np.max(np.abs(delta))),
            "velocity": abs(float(delta[1, 0] - delta[0, 0])) / 0.1,
        }
    angle = delta[:, 4]
    return {
        "pusher_px": float(np.linalg.norm(delta[:, :2], axis=1).max()),
        "block_px": float(np.linalg.norm(delta[:, 2:4], axis=1).max()),
        "angle_deg": float(np.abs(np.rad2deg(np.arctan2(np.sin(angle), np.cos(angle)))).max()),
    }


def audited(data, rows, directory, numbers):
    branch_counts = Counter()
    strata = Counter()
    counts = Counter()
    deviations = defaultdict(list)
    accepted = []
    with (numbers / "physical-errors.csv").open(newline="") as stream:
        chart = {
            (r["source_window_id"], r["model_kind"], r["method"], r["branch"]): r
            for r in csv.DictReader(stream)
        }
    for row in rows:
        counts["attempts"] += 1
        counts["accepted_attempts"] += int(bool(row["accepted"]))
        tr = read(directory / row["trace"])
        assert file_hash(directory / row["trace"]) == row["trace_hash"]
        ep = data.episode(row["episode_id"])
        q, b, lf = (row[k] for k in ("q", "B", "L_f"))
        expert = np.asarray(tr["expert"], dtype=float)
        same(expert, np.asarray(ep.obs[q : q + b + lf + 1], dtype=float), 0)
        if not row["physical_available"]:
            counts["unavailable_attempts"] += 1
            continue
        if row["accepted"]:
            accepted.append(
                dict(
                    source=row["source_window_id"],
                    model=row["model_kind"],
                    method=row["method"],
                    family=row["family"],
                    episode=row["episode_id"],
                    q=q,
                    B=b,
                    follow=lf,
                    measured_teacher="teacher" in tr["branches"],
                )
            )
        if data.task == "pusht":
            z = tr["branches"]["unchanged"]
            contact = np.asarray(z["contacts"][: b + 1], dtype=bool)
            phases = (
                "unavailable"
                if len(contact) != b + 1
                else "transition"
                if len(set(contact)) > 1
                else "sustained_contact"
                if contact.all()
                else "free"
            )
            deg = float(np.rad2deg(np.ptp(np.unwrap(np.asarray(z["poses"])[: b + 1, 4]))))
            assert row["measured_contact_phase"] == phases
            same(row["measured_angle_range_deg"], deg)
            strata[f"{phases} / {'>=5' if deg >= 5 else '<5'} deg"] += 1
        for key, z in tr["branches"].items():
            if z is None:
                continue
            branch_counts[key] += 1
            m = row["branches"][key]
            tab = chart[row["source_window_id"], row["model_kind"], row["method"], key]
            u = np.asarray(z["applied"], dtype=float)
            p = np.asarray(z["poses"], dtype=float)
            assert len(z["steps"]) == len(p) == len(z["velocities"]) == len(u) + 1
            assert np.array_equal(z["steps"], np.arange(q, q + len(p)))
            assert m["completed_endpoint"] == (len(u) >= b)
            assert m["completed_follow"] == (len(u) >= b + lf)
            errs, scores = [], []
            for i in range(1, len(p)):
                dh = history(data, p, u, i) - history(data, expert, ep.actions[q:], i)
                errs.append(float(np.sqrt(np.dot(dh, dh) / len(dh))))
                scores.append(native(data.task, p, expert, i))
            if len(u) >= b:
                counts["finite_endpoints"] += 1
                deviations["endpoint_normalized_rms"].append(same(m["endpoint_rms"], errs[b - 1]))
                same(float(tab["endpoint_rms"]), errs[b - 1])
                for k, v in scores[b - 1].items():
                    deviations["endpoint_native_" + k].append(same(m["endpoint_native"][k], v))
            if len(u) >= b + lf and lf:
                counts["finite_suffixes"] += 1
                deviations["follow_max_normalized_rms"].append(
                    same(m["follow_rms"], max(errs[b : b + lf]))
                )
                same(float(tab["follow_rms"]), max(errs[b : b + lf]))
                for k in scores[b - 1]:
                    deviations["follow_max_native_" + k].append(
                        same(m["follow_native"][k], max(s[k] for s in scores[b : b + lf]))
                    )
    return dict(
        counts=dict(counts),
        accepted_audits=accepted,
        unique_accepted_sources=len({z["source"] for z in accepted}),
        branches=dict(branch_counts),
        measured_contact_strata_by_attempt=dict(strata),
        max_absolute_differences={k: max(v) for k, v in deviations.items()},
    )


def hold(steps, angle, velocity, start):
    if start is None or np.any(abs(angle) >= np.pi / 2):
        return False, None
    run = 0
    for t, x, v in zip(steps, angle, velocity, strict=True):
        ok = t >= start and abs(x) <= 0.02 and abs(v) <= 0.05
        run = run + 1 if ok else 0
        if run == 10:
            return True, int(t)
    return False, None


def rollouts(data, config, rows, directory):
    exposures = Counter()
    outcomes = Counter()
    groups = defaultdict(list)
    matched = defaultdict(list)
    for a in rows:
        reason = f"{a['mode']} / {a['exposure']}"
        exposures[reason] += 1
        if not a["physical_available"]:
            continue
        tr = read(directory / a["trace"])
        assert file_hash(directory / a["trace"]) == a["trace_hash"]
        p, u, nom, vel = [
            np.asarray(tr[k], dtype=float)
            for k in ("poses", "applied", "nominal_projected", "velocities")
        ]
        flags = np.asarray(tr["pulse_flags"], dtype=bool)
        steps = np.asarray(tr["steps"])
        q = a["query_step"]
        assert np.array_equal(steps, np.arange(steps[0], steps[-1] + 1))
        assert len(u) == len(steps) - 1 == len(flags)
        perturb = a["bias"] * np.asarray(tr["direction"])
        same(u, np.clip(nom + flags[:, None] * perturb, data.spec.low, data.spec.high))
        start = tr.get("pulse_start")
        expected = (
            np.zeros_like(flags)
            if start is None
            else (steps[:-1] >= start) & (steps[:-1] < start + config["pulse_length"])
        )
        assert np.array_equal(flags, expected)
        assert np.count_nonzero(flags) == a["scheduled_pulse_commands"]
        assert (
            np.count_nonzero(np.linalg.norm(u - nom, axis=1) > 1e-8)
            == a["nonzero_applied_differences"]
        )
        if a["bias"]:
            label = (
                "full"
                if flags.sum() == config["pulse_length"]
                else "partial"
                if flags.any()
                else "unexposed"
            )
            assert label == a["exposure"]
        if data.task == "pendulum_recovery":
            same(np.diff(p[:, 0]) / 0.1, vel[1:, 0])
            assert steps[-1] <= 80 and ((steps[-1] == 80) or abs(p[-1, 0]) >= np.pi / 2)
            after = tr.get("pulse_end")
            success, confirmed = hold(steps, p[:, 0], vel[:, 0], after)
            assert bool(a["success"]) == success and a["confirmed_hold_step"] == confirmed
            if after is not None:
                inside = (abs(p[:, 0]) <= 0.02) & (abs(vel[:, 0]) <= 0.05)
                same(a["score"], inside[steps >= after].mean())
            if not a["bias"]:
                nominal, _ = hold(steps, p[:, 0], vel[:, 0], q)
                assert a["nominal_success"] == nominal
                same(
                    a["nominal_score"],
                    np.mean((abs(p[steps >= q, 0]) <= 0.02) & (abs(vel[steps >= q, 0]) <= 0.05)),
                )
        else:
            c = np.asarray([v for t, v in zip(steps, tr["coverage"]) if v is not None and t >= q])
            same(c.max(), a["score"])
            assert a["success"] == bool(c.max() > 0.95) and steps[-1] <= 300
            if not a["bias"]:
                same(c.max(), a["nominal_score"])
        outcomes[f"{a['mode']} / {'success' if a['success'] else 'failure'}"] += 1
        if a["mode"] == "closed_loop" and not a["bias"]:
            groups[
                a["family"], a["model_kind"], a["condition"], a["episode_id"], a["reset_seed"]
            ].append((u, bool(a["nominal_primary"])))
        if a["mode"] == "matched":
            idx = q - steps[0]
            key = (a["family"], a["case_id"])
            observed = (
                p[: idx + 1],
                u[:idx],
                vel[: idx + 1],
                np.asarray(tr["contacts"][: idx + 1]),
            )
            if matched[key]:
                for v, w in zip(observed, matched[key][0], strict=True):
                    same(v, w, 1e-9)
            else:
                matched[key].append(observed)
    for members in groups.values():
        for u, _ in members:
            same(members[0][0], u, 0)
        assert sum(primary for u, primary in members) == 1
    return dict(
        planned_rows=len(rows),
        measured_outcomes=dict(outcomes),
        exposure_counts=dict(exposures),
        nominal_closed_loop_rows=sum(len(v) for v in groups.values()),
        unique_nominal_closed_loop_cases=len(groups),
        nominal_cases_with_multiple_schedules=sum(len(members) > 1 for members in groups.values()),
        exactly_one_primary_per_nominal_case=True,
        repeated_nominal_schedules_have_identical_commands=True,
        distinct_matched_cases=len(matched),
    )


class LinkParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links = []

    def handle_starttag(self, tag, attrs):
        self.links.extend(v for k, v in attrs if k in ("src", "href") and not v.startswith("#"))


def inspect_movies(edition, manifest, output):
    pics = []
    result = []
    for item in manifest["media"]:
        if not item["frames"]:
            continue
        stem = edition / "media" / item["key"]
        case = read(edition / "numbers" / (item["key"] + ".json"))
        q = item["first_step"]
        targets = {a["q"] + a["B"] for a in case["attempts"]}
        assert len(targets) == 1
        target = targets.pop()
        assert all(a["q"] == q for a in case["attempts"]) and all(
            tr["target_step"] == target for _, tr in case["traces"]
        )
        steps = [br["steps"] for _, tr in case["traces"] for br in tr["branches"].values() if br]
        final_step = max(s[-1] for s in steps)
        assert q == min(s[0] for s in steps) and item["last_step"] == final_step
        video = imageio_ffmpeg.read_frames(
            str(stem) + ".mp4", pix_fmt="rgb24", output_params=["-threads", "1"]
        )
        meta = next(video)
        w, h = meta["size"]
        try:
            frames = [np.frombuffer(b, dtype=np.uint8).reshape(h, w, 3) for b in video]
        finally:
            video.close()
        assert len(frames) == final_step - q + 1 == item["frames"] and meta["fps"] == 10
        with Image.open(str(stem) + ".gif") as g:
            dur = 0
            for i in range(g.n_frames):
                g.seek(i)
                dur += g.info["duration"]
            assert dur == 100 * len(frames)
            gif_count = g.n_frames
        # The crop is inside the geometry panel, away from clock, title, action and status text.
        first_panel = [np.asarray(x[95:275, 5:325], dtype=float) for x in frames]
        variation = max(np.mean(abs(x - first_panel[0])) for x in first_panel)
        assert variation > 0.01
        idx = min(max(target - q, 0), len(frames) - 1)
        pic = Image.fromarray(frames[idx])
        pic.thumbnail((720, 520))
        pics.append(pic)
        result.append(
            dict(
                key=item["key"],
                title=item["title"],
                columns=item["columns"],
                native_start=q,
                native_endpoint=target,
                native_end=final_step,
                mp4_fps=meta["fps"],
                mp4_frames=len(frames),
                gif_frames=gif_count,
                gif_duration_ms=dur,
                geometry_pixel_motion_mean_max=float(variation),
            )
        )
    for f in manifest["figures"]:
        filename = edition / "figures" / (f + ".png")
        with Image.open(filename) as im:
            pic = im.convert("RGB")
        assert (edition / "figures" / (f + ".pdf")).read_bytes().startswith(b"%PDF")
        pic.thumbnail((720, 420))
        pics.append(pic)
    if pics:
        width = 1440
        row_heights = [max(p.height for p in pics[i : i + 2]) + 8 for i in range(0, len(pics), 2)]
        sheet = Image.new("RGB", (width, sum(row_heights)), "white")
        y = 0
        for i, row in enumerate(row_heights):
            for col, pic in enumerate(pics[i * 2 : i * 2 + 2]):
                sheet.paste(pic, (col * 720, y))
            y += row
        sheet.save(output, quality=91)
    return result


def numeric_rebuild(run, expected_edition):
    """Export a new report from JSON alone and prohibit model/data loading."""
    from unittest.mock import patch
    from rechunk.geometric.report import build_report, validate_report

    with tempfile.TemporaryDirectory() as temp:
        copy = Path(temp) / run.name
        for f in (run / "plan.json", run / "selection.json", *(run / "seeds").rglob("*.json")):
            dest = copy / f.relative_to(run)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(f, dest)
        with (
            patch("torch.load", side_effect=AssertionError("checkpoint load during report")),
            patch.object(
                Data, "open", side_effect=AssertionError("original dataset load during report")
            ),
        ):
            build_report(copy)
        result = validate_report(copy / "report")
        assert result["edition"] == expected_edition
        return result


def inspect(root, run, output, check_rebuild):
    plan = read(run / "plan.json")
    config = plan["config"]
    seed = config["seeds"][0]
    directory = run / "seeds" / str(seed) / "evaluate"
    evaluation = read(directory / "evaluation.json")
    data = Data.open(config["task"], root)
    assert evaluation["data_ids"] == data.ids and evaluation["split"] == "validation"
    with tempfile.TemporaryDirectory() as tmp:
        detached = Path(tmp) / "standalone-copy"
        shutil.copytree(run / "report", detached)
        html = (detached / "index.html").read_text()
        parser = LinkParser()
        parser.feed(html)
        assert parser.links and all(
            not urlparse(link).scheme
            and not Path(link).is_absolute()
            and ".." not in Path(link).parts
            and (detached / link).is_file()
            for link in parser.links
        )
        editions = {Path(link).parts[1] for link in parser.links if link.startswith("editions/")}
        assert len(editions) == 1
        ed = editions.pop()
        edition = detached / "editions" / ed
        man = read(edition / "manifest.json")
        for filename, sha in man["files"].items():
            assert file_hash(edition / filename) == sha
        preview = run.name + "-" + ed + "-frames-and-plots.jpg"
        movies = inspect_movies(edition, man, output / preview)
        quality = audited(data, evaluation["audits"], directory, edition / "numbers")
    record = dict(
        task=config["task"],
        scope=config["scope"],
        numeric_only_rebuild=numeric_rebuild(run, ed) if check_rebuild else None,
        study=config["study"],
        seed=seed,
        active_report_edition=ed,
        run_directory=run.name,
        git_at_inspection=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        plan_sha256=file_hash(run / "plan.json"),
        scientific_code_hash=plan["code_hash"],
        evaluation_sha256=file_hash(directory / "evaluation.json"),
        report_manifest_sha256=file_hash(run / "report" / "editions" / ed / "manifest.json"),
        physical_audits=quality,
        rollouts=rollouts(data, config, evaluation["rollouts"], directory),
        detached_report=dict(
            verified_local_sources_and_hrefs=len(parser.links),
            hashed_edition_files=len(man["files"]),
            png_and_pdf_figures=man["figures"],
            movies=movies,
            preview=preview,
        ),
        native_clock_seconds_per_command=0.1,
    )
    path = output / (run.name + ".json")
    path.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    print(
        f"{run.name}: edition {ed}; {len(movies)} film pairs; {quality['counts']}; output {path}",
        flush=True,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=Path("artifacts/geometric"))
    cli.add_argument("--runs", nargs="+", default=["pendulum_smoke", "pusht_smoke"])
    cli.add_argument("--out", type=Path, help="Directory for recomputed metrics and frame montages")
    cli.add_argument(
        "--check-numeric-rebuild",
        action="store_true",
        help="Rebuild from JSON in a clean directory and compare the edition hash",
    )
    args = cli.parse_args()
    output = args.out or args.root / "verification" / "inspection"
    output.mkdir(parents=True, exist_ok=True)
    for run_name in args.runs:
        inspect(args.root, args.root / "runs" / run_name, output, args.check_numeric_rebuild)
