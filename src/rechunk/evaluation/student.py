"""Independent physical student imitation audits, linked to the original teacher branches."""

from collections import defaultdict, deque
from pathlib import Path

import numpy as np

from rechunk.artifacts import file_hash, read, write_json
from rechunk.environments import make_env, replay, verified_demo_env
from rechunk.models import load_predictor
from rechunk.policies import load_policy
from rechunk.policies.diagnostics import evaluate_student, generation_trace

from .audit import Branch, metric, model_forecast, run_branch
from .common import measured_history


def _restore(ds, case, *, visual=False):
    """Restore from the exact previously verified starting protocol, before the common prefix."""
    row = case["candidate"]
    evidence = case["verification"]
    source = case["source"]
    if source == "A":

        def open_env():
            return verified_demo_env(ds, row["episode_id"], row["t"], evidence)
    elif source == "B" and evidence["probe_verified"]:

        def open_env():
            env, states, _ = replay(
                ds.task, None, evidence["pre_prefix_commands"], evidence["reset_seed"]
            )
            if len(states) != len(evidence["pre_prefix_commands"]) + 1 or not np.allclose(
                states[-1], case["initial"], rtol=0, atol=evidence["probe_tolerance"]
            ):
                env.close()
                raise ValueError("student branch failed saved source B starting tolerance")
            return env
    else:
        raise ValueError("student physical audit requires a verified starting branch")
    rgb = None
    if visual:
        L = row["L"]
        if source == "A":
            ep = ds.episode(row["episode_id"])
            rgb = ep.images[np.maximum(0, np.arange(row["t"] - L + 1, row["t"] + 1))]
        elif case.get("initial_rgb") is not None:
            rgb = np.asarray(case["initial_rgb"], dtype=np.uint8)
        else:
            # Legacy physical audit records retain exact reset and issued commands.
            # Render only the verified causal context in an independent engine.
            env = make_env(ds.task, evidence["reset_seed"])
            try:
                frames = deque([env.render().copy()], maxlen=L)
                for u in evidence["pre_prefix_commands"]:
                    _, _, _, info = env.step(u)
                    if not np.allclose(info["issued_action"], u, atol=1e-12, rtol=0):
                        raise ValueError("visual source B replay changed an issued command")
                    frames.append(env.render().copy())
                if not np.allclose(
                    env.state, case["initial"], rtol=0, atol=evidence["probe_tolerance"]
                ):
                    raise ValueError("visual source B replay changed the anchor")
                while len(frames) < L:
                    frames.appendleft(frames[0])
                rgb = np.stack(frames)
            finally:
                env.close()
    return Branch(
        open_env,
        np.asarray(case["pre_observations"]),
        np.asarray(case["pre_issued"]).reshape(-1, 2),
        np.asarray(row["anchor_history"]),
        np.asarray(row["chunk"]),
        case["source_cache"],
        row["episode_id"],
        row["t"],
        case["physical_time"],
        source,
        evidence,
        rgb,
    )


def _rejoin_summary(rows):
    """Describe label validity separately from whether the physical teacher helped."""
    groups = defaultdict(list)
    for row in rows:
        ref = row["teacher_and_reference"]
        source = row.get("evaluation_source", ref.get("source", "A"))
        cluster = row.get("cluster_id", row["example_id"] if source == "B" else row["episode_id"])
        unchanged = ref["unchanged"].get("metrics")
        teacher = (ref["teacher"] or {}).get("metrics")
        for condition, sample in row["comparison"].items():
            actual = (sample["actual_rejoin"] or {}).get("metrics")
            if unchanged is None or teacher is None:
                intervention = "incomplete teacher endpoint"
            else:
                intervention = (
                    "teacher helped"
                    if unchanged["G"] > teacher["G"]
                    else "teacher tied or worsened"
                )
            for stratum in ("all", "accepted" if row["accepted"] else "rejected", intervention):
                groups[condition, stratum, source].append(
                    dict(
                        episode=cluster,
                        command_rmse=sample["target_rmse"],
                        actual_gain_vs_unchanged=unchanged["G"] - actual["G"]
                        if unchanged and actual
                        else None,
                        actual_cost_above_teacher=actual["G"] - teacher["G"]
                        if teacher and actual
                        else None,
                    )
                )
    result = []
    for (condition, stratum, source), cases in groups.items():
        group = dict(
            condition=condition,
            stratum=stratum,
            source=source,
            cases=len(cases),
            cluster_unit="physical reset" if source == "B" else "demonstration episode",
            contributing_episodes=len({r["episode"] for r in cases}),
        )
        for key in ("command_rmse", "actual_gain_vs_unchanged", "actual_cost_above_teacher"):
            episodes = defaultdict(list)
            for r in cases:
                if r[key] is not None:
                    episodes[r["episode"]].append(r[key])
            group[key] = dict(
                episode_balanced_mean=float(np.mean([np.mean(v) for v in episodes.values()]))
                if episodes
                else None,
                valid_cases=sum(map(len, episodes.values())),
                valid_episodes=len(episodes),
            )
        result.append(group)
    return result


def student_audit(run, job, ds, audit_index_path, methods_to_checkpoint_paths, output_dir):
    index = Path(audit_index_path)
    out = Path(output_dir) / "student_audit"
    cfg = {**run.c["condition"], **run.c["teacher"]}
    K, L = cfg["K"], cfg["L"]
    split = "test" if run.final else "validation"
    prefix = job["id"].rsplit("/", 1)[0] + "/"
    model_path = run.output(prefix + "wm-" + run.c.get("central", "state"), "model")
    model = load_predictor(model_path, device="cpu")
    heldout, actual_hist, data = [], {}, {}
    cases = []
    for item in read(index):
        path = index.parent / item["file"]
        if file_hash(path) != item["sha256"]:
            raise ValueError("audit case hash mismatch")
        case = read(path)
        if case["status"] != "completed":
            cases.append(dict(id=case["id"], status=case["status"], reason=case.get("reason")))
            continue
        key = case["id"]
        row = dict(case["candidate"], example_id=key)
        if row["world_model_checkpoint_hash"] != file_hash(model_path):
            raise ValueError("student and teacher forecast checkpoint differ")
        if case["split"] != split or case["proposal"]["episode_id"] not in ds.split[split]:
            raise ValueError("student audit case outside frozen physical/proposal cohort")
        row.update(
            evaluation_source=case["source"],
            physical_cohort=split,
            attempted_demo_episode=case["proposal"]["episode_id"],
            reference_split=row["source_split"],
            verified_rollout_seed=case["verification"].get("reset_seed"),
            probe_verified=case["verification"].get("probe_verified", False),
            physical_anchor=case["physical_time"],
        )
        b = _restore(ds, case, visual=getattr(model, "visual", False))
        unchanged = case["branches"]["unchanged"]
        pre = np.asarray(unchanged["native"][:K])
        issued = np.asarray(unchanged["issued"][:K])
        if len(pre) == K:
            h, mask = measured_history(
                ds, np.concatenate((b.observations, pre)), np.concatenate((b.issued, issued)), L
            )
            actual_hist[key] = np.concatenate((h, mask))
        heldout.append(row)
        data[key] = (case, b, pre, issued)
        cases.append(
            dict(
                id=key,
                status="completed",
                source=b.source,
                prefix_steps=len(pre),
                accepted=row["accepted"],
                rejection_reasons=row["rejection_reasons"],
            )
        )

    def evaluate_commands(row, corrected, *, physical):
        case, b, pre, issued = data[row["example_id"]]
        ep = ds.episode(b.eid)
        commands = np.concatenate(
            (b.chunk[:K], corrected, np.asarray(row["reference_follow_commands"]).reshape(-1, 2))
        )
        if physical:
            branch = run_branch(ds, b, cfg, ep, commands)
            if (
                len(branch["native"][:K]) != len(pre)
                or not np.allclose(branch["native"][:K], pre, atol=1e-8, rtol=0)
                or not np.allclose(branch["issued"][:K], issued, atol=1e-8, rtol=0)
            ):
                raise ValueError("student execution diverged before its commanded intervention")
            return branch
        trajectory = model_forecast(ds, model, b, commands, ep, L)["native"]
        return dict(native=trajectory, metrics=metric(ds, b, cfg, ep, trajectory, commands))

    outputs, measures = {}, {}
    for method, ckpt in methods_to_checkpoint_paths.items():
        policy = load_policy(ckpt, ds, device=run.c["evaluation_device"])
        eval_seed = job["seed"] + 55013
        result = evaluate_student(
            policy,
            ds,
            heldout,
            seed=eval_seed,
            split=split,
            final_frozen=run.final,
            actual_histories=actual_hist,
            branch=lambda r, u: evaluate_commands(r, u, physical=True),
            predict=lambda r, u: evaluate_commands(r, u, physical=False),
        )
        result.update(
            checkpoint_hash=file_hash(ckpt),
            model_hash=file_hash(model_path),
            audit_index_hash=file_hash(index),
            task=ds.task,
            pipeline_seed=job["seed"],
        )
        for student, row in zip(result["rows"], heldout, strict=True):
            case, b, _, _ = data[student["example_id"]]
            student["teacher_and_reference"] = {
                "initial": case["initial"],
                "reference": case["reference"],
                "source": b.source,
                "physical_time": case["physical_time"],
                "unchanged": case["branches"]["unchanged"],
                "teacher": case["branches"].get("corrected"),
                "H": row["H"],
                "K": K,
            }
            features = np.r_[row["history"], row["history_mask"]]
            student["generation"] = generation_trace(
                policy, features, row["cache"], student["evaluation_noise"]
            )
            if policy.cfg["method"] in ("R", "R+C", "R+E"):
                native = np.asarray(student["generation"]["projected_chunk"])
                student["cache_sensitivity"] = {}
                for mode, cache in (("absent", None), ("stale", case["source_cache"])):
                    if mode == "stale" and (cache is None or not len(cache)):
                        student["cache_sensitivity"][mode] = None
                        continue
                    changed = policy.sample(features, cache, student["evaluation_noise"])
                    rms = lambda seq: float(np.sqrt(np.mean(np.sum(seq**2, axis=-1))))
                    student["cache_sensitivity"][mode] = dict(
                        commands=changed,
                        paired_H_rmse=rms(changed - native),
                        paired_B_rmse=rms((changed - native)[: row["B"]]),
                        first_B_teacher_rmse=rms(
                            changed[: row["B"]] - np.asarray(row["final_commands"])
                        ),
                    )
            np.testing.assert_allclose(
                student["generation"]["projected_chunk"][: row["B"]],
                student["comparison"]["predicted_history"]["commands"],
                rtol=1e-5,
                atol=1e-5,
            )
        result["rejoin_by_stratum"] = _rejoin_summary(result["rows"])
        path = write_json(out / (method + ".json"), result)
        outputs["student-" + method] = path
        measures[method] = dict(
            file=path.name,
            sha256=file_hash(path),
            summary=result["summary"],
            rejoin_by_stratum=result["rejoin_by_stratum"],
        )
    outputs["student-imitation"] = write_json(
        out / "index.json",
        dict(
            cases=cases,
            methods=measures,
            source_kind="student_imitation_evaluation",
            split=split,
            dataset_hash=ds.dataset_hash,
        ),
    )
    return outputs
