"""Evaluation-only generation paths, student imitation and paired policy contrasts."""

import hashlib
from collections import defaultdict

import numpy as np

from rechunk.artifacts import write_json


def generation_trace(policy, history, cache, noise, M=None):
    """Return exact solver iterates under one fixed physical history and one draw."""
    if np.asarray(history).ndim != 1:
        raise ValueError("generation trace takes one physical decision")
    trace = []
    emitted = policy.sample(history, cache, noise, M, trace=trace)
    values = np.stack([x[0] for _, x in trace])
    return dict(
        method=policy.cfg["method"],
        solver=("DDIM" if policy.cfg["method"] == "DP" else "Euler"),
        computational_times=[t for t, _ in trace],
        evaluations=len(trace) - 1,
        normalized_iterates=values,
        native_unprojected_iterates=policy.ds.norm.decode_action(values),
        projected_chunk=emitted,
        source_cache=cache,
        noise=np.asarray(noise),
    )


def _rmse(a, b):
    """Euclidean error per command, root mean squared across the B-command prefix."""
    return float(np.sqrt(np.mean(np.sum(np.square(a - b), axis=-1))))


def evaluate_student(
    policy,
    ds,
    rows,
    *,
    seed,
    actual_histories=None,
    branch=None,
    predict=None,
    out=None,
    split="validation",
    final_frozen=False,
):
    """Hold the retained suffix and Gaussian draw fixed across both history inputs.

    rows are audit/held-out teacher records with native cache and B-command correction.
    Callbacks (row, student_first_B) -> metric dict must use a fixed forecast/audit
    start and the same expert follow-through for each comparison. Outputs are audit-only.
    """
    if split != "validation" and not (split == "test" and final_frozen):
        raise ValueError("student imitation is evaluated on held-out episodes")
    H, K, L = [policy.cfg[k] for k in ("H", "K", "L")]
    measured_width = L * ds.norm.d + 2 * (L - 1)
    results = []
    ids = set()
    for row in rows:
        e, t = row["episode_id"], row["t"]
        source = row.get("evaluation_source", "A")
        if source == "B":
            if (
                row.get("physical_cohort") != split
                or row.get("reference_split") != "validation"
                or row.get("attempted_demo_episode") not in ds.split[split]
                or row.get("verified_rollout_seed") is None
                or row.get("probe_verified") is not True
            ):
                raise ValueError(
                    "source B requires a verified physical cohort and pre-aligned validation reference"
                )
            reference_split = "validation"
            cluster_id = f"reset-{row['verified_rollout_seed']}"
        elif source == "A":
            reference_split = split
            cluster_id = f"episode-{e}"
        else:
            raise ValueError("unknown physical audit source")
        if e not in ds.split[reference_split]:
            raise ValueError(
                "student evaluation reference episode does not belong to declared split"
            )
        if any(
            row.get(k, v) != v
            for k, v in (("H", H), ("K", K), ("L", L), ("source_split", reference_split))
        ):
            raise ValueError("student and teacher comparison differs in horizons or split")
        key = row.get("example_id", f"{e}-{t}")
        if key in ids:
            raise ValueError("duplicate student evaluation ID")
        ids.add(key)
        # ID-specific streams keep rows invariant to filtering or gallery order.
        bits = list(
            np.frombuffer(hashlib.sha256(key.encode()).digest()[:16], dtype="<u4").astype(int)
        )
        trial = np.random.SeedSequence([seed, *bits])
        noise = np.random.default_rng(trial).standard_normal((H, 2), dtype=np.float32)
        hist = np.asarray(row["history"], np.float32)
        mask = np.asarray(row["history_mask"], np.float32)
        native_cache = np.asarray(row["cache"], np.float32)
        correction = np.asarray(row["final_commands"], np.float32)
        if (
            hist.shape != (measured_width,)
            or mask.shape != (2 * L - 1,)
            or native_cache.shape != (H - K, 2)
        ):
            raise ValueError("held-out student target has incompatible conditioning shapes")
        B = len(correction)
        if not (1 <= B <= K) or correction.shape != (B, 2):
            raise ValueError("invalid teacher correction shape")
        inputs = {"predicted_history": np.concatenate((hist, mask))}
        if actual_histories is not None and key in actual_histories:
            actual = np.asarray(actual_histories[key], np.float32)
            if actual.shape == (measured_width,):
                actual = np.concatenate((actual, mask))
            if actual.shape != inputs["predicted_history"].shape:
                raise ValueError("actual history has incompatible shape")
            inputs["actual_history"] = actual
        case = dict(
            example_id=key,
            episode_id=e,
            t=t,
            B=B,
            accepted=row.get("accepted"),
            evaluation_source=source,
            reference_split=reference_split,
            physical_cohort=split,
            cluster_id=cluster_id,
            physical_anchor=row.get("physical_anchor", t),
            evaluation_noise=noise,
            teacher_commands=correction,
            comparison={},
        )
        for condition, features in inputs.items():
            chunk = policy.sample(features, native_cache, noise)
            cmds = chunk[:B]
            case["comparison"][condition] = dict(
                commands=cmds,
                target_rmse=_rmse(cmds, correction),
                predicted_rejoin=predict(row, cmds) if predict else None,
                actual_rejoin=branch(row, cmds) if branch else None,
            )
        pair = case["comparison"]
        case["history_induced_command_rmse"] = (
            _rmse(pair["predicted_history"]["commands"], pair["actual_history"]["commands"])
            if "actual_history" in pair
            else None
        )
        results.append(case)
    summary = {}
    for condition in ("predicted_history", "actual_history"):
        groups = defaultdict(lambda: defaultdict(list))
        for item in results:
            if condition in item["comparison"]:
                groups[item["evaluation_source"]][item["cluster_id"]].append(
                    item["comparison"][condition]["target_rmse"]
                )
        by_source = {}
        for source, clusters in groups.items():
            means = [np.mean(v) for v in clusters.values()]
            by_source[source] = dict(
                cluster_balanced_mean_command_rmse=float(np.mean(means)),
                clusters=len(means),
                examples=sum(map(len, clusters.values())),
                cluster_unit="physical reset" if source == "B" else "demonstration episode",
            )
        overall = (
            next(iter(by_source.values()))["cluster_balanced_mean_command_rmse"]
            if len(by_source) == 1
            else None
        )
        summary[condition] = dict(
            episode_balanced_mean_command_rmse=overall,
            by_source=by_source,
            source_episodes=len({r["episode_id"] for r in results if condition in r["comparison"]}),
            examples=sum(g["examples"] for g in by_source.values()),
            aggregation="within-source only; each physical reset or demonstration episode receives equal weight",
        )
    result = dict(
        source_kind="student_imitation_evaluation",
        source_split=split,
        seed=seed,
        method=policy.cfg["method"],
        summary=summary,
        rows=results,
    )
    if out:
        write_json(out, result)
    return result


CONTRASTS = (("R+C", "F+C"), ("R+C", "R"), ("F+C", "F"), ("R", "F"), ("R+C", "DP"), ("F", "DP"))


def paired_contrasts(records, *, bootstrap_seed=1001, bootstrap_draws=2000):
    """records: rollout dictionaries plus task, method and pipeline_seed fields.

    Conditional paired CIs resample shared initialization IDs within pipeline seed.
    Across-seed summaries show every individual paired effect. They never pool rollouts
    or imply that repeated initializations estimate variability of the training pipeline.
    """
    if bootstrap_draws < 1:
        raise ValueError("bootstrap draw count must be positive")
    cells = defaultdict(lambda: defaultdict(dict))
    for r in records:
        if r.get("cache_mode", "native") != "native":
            continue
        keys = tuple(r[k] for k in ("task", "H", "K", "M", "disturbance", "pipeline_seed"))
        cell = cells[keys][r["method"]]
        if r["seed"] in cell:
            raise ValueError("duplicate rollout for a paired condition and initialization")
        cell[r["seed"]] = r
    rows = []
    for (task, H, K, M, magnitude, pipeline_seed), methods in sorted(cells.items()):
        extras = []
        if "R+E" in methods:
            extras.append(("R+C", "R+E"))
        for label in sorted(list(methods)):
            if label.startswith("R+C-p"):
                fraction = label.removeprefix("R+C-")
                extras.extend(
                    [(label, "F+C-" + fraction), (label, "R+C"), ("F+C-" + fraction, "F+C")]
                )
        for first, second in (*CONTRASTS, *extras):
            a, b = methods[first], methods[second]
            common = sorted(a.keys() & b.keys())
            differences = np.array(
                [float(a[i]["success"]) - float(b[i]["success"]) for i in common]
            )
            rng = np.random.default_rng(bootstrap_seed)
            ci = (
                np.quantile(
                    rng.choice(differences, (bootstrap_draws, len(common)), replace=True).mean(
                        axis=1
                    ),
                    [0.025, 0.975],
                ).tolist()
                if common
                else None
            )
            exposed = [
                i
                for i in common
                if a[i].get("exposed_commands", 0) and b[i].get("exposed_commands", 0)
            ]
            shared_diff = [float(a[i]["success"]) - float(b[i]["success"]) for i in exposed]
            rows.append(
                dict(
                    task=task,
                    H=H,
                    K=K,
                    M=M,
                    disturbance=magnitude,
                    pipeline_seed=pipeline_seed,
                    contrast=f"{first} minus {second}",
                    shared_initializations=len(common),
                    successes_only_first=int(np.count_nonzero(differences == 1))
                    if common
                    else None,
                    successes_only_second=int(np.count_nonzero(differences == -1))
                    if common
                    else None,
                    missing_from_first=sorted(b.keys() - a.keys()),
                    missing_from_second=sorted(a.keys() - b.keys()),
                    success_difference=float(differences.mean()) if common else None,
                    paired_within_seed_percentile_95=ci,
                    both_exposed=len(exposed),
                    success_difference_both_exposed=float(np.mean(shared_diff))
                    if shared_diff
                    else None,
                )
            )
    across = defaultdict(list)
    for row in rows:
        if row["success_difference"] is not None:
            k = tuple(row[t] for t in ("task", "H", "K", "M", "disturbance", "contrast"))
            across[k].append((row["pipeline_seed"], row["success_difference"]))
    return dict(
        within_seed=rows,
        bootstrap_draws=bootstrap_draws,
        bootstrap_seed=bootstrap_seed,
        across_seeds=[
            dict(
                task=k[0],
                H=k[1],
                K=k[2],
                M=k[3],
                disturbance=k[4],
                contrast=k[5],
                per_seed=dict(effects),
                mean_success_difference=float(np.mean([e for _, e in effects])),
            )
            for k, effects in across.items()
        ],
    )
