"""Decode genuine saved continuation nodes and independently replay a pendulum example."""

import itertools
from pathlib import Path

import numpy as np
import torch

from rechunk.artifacts import file_hash, read
from rechunk.geometric.banks import rollout, vector
from rechunk.geometric.data import Data
from rechunk.geometric.evaluation import Branch
from rechunk.geometric.models import load_model
from rechunk.geometric.pipeline import verified_entry
from rechunk.geometric.protocol import checked, receipt, stagepath, verify_plan


def _stage(run, seed, stage, plan):
    if stage not in ("screen", "labels"):
        raise ValueError("Choose the validation screen or training labels stage")
    parents = {"plan": plan["checksum"]}
    for name in ("fit", "screen", "labels"):
        directory = stagepath(run, seed, name)
        if name == "labels":
            sel = (
                checked(run / "selection.json")
                if plan["config"]["scope"] == "development"
                else plan["selection"]["record"]
            )
            parents["selection"] = sel["checksum"]
        record = receipt(directory, parents)
        if not record or record["status"] != "completed":
            raise ValueError(f"{directory} has no completed, verifiable stage receipt")
        if name == stage:
            return directory, record
        parents[name] = record["checksum"]


def _choose(run, directory, index, family, kind, radius, case_id):
    # The validation protocol uses one fixed pendulum horizon. Restrict to the
    # primary radius; paired controls and CCIL have records for the same IDs.
    parent = directory / "attempts" / family / kind
    accepted = []
    early = []
    explicit = None
    for name in index["attempt_files"]:
        path = run / name
        if path.parent.parent != parent or not path.parent.name.endswith("-continuation"):
            continue
        row = read(path)
        if row["method"] != "continuation" or row["edit_radius"] != radius:
            continue
        if not row["accepted"]:
            if case_id == row["id"]:
                raise ValueError(f"Case {case_id} was rejected ({row['primary_reason']})")
            continue
        edit = np.linalg.norm(np.asarray(row["candidate_actions"]) - row["expert_block"])
        item = edit, row["id"], path
        accepted.append(item)
        if row["t"] in (4, 8, 12):
            early.append(item)
        if row["id"] == case_id:
            explicit = item
    if not accepted:
        raise ValueError(f"No accepted {family}/{kind} continuation cases in this stage")
    cohort = early or accepted
    clock_rule = "prefix starts 4, 8, 12" if early else "all prefix starts (early cohort empty)"
    median = float(np.median([v[0] for v in cohort]))
    if case_id is not None:
        if explicit is None:
            raise ValueError(f"No accepted {family}/{kind} continuation case {case_id}")
        selected = explicit
        rule = "explicit case ID"
    else:
        # Either central order statistic is equally near the exact median of
        # an even cohort. Select by ID, including any repeated central norms.
        ordered = sorted(item[0] for item in cohort)
        central = {ordered[(len(cohort) - 1) // 2], ordered[len(cohort) // 2]}
        selected = min((item for item in cohort if item[0] in central), key=lambda v: v[1])
        rule = f"closest to median native torque-edit L2 among accepted {clock_rule}; tie by ID"
    return selected[2], {
        "rule": rule,
        "cohort_size": len(cohort),
        "cohort": clock_rule,
        "median_edit_norm": median,
        "case_edit_norm": float(selected[0]),
    }


def _match(actual, expected, what, atol=2e-11):
    actual, expected = np.asarray(actual), np.asarray(expected)
    if actual.shape != expected.shape or not np.allclose(actual, expected, atol=atol, rtol=0):
        raise ValueError(f"Saved and reconstructed {what} disagree")


def _phase(histories, data):
    h = np.asarray(histories)
    previous = data.norm.decode_obs(h[..., :1])[..., 0]
    current = data.norm.decode_obs(h[..., 1:2])[..., 0]
    return np.stack((current, (current - previous) / data.spec.dt), axis=-1)


def _branch(data, eid, start, commands):
    """Use exactly the recovery evaluator's native dynamics and terminal rules."""
    branch = Branch(data, eid, start)
    for command in commands:
        if not np.isfinite(command).all() or not np.array_equal(data.project(command), command):
            raise ValueError("Saved torque violates the native pendulum limits")
        if branch.done:
            raise ValueError(f"Branch terminated before the endpoint at step {branch.t}")
        branch.issue(command, command, 0.0, False)
    _match(branch.applied, commands, "native applied torques", atol=0)
    if branch.t != start + len(commands):
        raise ValueError("Native replay clock differs from the saved action clock")
    return np.column_stack((np.ravel(branch.poses), np.ravel(branch.velocities)))


def build_case(
    run: Path, seed: int, family: str, kind: str, case_id: str | None, stage: str = "screen"
) -> dict:
    run = Path(run).resolve()
    plan = verify_plan(run, code=False)
    c = plan["config"]
    if c["task"] != "pendulum_recovery" or seed not in c["seeds"]:
        raise ValueError("Expected a planned pendulum recovery seed")
    if family not in c["families"] or kind not in c["models"]:
        raise ValueError("The chosen family or world model is absent from the plan")
    data = Data.open(c["task"], plan["root"])
    directory, stage_record = _stage(run, seed, stage, plan)
    index = read(directory / "index.json")
    path, selection = _choose(run, directory, index, family, kind, c["edit_radius"], case_id)
    row = checked(path)
    fit = read(stagepath(run, seed, "fit") / "index.json")
    model_entry = next(v for v in fit["models"] if v["model_kind"] == kind)
    proposer_entry = next(v for v in fit["proposers"] if v["family"] == family)
    model_path = verified_entry(run, model_entry)
    verified_entry(run, proposer_entry)
    bank_entry = next(v for v in index["banks"] if v["family"] == family)
    bank = checked(verified_entry(run, bank_entry))
    source = next(v for v in bank["rows"] if v["id"] == row["id"])
    split = "validation" if stage == "screen" else "train"
    eid, t, q, K, B, H = (row[k] for k in ("episode_id", "t", "q", "K", "B", "H"))
    if not (
        row["bank_path"] == bank_entry["path"]
        and row["bank_hash"] == bank_entry["hash"]
        and row["model_hash"] == model_entry["hash"]
        and bank["proposer_hash"]
        == source["proposer_hash"]
        == row["proposer_hash"]
        == proposer_entry["hash"]
        and data.ids
        == plan["data_ids"]
        == bank["data_ids"]
        == source["data_ids"]
        == row["data_ids"]
        and all(
            row[k] == source[k]
            for k in ("episode_id", "t", "q", "K", "H", "family", "split", "seed")
        )
        and index["split"] == bank["split"] == row["split"] == split
        and eid in data.split[split]
        and row["model_kind"] == kind
        and row["family"] == family
        and row["method"] == "continuation"
        and row["accepted"]
        and row["solver"]["success"]
        and row["seed"] == seed
        and K == c["K"]
        and H == c["H"]
        and q == t + K
        and t in data.correction_times(eid, H, K, B, row["L_f"])
    ):
        raise ValueError("Attempt lineage or clocks disagree with the source run")
    ep = data.episode(eid)
    expert_prefix = np.asarray(ep.actions[t:q])
    policy_prefix = np.asarray(source["applied_prefix"])
    expert = np.asarray(ep.actions[q : q + B])
    corrected = np.asarray(row["candidate_actions"])
    _match(expert_prefix, row["expert_prefix"], "expert prefix")
    _match(policy_prefix, row["applied_prefix"], "policy prefix")
    _match(policy_prefix, source["applied_chunk"][:K], "applied policy chunk")
    _match(expert, row["expert_block"], "reference torque block")
    _match(data.history(eid, t), source["history"], "prefix start history")
    _match(data.history(eid, q + B), row["recorded_endpoint"], "recorded endpoint history")
    _match(corrected, row["label"]["target"][:B], "accepted label")
    _match(ep.actions[q + B : q + H], row["label"]["target"][B:], "expert suffix")
    solver = row["solver"]
    model = load_model(data, model_path, device="cpu", dtype=torch.float64)
    h0 = vector(source["history"])
    pe, pp, ue = (vector(data.norm.action(x)) for x in (expert_prefix, policy_prefix, expert))
    htarget = np.asarray(row["model_target"])
    knots = []
    tolerance = float(solver["endpoint_tolerance"])
    with torch.inference_mode():
        expert_query = rollout(model, h0, pe)[-1]
        expert_model = rollout(model, expert_query, ue)
        _match(expert_model[-1], htarget, "model target history")
        _match(expert_query, row["model_anchor"], "model anchor")
        final_prefix = rollout(model, h0, pp)
        _match(final_prefix, row["prefix_path"], "model prefix path")
        _match(final_prefix[-1], row["predicted_query"], "model query")
        for node in solver["trace"]:
            if not node["accepted"]:
                continue
            s, u = node["s"], vector(node["U"])
            h = rollout(model, h0, pe + s * (pp - pe))[-1]
            _match(h, node["h"], f"prefix-interpolated source at s={s}")
            states = rollout(model, h, u)
            residual = float(np.max(np.abs(states[-1].numpy() - htarget)))
            _match(residual, node["residual_inf"], f"endpoint residual at s={s}")
            if residual > tolerance or u.shape != (B, 1):
                raise ValueError(f"Infeasible saved continuation node at s={s}")
            knots.append(
                {
                    "s": s,
                    "residual_inf": residual,
                    "torque": data.norm.decode_action(u.numpy())[:, 0],
                    "phase": _phase(states, data),
                }
            )
        if (
            not knots
            or knots[0]["s"] != 0
            or knots[-1]["s"] != 1
            or any(b["s"] <= a["s"] for a, b in itertools.pairwise(knots))
        ):
            raise ValueError("Continuation trace lacks an ordered, accepted path from 0 to 1")
        _match(knots[0]["torque"], expert[:, 0], "s=0 action block")
        _match(knots[-1]["torque"], corrected[:, 0], "s=1 action block")
        _match(states, np.asarray(row["predicted_path"])[: B + 1], "saved corrected trajectory")
        unchanged_model = rollout(model, final_prefix[-1], ue)
        _match(
            unchanged_model,
            np.asarray(row["unchanged_path"])[: B + 1],
            "unchanged model trajectory",
        )
    recorded = np.array([data.ep_state(eid, i) for i in range(t, q + B + 1)])
    physical_expert = _branch(data, eid, t, np.concatenate((expert_prefix, expert)))
    unchanged = _branch(data, eid, t, np.concatenate((policy_prefix, expert)))
    physical_correction = _branch(data, eid, t, np.concatenate((policy_prefix, corrected)))
    _match(physical_expert, recorded, "independent expert replay")
    _match(unchanged[: K + 1], physical_correction[: K + 1], "common native policy prefix", atol=0)
    return {
        "stage": stage,
        "split": split,
        "seed": seed,
        "family": family,
        "model_kind": kind,
        "case_id": row["id"],
        "episode_id": eid,
        "t": t,
        "q": q,
        "K": K,
        "B": B,
        "H": H,
        "dt": data.spec.dt,
        "selection": selection,
        "provenance": {
            "plan_sha256": plan["checksum"],
            "stage_checksum": stage_record["checksum"],
            "attempt_path": str(path.relative_to(run)),
            "attempt_sha256": file_hash(path),
            "bank_path": bank_entry["path"],
            "bank_sha256": bank_entry["hash"],
            "model_path": model_entry["path"],
            "model_sha256": model_entry["hash"],
            "proposer_sha256": proposer_entry["hash"],
            "data_ids": data.ids,
            "solver_problem_hash": solver["problem_hash"],
        },
        "endpoint_tolerance": tolerance,
        "model_target_phase": _phase(htarget, data),
        "recorded_endpoint_phase": recorded[-1],
        "knots": knots,
        "model_unchanged_phase": _phase(unchanged_model, data),
        "native": {
            "expert_prefix": recorded[: K + 1],
            "policy_prefix": unchanged[: K + 1],
            "expert": recorded[K:],
            "unchanged": unchanged[K:],
            "corrected": physical_correction[K:],
        },
        "torque": {
            "expert_prefix": expert_prefix[:, 0],
            "policy_prefix": policy_prefix[:, 0],
            "expert": expert[:, 0],
            "corrected": corrected[:, 0],
        },
    }
