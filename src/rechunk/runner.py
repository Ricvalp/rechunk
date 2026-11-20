"""Dispatch one immutable stage shard at a time. Fitting and diagnostics have distinct roots."""

from __future__ import annotations

import fcntl
from pathlib import Path
import time
import traceback

import numpy as np
import torch

from .artifacts import digest, file_hash, read, runtime, write_json
from .accounting import physical_budget
from .planning import build


class Unavailable(Exception):
    pass


class Run:
    def __init__(self, plan_path):
        self.plan_path = Path(plan_path).resolve()
        self.plan = read(self.plan_path)
        if self.plan != build(self.plan["config"]):
            raise ValueError("plan configuration/dependency checksum mismatch")
        if self.plan["over_budget"]:
            raise ValueError(f"budget exceeded: {self.plan['over_budget']}")
        self.root = self.plan_path.parents[2]
        self.run_id = self.plan_path.parent.name
        self.c = self.plan["config"]
        self.final = self.plan["scope"] == "final"
        self.jobs = {j["id"]: j for j in self.plan["jobs"]}

    def status_path(self, jid):
        return self.plan_path.parent / "jobs" / jid / "stage.json"

    def record(self, jid):
        p = self.status_path(jid)
        return read(p) if p.exists() else self.jobs[jid]

    def output(self, jid, key):
        info = self.record(jid)
        if info["status"] != "completed":
            raise Unavailable(f"dependency {jid}: {info.get('reason', info['status'])}")
        entry = info["outputs"][key]
        p = self.root / entry["path"]
        if not p.is_file() or file_hash(p) != entry["sha256"]:
            raise ValueError(f"corrupt stage product {p}")
        return p

    def run(self, jid, *, refresh_report=False):
        j = self.jobs[jid]
        if self.final and j["kind"] in ("recorded", "audit", "evaluate", "report", "proposals"):
            receipt = self.plan_path.parent / "frozen.json"
            if not receipt.exists() or read(receipt)["config_hash"] != self.plan["config_hash"]:
                raise ValueError(
                    "freeze the selected configuration before accessing final episodes"
                )
        lock = self.plan_path.parent / "writer.lock"
        with lock.open("a+") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX)
            return self._locked(j, refresh_report)

    def _locked(self, j, refresh_report=False):
        jid = j["id"]
        if refresh_report and j["kind"] != "report":
            raise ValueError("refresh is restricted to display products")
        if not refresh_report and self.record(jid)["status"] in ("completed", "not-run"):
            for k in self.record(jid).get("outputs", {}):
                self.output(jid, k)
            return self.record(jid)
        statuses = {d: self.record(d)["status"] for d in j["dependencies"]}
        if any(s not in ("completed", "not-run") for s in statuses.values()):
            raise ValueError(f"unfinished dependencies for {jid}: {statuses}")
        from .data import Dataset

        ds = Dataset.open(self.root, j["task"], self.c.get("train_limit"))
        parent = {d: digest(self.record(d)) for d in statuses}
        stage = {
            **j,
            "config_hash": self.plan["config_hash"],
            "resolved_config": self.c,
            "dataset_hash": ds.dataset_hash,
            "split_hash": ds.split_hash,
            "normalizer_hash": ds.normalizer_hash,
            "parents": parent,
            "environment": runtime(),
            "started_unix": time.time(),
            "status": "running",
            "physical_interface": {
                "dt": 0.1,
                "state": "px,py,bx,by,sin(theta),cos(theta)"
                if ds.task == "pusht"
                else "px,py,vx,vy",
                "projection": "absolute target clipped to [0,512]^2"
                if ds.task == "pusht"
                else "acceleration projected to Euclidean radius 2.5",
                **self.c["condition"],
            },
        }
        path = self.status_path(jid)
        write_json(path, stage)
        start = time.perf_counter()
        print(f"running {self.run_id} {jid}", flush=True)
        try:
            torch.set_num_threads(self.c.get("cpu_threads", 2))
            completed_steps = sum(self.record(k).get("physical_native_steps", 0) for k in self.jobs)
            remaining = self.c["caps"]["simulator_steps"] - completed_steps
            limit = remaining if j["kind"] in ("integrity", "audit", "evaluate") else 0
            with physical_budget(limit) as counter:
                inherited = None
                if "policy_axis_parent" in self.c:
                    from .policies.pilot_axes import reusable_stage

                    inherited = reusable_stage(self, j, ds)
                outputs = self.dispatch(j, ds) if inherited is None else inherited
                if inherited is not None:
                    stage["inherited_from"] = self.c["policy_axis_parent"]
            stage["physical_native_steps"] = counter["steps"]
            if not outputs:
                raise ValueError("empty stage completion")
            stage.update(
                status="completed",
                outputs={
                    k: dict(path=str(Path(p).resolve().relative_to(self.root)), sha256=file_hash(p))
                    for k, p in outputs.items()
                },
            )
        except Unavailable as exc:
            stage.update(status="not-run", reason=str(exc), outputs={})
        except BaseException as exc:
            stage.update(status="failed", reason=str(exc), traceback=traceback.format_exc())
            raise
        finally:
            stage["wall_seconds"] = time.perf_counter() - start
            write_json(path, stage)
        print(f"{stage['status']} {jid} ({stage['wall_seconds']:.1f}s)", flush=True)
        return stage

    def dispatch(self, j, ds):
        kind = j["kind"]
        prefix = j["id"].rsplit("/", 1)[0] + "/"
        get = lambda name, key: self.output(prefix + name, key)
        cfg = {**self.c["condition"], "seed": j["seed"], "device": self.c["device"]}
        s = j["settings"]

        def directory(group):
            p = self.root / group / self.run_id / j["id"]
            p.mkdir(parents=True, exist_ok=True)
            return p

        diag = "final_prediction_tests" if self.final else "development_diagnostics"
        split = "test" if self.final else "validation"
        if kind == "integrity":
            from .environments import verify_branch

            ds.verify_payloads()
            results = [verify_branch(ds, i, 4) for i in ds.split["validation"][:2]]
            return {
                "checks": write_json(directory("development_diagnostics") / "checks.json", results)
            }
        if kind == "wm":
            from .models import train

            w = {**self.c["world"], **cfg, **s}
            if s["family"] in ("lewm", "dino"):
                w["batch_size"] = min(32, w["batch_size"])
                w.update(self.c.get("visual", {}))
            ckpt = train(ds, w, directory("checkpoints"))
            return {"model": ckpt}
        if kind == "recorded":
            from .models import load_predictor, evaluate_recorded, diagnostic_model

            family = s["family"]
            out = directory(diag)
            models = (
                {
                    f: diagnostic_model(ds, f, L=cfg["L"])
                    for f in (
                        ["persistence", "velocity"] + (["linear"] if ds.task != "pusht" else [])
                    )
                }
                if family == "reference"
                else {family: load_predictor(get("wm-" + family, "model"), device=cfg["device"])}
            )
            results = {}
            for name, model in models.items():
                config = {
                    **self.c["world"],
                    **cfg,
                    "split": split,
                    "final_frozen": self.final,
                    "horizons": sorted({1, 2, 4, 8, 10, 16, 32, cfg["K"] + cfg["B"] + cfg["L_f"]}),
                }
                results[name] = evaluate_recorded(
                    ds, model, {**config, "model_name": name, "references": False}, out / name
                )
                if hasattr(model, "fit_report"):
                    results[name]["fit_report"] = model.fit_report
            return {"scores": write_json(out / "summary.json", results)}
        if kind == "policy":
            from .policies import train_policy, NoAcceptedLabels

            m = s["method"]
            pcfg = {**self.c["policy"], **cfg, **s, "method": m}
            warm_steps = pcfg.pop("warm_steps")
            pcfg.pop("bank_episodes", None)
            if m == "W0":
                pcfg["steps"] = warm_steps
            if m == "DP":
                pcfg["steps"] += warm_steps
            pcfg["bank_refresh"] = max(10, pcfg["steps"] // 2)
            out = directory("checkpoints")
            try:
                checkpoint = train_policy(
                    ds,
                    pcfg,
                    out,
                    warm_start=None if m in ("W0", "DP") else get("warm", "policy"),
                    labels=get("labels", "labels") if "+" in m else None,
                    resume=(out / "checkpoint.pt").exists(),
                )
            except NoAcceptedLabels:
                raise Unavailable("no_accepted_labels")
            return {"policy": checkpoint, "training": out / "manifest.json"}
        if kind == "proposals":
            from .evaluation.common import case_list
            from .policies import generate_proposals

            out = directory("proposals")
            result = {}
            for source, n in [
                ("train", self.c["production_cases"]),
                (split, self.c["audit_cases"]),
            ]:
                # Cases are fixed prior to optimization / filtering. Held-out proposals have a separate namespace.
                target = out if source == "train" else directory(diag)
                cases = case_list(
                    ds, source, n, cfg, 20261121 if source == "test" else 1301 + j["seed"]
                )
                write_json(target / (source + "-cohort.json"), cases)
                rows = generate_proposals(
                    ds,
                    get("R", "policy"),
                    [(x["episode_id"], x["t"]) for x in cases],
                    seed=2307 + j["seed"],
                    split=source,
                    device=cfg["device"],
                    final_frozen=self.final,
                )
                result[source] = write_json(
                    target / (source + ".json"),
                    [{**p, "phase": c["phase"]} for p, c in zip(rows, cases)],
                )
            return result
        teacher = {**cfg, **self.c["teacher"]}
        teacher.setdefault("edit_radius", 10.0 if ds.task == "pusht" else 0.625)
        if kind in ("labels", "audit"):
            from .models import load_predictor
            from .teachers import calibrate, build_labels

            family = self.c.get("central", "state")
            model_path = get("wm-" + family, "model")
            model = load_predictor(model_path, device="cpu")
            ensemble = ()
            if "ensemble" in self.c["world"]["families"]:
                members = load_predictor(get("wm-ensemble", "model"), device="cpu")
                ensemble = members.ensemble_members
            teacher.update(device="cpu", world_model_checkpoint_hash=file_hash(model_path))
            calibration = calibrate(
                ds,
                teacher,
                self.root / "calibration" / self.run_id / prefix,
                predictor=model,
                ensemble=ensemble,
            )
        if kind == "labels":
            out = directory("synthetic_training")
            manifest = build_labels(
                ds,
                read(get("proposals", "train")),
                model,
                calibration,
                teacher,
                out,
                ensemble=ensemble,
            )
            return {"labels": manifest}
        if kind == "audit":
            from .evaluation.audit import audit_case, starting_point, reference_bank
            from .evaluation.local import local_forecasts
            from .policies import load_policy

            out = directory(diag)
            r = load_policy(get("R", "policy"), ds)
            f = load_policy(get("F", "policy"), ds)
            refs = reference_bank(ds, cfg, "validation")
            names = []
            for i, proposal in enumerate(read(get("proposals", split))):
                seed = 5011 + j["seed"] + i + (200000 if self.final else 0)
                b, unavailable = starting_point(ds, proposal, r, cfg, seed, refs)
                if b is None:
                    row = unavailable
                else:
                    row = audit_case(ds, b, model, calibration, teacher, seed, ensemble)
                    row["local"] = local_forecasts(
                        ds, b, model, ensemble, calibration, cfg, seed, f, row["candidate"]
                    )
                name = f"case-{i:03d}.json"
                write_json(
                    out / name,
                    {
                        **row,
                        "id": name[:-5],
                        "case_seed": seed,
                        "split": split,
                        "proposal": proposal,
                    },
                )
                names.append(dict(file=name, sha256=file_hash(out / name)))
            return {"cases": write_json(out / "index.json", names)}
        if kind == "evaluate":
            from .evaluation.policy import rollout
            from .policies import load_policy

            out = directory("final_policy_tests" if self.final else "development_diagnostics")
            rows = []
            checkpoints = {}
            base_student_outputs = {}
            if self.c.get("axis_name") in ("unchanged-target", "mixture"):
                from .policies.pilot_axes import inherited_rollouts

                rows, base_student_outputs = inherited_rollouts(self, j, out)
            completed_names = {r["method"] for r in rows}
            for m in ["F", "R", "F+C", "R+C", "DP"] + [
                x["name"] for x in self.c.get("policy_controls", [])
            ]:
                if m in completed_names:
                    continue
                try:
                    checkpoint = get(m, "policy")
                except Unavailable as e:
                    rows.append(dict(method=m, status="not-run", reason=str(e), success=None))
                    continue
                if m != "DP":
                    checkpoints[m] = checkpoint
                device = self.c["evaluation_device"]
                policy = load_policy(checkpoint, ds, device=device)
                for M in self.c["evaluation_M"]:
                    for i in range(self.c["rollout_cases"]):
                        seed = self.c["evaluation_seed_base"] + i
                        for mag in (0, 10 if ds.task == "pusht" else 0.25):
                            row = rollout(
                                ds,
                                policy,
                                {
                                    **cfg,
                                    "episode_steps": self.c["episode_steps"],
                                    "evaluation_device": device,
                                },
                                seed,
                                mag,
                                M,
                            )
                            name = f"{m}-M{M}-s{seed}-d{mag}.json"
                            full = {
                                **row,
                                "method": m,
                                "training_seed": j["seed"],
                                "checkpoint_hash": file_hash(checkpoint),
                                "objective_method": policy.cfg["method"],
                                "synthetic_fraction": policy.cfg["synthetic_fraction"]
                                if "+" in policy.cfg["method"]
                                else 0,
                                "synthetic_target": (
                                    "unchanged_expert"
                                    if policy.cfg["method"] == "R+E"
                                    else "optimized"
                                    if "+" in policy.cfg["method"]
                                    else None
                                ),
                                "budget_mode": "matched" if M == cfg["M"] else "inference_only",
                            }
                            write_json(out / name, full)
                            rows.append(
                                {
                                    k: v
                                    for k, v in full.items()
                                    if k
                                    not in (
                                        "observations",
                                        "issued",
                                        "calls",
                                        "infos",
                                        "actual_perturbations",
                                    )
                                }
                                | dict(
                                    status="completed",
                                    file=name,
                                    sha256=file_hash(out / name),
                                    latency_ms=np.median([x["latency_ms"] for x in row["calls"]])
                                    if row["calls"]
                                    else None,
                                )
                            )
            from .evaluation.student import student_audit

            result = student_audit(self, j, ds, get("audit", "cases"), checkpoints, out)
            if base_student_outputs:
                from .policies.pilot_axes import merge_student_outputs

                result = merge_student_outputs(result, base_student_outputs)
            return {**result, "rollouts": write_json(out / "index.json", rows)}
        if kind == "report":
            from .reporting.gallery import report

            return report(self, j, ds, directory("reports"))
        raise ValueError(kind)
