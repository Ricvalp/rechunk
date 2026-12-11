"""Diagnostic endpoint-preserving continuation in native absolute Push-T commands.

The prefix itself parameterizes the model's post-prefix history: each endpoint
call first replays the prefix. A directional derivative through that call is
therefore (partial E / partial h) dh, including the complete model memory.
The solver never constructs a metric or a Jacobian in DINO's latent space.
"""

import csv
import math
import os
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch

from rechunk.artifacts import digest, file_hash, read, write_json
from rechunk.geometric import solvers
from rechunk.geometric.protocol import checked

from .data import Pool
from .model import load_teacher
from .wm_evaluation import history

ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / "artifacts/single_trajectory"
SELECTED = "5baa02f015c4f7aca5fddfa812afa1ce493c4bafd13bb893ae09a21e762c6a54"


class LocalEndpoint:
    def __init__(self, base, record, anchor, endpoint):
        world = base / "runs/expanded_4800/world"
        selection = checked(world / "world_model_readiness.json")
        ckpt = world / selection["checkpoint"]
        if (
            selection["selected_model"] != "kinematic"
            or selection["checkpoint_hash"] != SELECTED
        ):
            raise ValueError("Unexpected kinematic checkpoint")
        fit = checked(ckpt.parent / "fit.json")
        if fit["selected_update"] != 4700 or fit["selected_sha256"] != SELECTED:
            raise ValueError("Unexpected kinematic selection update or digest")
        self.pool = Pool.open(base / "expanded")
        self.model = load_teacher(self.pool, ckpt)
        self.initial = torch.as_tensor(
            history(
                self.pool.norm,
                {
                    "previous_obs": record["states"][anchor - 1],
                    "obs": [record["states"][anchor]],
                    "previous_action": record["actions_abs"][anchor - 1],
                },
            ),
            dtype=torch.float64,
        )
        self.kind = endpoint
        self.metadata = {
            "checkpoint": str(ckpt),
            "sha256": file_hash(ckpt),
            "selected_update": fit["selected_update"],
            "dataset": self.pool.ids,
            "precision": "float64",
            "device": "cpu",
        }

    def features(self, prefix, recovery):
        h = self.initial
        commands = torch.cat((prefix, recovery), dim=0)
        for action in self.pool.norm.action(commands).unbind():
            h = self.model(h, action)
        if self.kind == "full-history":
            return h
        from .ivp_observable import native_moments

        return native_moments(self.pool.norm.decode_obs(h[6:12]))


class ReplayEndpointProblem:
    """Expose the frozen composite prefix-to-endpoint map to the continuation solver."""

    chart = solvers.IdentityChart()

    def __init__(
        self,
        endpoint,
        expert_prefix,
        applied_prefix,
        reference,
        metric_xy,
        max_edit,
        identity,
        projected=False,
        progress_model=None,
    ):
        self.endpoint = endpoint
        self.progress_model = progress_model
        self.last_progress = time.monotonic()
        self.pe, self.ppi, self.ue = expert_prefix, applied_prefix, reference
        self.h0 = expert_prefix.new_zeros(
            1
        )  # provides scalar dtype/device for path parameter
        self.R = torch.diag(reference.new_tensor(metric_xy).repeat(len(reference)))
        self.max_edit = max_edit
        self.admissibility_rollout = projected
        self.projected = projected
        started = time.perf_counter()
        self.he = self.source(self.h0.new_tensor(0))
        self.hq = self.source(self.h0.new_tensor(1))
        with torch.no_grad():
            self.reference_features = self.endpoint(self.pe, self.ue).detach()
            self.y = self.project(self.reference_features)
        self.reference_seconds = time.perf_counter() - started
        self.problem_hash = digest(
            {
                "identity": identity,
                "pe": solvers.array(self.pe),
                "ppi": solvers.array(self.ppi),
                "ue": solvers.array(self.ue),
                "reference": solvers.array(self.y),
                "Rxy": metric_xy,
                "max_edit": max_edit,
            }
        )

    def source(self, s):
        if self.progress_model and time.monotonic() - self.last_progress >= 20:
            print(
                f"{self.progress_model}: evaluating source at s={float(s.detach()):.5f}",
                flush=True,
            )
            self.last_progress = time.monotonic()
        return (self.pe + s * (self.ppi - self.pe)).flatten()

    def project(self, raw):
        if self.projected:
            from .ivp_observable import project_observable

            return project_observable(raw, self.reference_features)
        return raw

    def roll(self, prefix, actions):
        return self.project(self.endpoint(prefix.reshape_as(self.pe), actions))

    def trajectory(self, prefix, actions):
        # The solver's terminal verification requests a path. Only the proposed
        # rejoin observation is constrained and recorded in this diagnostic.
        return self.roll(prefix, actions)[None, :]

    def admissible(self, prefix, actions):
        margins = {
            "prefix_min": prefix.min(),
            "prefix_max": 512 - prefix.max(),
            "control_min": actions.min(),
            "control_max": 512 - actions.max(),
            "edit_budget": self.max_edit
            - torch.linalg.vector_norm(actions - self.ue, dim=1).max(),
        }
        if self.projected:
            from .ivp_observable import observable_margins

            with torch.no_grad():
                raw = self.endpoint(prefix.reshape_as(self.pe), actions)
                chart = observable_margins(raw, self.reference_features)
            margins.update(
                zip(
                    ("visible_area", "axis_gap", "axis_chart"),
                    chart.unbind(),
                    strict=True,
                )
            )
        return margins


def solver_settings(kind, *, integration_atol=None, endpoint_atol=None):
    # Units of integration error and edit radius are absolute target pixels.
    # Observable coordinates are pixel-scaled; the native full-history endpoint
    # instead uses the original normalized history-coordinate convention.
    integration_atol = 0.02 if integration_atol is None else integration_atol
    if endpoint_atol is None:
        endpoint_atol = 0.02 if kind == "projected" else 1e-8
    for flag, value in (
        ("--integration-atol", integration_atol),
        ("--endpoint-atol", endpoint_atol),
    ):
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"{flag} must be finite and positive")
    return {
        "endpoint_atol": endpoint_atol,
        "endpoint_rtol": 0.0,
        "compat_atol": 1e-8,
        "compat_rtol": 1e-6,
        "svd_atol": 1e-10,
        "svd_rtol": 1e-7,
        "condition_limit": 1e7,
        "integration_atol": integration_atol,
        "integration_rtol": 0.0,
        "ds_initial": 0.25,
        "ds_max": 0.25,
        "ds_min": 1 / 1024,
        "max_steps": 128,
        "max_rejected": 64,
        "max_derivative_calls": 2500,
        "max_model_transitions": 1000000,
        "damping": 0.0,
    }


def gradient_probe(problem):
    """Local JVPs versus central differences with explicit perturbation units."""
    s = problem.h0.new_tensor(0.5)
    prefix = problem.source(s)
    u = problem.ue
    index = torch.arange(len(u), device=u.device, dtype=u.dtype)
    v = torch.stack((torch.cos(0.37 * index), torch.sin(0.37 * index)), dim=-1)
    results = {}
    for key, fn, x, direction, sizes in [
        (
            "prefix_parameter",
            lambda level: problem.roll(problem.source(level), u),
            s,
            torch.ones_like(s),
            (0.05, 0.025),
        ),
        (
            "corrective_commands_px",
            lambda controls: problem.roll(prefix, controls),
            u,
            v,
            (0.125, 0.0625),
        ),
    ]:
        _, ad = torch.func.jvp(fn, (x,), (direction,))
        checks = []
        with torch.no_grad():
            for eps in sizes:
                fd = (fn(x + eps * direction) - fn(x - eps * direction)) / (2 * eps)
                error = float(torch.linalg.vector_norm(fd - ad))
                checks.append(
                    {
                        "epsilon": eps,
                        "central_difference": solvers.array(fd),
                        "disagreement_l2": error,
                        "relative_to_jvp": error / float(ad.norm())
                        if ad.norm()
                        else None,
                    }
                )
        results[key] = {
            "direction": solvers.array(direction),
            "jvp": solvers.array(ad),
            "checks": checks,
        }
    return results


def initial_tangent(problem, settings):
    """Expose the terms in the user's equation at the expert initial condition."""
    p = problem
    s = p.h0.new_tensor(0.0)
    _, v = torch.func.jvp(
        lambda level: p.roll(p.source(level), p.ue), (s,), (torch.ones_like(s),)
    )
    d = torch.func.jacrev(lambda u: p.roll(p.he, u))(p.ue).reshape(len(p.y), -1)
    result = {
        "s": 0.0,
        "A_dh_ds": solvers.array(v),
        "D": solvers.array(d),
        "R_diagonal": solvers.array(p.R.diag()),
    }
    try:
        du, info = solvers.weighted_step(d, v, p.R, settings)
        result.update(
            dU_ds=solvers.array(du.reshape_as(p.ue)),
            linearized_endpoint_drift=solvers.array(v + d @ du),
            **info,
        )
    except solvers.Failure as exc:
        result.update(status=exc.status, details=exc.details)
    return result


def eligible_recordings(base):
    root = base / "dino_pretrained"
    families = {r["id"]: r for r in read(root / "input/families.json")}
    cases = {}
    for row in read(root / "results/metrics.json")["episodes"]:
        episode = row["episode"]
        fam = families[episode]
        if fam["repo_dynamics_split"] == "test":
            continue
        if fam["canonical_original"] != row["original_family"]:
            raise ValueError(
                f"Recording split or family mismatch for episode {episode}"
            )
        cases[episode] = (fam, row["source_sha256"])
    return cases


def prefix_start_range(model, k, b, horizon, n_states):
    if min(k, b) <= 0 or horizon < b:
        raise ValueError("K and B must be positive, and H must be at least B")
    if model in ("both", "dino") and (k % 5 or b % 5):
        raise ValueError("DINO-WM requires K and B divisible by 5 native commands")
    return (10 if model in ("both", "dino") else 1), n_states - 1 - k - horizon


def load_record(base, episode):
    cases = eligible_recordings(base)
    if episode not in cases:
        raise ValueError(
            f"--episode must be one of the eligible publisher validation IDs {sorted(cases)}"
        )
    fam, expected_sha = cases[episode]
    path = base / "dino_pretrained/input/episodes" / f"episode_{episode:03d}.npz"
    sha = file_hash(path)
    if sha != expected_sha:
        raise ValueError(f"Publisher episode {episode}: input digest mismatch")
    with np.load(path, allow_pickle=False) as archive:
        record = {key: archive[key] for key in archive.files}
    if len(record["states"]) != fam["n"]:
        raise ValueError(f"Publisher episode {episode}: catalogue length mismatch")
    return record, fam, sha


def write_targets(directory):
    """Export the saved native H-command chunks, retaining failed branches as empty cells."""
    directory = Path(directory)
    run = read(directory / "run.json")
    models = run["model_names"]
    if set(models) != set(run["models"]):
        raise ValueError(
            "All requested model attempts must have completed before target export"
        )
    columns = ["command_from_query", "archive_tick", "phase", "expert_x", "expert_y"]
    for model in models:
        columns.extend((f"{model}_x", f"{model}_y"))
    with tempfile.NamedTemporaryFile(
        mode="w", dir=directory, newline="", delete=False
    ) as f:
        writer = csv.writer(f)
        writer.writerow(columns)
        for i, expert in enumerate(run["expert_continuation"]):
            row = [
                i,
                run["q"] + i,
                "corrective" if i < run["B"] else "expert_tail",
                *expert,
            ]
            for model in models:
                target = run["models"][model]["target"]
                row.extend((None, None) if target is None else target[i])
            writer.writerow(row)
    os.replace(f.name, directory / "targets.csv")


def run(args):
    record, family, source_sha = load_record(args.base, args.episode)
    t, k, b, horizon = args.t, args.k, args.b, args.h
    models = ["local", "dino"] if args.model == "both" else [args.model]
    first, last = prefix_start_range(args.model, k, b, horizon, len(record["states"]))
    if last < first:
        raise ValueError(
            f"Episode {args.episode} is too short for K={k}, B={b}, H={horizon}"
        )
    if not first <= t <= last:
        raise ValueError(
            f"Episode {args.episode} requires a prefix start between {first} and {last} inclusive for K={k}, B={b}, H={horizon}"
        )
    if "dino" in models and args.endpoint == "full-history":
        raise ValueError("DINO-WM requires --endpoint projected")
    if args.max_steps < 1:
        raise ValueError("--max-steps must be a positive accepted-step budget")
    settings = solver_settings(
        args.endpoint,
        integration_atol=getattr(args, "integration_atol", None),
        endpoint_atol=getattr(args, "endpoint_atol", None),
    )
    settings["max_steps"] = args.max_steps
    max_rejected = getattr(args, "max_rejected", None)
    if max_rejected is not None:
        if max_rejected < 1:
            raise ValueError("--max-rejected must be a positive rejected-trial budget")
        settings["max_rejected"] = max_rejected
    seconds = getattr(args, "max_seconds", None)
    if seconds is not None:
        if not math.isfinite(seconds) or seconds <= 0:
            raise ValueError(
                "--max-seconds must be a positive finite solver time budget"
            )
        settings["max_wall_seconds"] = seconds
    if (
        not all(
            math.isfinite(x)
            for x in (args.dx, args.dy, args.r_x, args.r_y, args.max_edit)
        )
        or min(args.r_x, args.r_y, args.max_edit) <= 0
    ):
        raise ValueError(
            "Finite offsets, positive diagonal action weights and a positive edit radius are required"
        )
    if args.device == "cuda" and "dino" in models and not torch.cuda.is_available():
        raise ValueError("Requested CUDA device unavailable")
    torch.set_num_threads(1)
    torch.manual_seed(0)
    # Copy to float64 before constructing the altered prefix or it may be rounded.
    native = np.asarray(record["actions_abs"], dtype=np.float64)
    pe = native[t : t + k]
    ppi = pe + np.array([args.dx, args.dy])
    ue = native[t + k : t + k + b]
    continuation = native[t + k : t + k + horizon]
    if (
        np.min(native[t : t + k + horizon]) < 0
        or np.max(native[t : t + k + horizon]) > 512
    ):
        raise ValueError("Reference contains out-of-bounds actions")
    if not np.all(np.isfinite(ppi)) or np.min(ppi) < 0 or np.max(ppi) > 512:
        lower = -pe.min(axis=0)
        upper = 512 - pe.max(axis=0)
        raise ValueError(
            f"Prefix offset ({args.dx:g}, {args.dy:g}) exits the 512 px arena. "
            f"For episode {args.episode}, step {t}, K={k}, use dx in "
            f"[{lower[0]:g}, {upper[0]:g}] and dy in [{lower[1]:g}, {upper[1]:g}] px."
        )
    out = args.out or args.base / "ivp_diagnostics" / datetime.now(UTC).strftime(
        "%Y%m%dT%H%M%S.%fZ"
    )
    result = {
        "study": "exploratory Push-T endpoint-preserving IVP",
        "episode": args.episode,
        "canonical_original": family["canonical_original"],
        "local_family_split": family["repo_dynamics_split"],
        "source_sha256": source_sha,
        "t": t,
        "K": k,
        "B": b,
        "H": horizon,
        "q": t + k,
        "offset_xy": [args.dx, args.dy],
        "metric_xy": [args.r_x, args.r_y],
        "max_accepted_steps": args.max_steps,
        "max_rejected_trials": settings["max_rejected"],
        "max_solver_seconds": seconds,
        "integration_atol": settings["integration_atol"],
        "endpoint_atol": settings["endpoint_atol"],
        "max_command_edit_px": args.max_edit,
        "endpoint_kind": args.endpoint,
        "model_names": models,
        "expert_prefix": pe,
        "applied_prefix": ppi,
        "expert_continuation": continuation,
        "units": "native absolute Push-T targets on [0,512]^2 at 10 Hz",
        "solver_h_fields": "flattened applied prefix; actual internal model history recomputed from initial context",
        "solver_rollout_horizons": [b],
        "solver_work_units": "underlying solver native-length accounting; each actual endpoint evaluation additionally replays the prefix, and DINO advances in five-command groups",
        "production_label": False,
        "models": {},
    }
    out.mkdir(parents=True, exist_ok=False)
    print(f"Saving this exploratory run to {out.resolve()}", flush=True)
    write_json(out / "run.json", result)
    # Import visual dependencies only for the projected readout. Full history
    # can be evaluated from the state checkpoint without torchvision.
    if args.endpoint == "projected":
        observable_info = {
            "coordinates": [
                "pusher x",
                "pusher y",
                "visible T centroid x",
                "visible T centroid y",
                "40 times the visible T principal-axis angle relative to the expert axis",
            ],
            "units": "native arena pixels; last coordinate is radians times 40 pixels",
            "model_target": "each model's own expert replay defines the fixed numeric target and angle chart",
            "dino_pusher": "analytic pusher under the canonical known controller; visible T moments from the float-valued decoded DINO forecast",
        }
    else:
        observable_info = {
            "coordinates": "normalized previous and current poses (xy, T xy, sin/cos) plus previous absolute target"
        }
    result["observable"] = observable_info
    for name in models:
        if name == "local":
            adapter = LocalEndpoint(args.base, record, t, args.endpoint)
            device = "cpu"
        else:
            from .dino_endpoint import DinoEndpoint

            device = args.device
            adapter = DinoEndpoint(args.base / "dino_pretrained", record, t, device)
        print(f"{name}: integrating K={k}, B={b} at native tick {t}", flush=True)
        seed_tensors = [
            torch.as_tensor(v, device=device, dtype=torch.float64)
            for v in (pe, ppi, ue)
        ]
        params = {
            "metric_xy": result["metric_xy"],
            "max_edit": args.max_edit,
            "identity": {
                "model": name,
                "source_sha256": source_sha,
                "t": t,
                "checkpoint": adapter.metadata,
                "observable": observable_info,
            },
        }
        p = ReplayEndpointProblem(
            adapter.features,
            *seed_tensors,
            projected=args.endpoint == "projected",
            progress_model=name,
            **params,
        )
        probes = gradient_probe(p)
        with torch.no_grad():
            unchanged = p.roll(p.hq, p.ue)
        solver = solvers.solve(p, "continuation", settings=settings)
        candidate = np.array(solver["U"]) if solver["success"] else None
        target = (
            np.concatenate((candidate, continuation[b:]))
            if candidate is not None
            else None
        )
        before = float((unchanged - p.y).abs().max())
        row = {
            "status": solver["status"],
            "gradient_probe": probes,
            "initial_tangent": initial_tangent(p, solver["settings"]),
            "model_info": adapter.metadata,
            "corrective_actions": candidate,
            "target": target,
            "expert_endpoint": solvers.array(p.y),
            "expert_unprojected_features": solvers.array(p.reference_features),
            "unchanged_endpoint": solvers.array(unchanged),
            "unchanged_residual_inf": before,
            "unchanged_within_tolerance": before <= solver["endpoint_tolerance"],
            "model_corrected_endpoint": solver["rollout"][-1]
            if solver["success"]
            else None,
            "solver": solver,
        }
        result["models"][name] = row
        write_json(out / "run.json", result)
        nodes = [r for r in solver["trace"] if r["accepted"]]
        progress = (
            f"last accepted s={nodes[-1]['s']:.6g}" if nodes else "no accepted node"
        )
        failed_margins = (
            solver["trace"][-1].get("details", {}).get("failed", [])
            if solver["status"] == "inadmissible" and solver["trace"]
            else []
        )
        reason = f" (failed {', '.join(failed_margins)})" if failed_margins else ""
        print(
            f"{name} returned {solver['status']}{reason}, {progress}, "
            f"{max(0, len(nodes) - 1)}/{settings['max_steps']} accepted advances. "
            f"Unchanged residual {before:.5g}, corrected {solver.get('residual_inf')}, "
            f"tolerance {solver['endpoint_tolerance']:.3g}",
            flush=True,
        )
    from .ivp_diagnostic_audit import audit_and_plot

    audit = audit_and_plot(
        out,
        episode_id=args.episode,
        reset_seed=family["canonical_original"],
        anchor=t,
        states=record["states"],
        actions_abs=native,
        altered_prefix=ppi,
        b=b,
        horizon=horizon,
        projected=args.endpoint == "projected",
        candidates={
            name: row["corrective_actions"] for name, row in result["models"].items()
        },
    )
    from .ivp_trace import plot_trace

    plot_trace(out)
    write_targets(out)
    for name in ("unchanged", *models):
        error = audit["comparisons"].get(name, {}).get("rejoin")
        if error is not None:
            print(
                f"Simulator rejoin with {name}: T position error {error['block_px']:.3f} px, "
                f"angle error {error['angle_deg']:.3f} deg",
                flush=True,
            )
    return out
