"""Versioned experimental designs, hash-bound selection and immutable stage receipts."""

from pathlib import Path

import yaml
from rechunk.artifacts import digest, file_hash, read, runtime, write_json
from .data import Data, SPECS

BASE = "48215330cdbc68464cfaa6c7c7ced384f4d7e24b"
STAGES = ("fit", "screen", "labels", "students", "evaluate", "report")
REPO = Path(__file__).resolve().parents[3]
FROZEN = (
    "H",
    "K",
    "L",
    "L_f",
    "M",
    "solver",
    "history_metric",
    "action_metrics",
    "edit_radius",
    "ccil_sigma",
    "ccil_history_radius",
    "support_k",
    "support_quantile",
    "replay_quantile",
    "replay_caps",
    "min_improvement",
    "min_coverage",
    "min_reliable",
    "wm_width",
    "policy_width",
    "synthetic_fraction",
    "B_panel",
    "mesh_intervals",
    "pusht_radius_panel",
    "ccil_sigma_panel",
    "diffusion_steps",
    "eval_seed_development",
    "eval_seed_final",
    "eval_phases",
    "eval_biases",
    "pulse_length",
    "pusht_magnitude",
    "wm_lr",
    "policy_lr",
    "policy_ema",
    "policy_clip_grad",
    "policy_weight_decay",
    "wm_batch",
    "policy_batch",
    "teacher_device",
    "eval_device",
)


def code_identity():
    # Plot-only revisions have no effect on a fitted checkpoint, bank, or score record.
    renderer = Path("geometric")
    files = sorted(
        f
        for f in (REPO / "src/rechunk").rglob("*.py")
        if not f.is_relative_to(REPO / "src/rechunk/single_trajectory")
        and not (
            f.parent.relative_to(REPO / "src/rechunk") == renderer and f.name.startswith("report")
        )
    )
    return digest([(str(f.relative_to(REPO)), file_hash(f)) for f in files])


def _telemetry_versions():
    # Deliberately narrow: only exact source pairs verified for this logging upgrade.
    return read(REPO / "configs/geometric/telemetry_compatibility.json")


def compatible_code(original, current):
    if original == current:
        return True
    pair = _telemetry_versions()["implementation"]
    isolated = _telemetry_versions()["isolated_single_trajectory"]
    return (original == pair["before"] and current == pair["after"]) or (
        original in (pair["before"], pair["after"]) and current == isolated
    )


def policy_source_hash(actual):
    pair = _telemetry_versions()["policy_source"]
    return pair["before"] if actual == pair["after"] else actual


def signed(payload):
    # Derived artifacts can carry their parent's signature. Sign only the new body.
    body = {k: v for k, v in payload.items() if k != "checksum"}
    return {**body, "checksum": digest(body)}


def checked(path):
    payload = read(path)
    checksum = payload.pop("checksum", None)
    if checksum != digest(payload):
        raise ValueError(f"Corrupt manifest {path}")
    return {**payload, "checksum": checksum}


def once(path, payload):
    if path.exists():
        if read(path) != payload:
            raise ValueError(f"Different immutable inputs at {path}. Use a new run directory.")
    else:
        write_json(path, payload)
    return path


def configured_metrics(config, spec, B):
    """Return SPD matrices on full normalized history and time-major flattened actions."""
    from .solvers import _metric, as64

    def resolve(value, dimension, name):
        if isinstance(value, str) and value == "identity":
            value = None
        elif not isinstance(value, (list, tuple)):
            raise ValueError(f"{name} must be 'identity' or a square SPD matrix")
        try:
            matrix = _metric(value, dimension, as64([]))
        except (ValueError, TypeError, RuntimeError) as exc:
            raise ValueError(
                f"Invalid {name}: expected a finite, symmetric positive-definite {dimension}x{dimension} matrix"
            ) from exc
        if not matrix.equal(matrix.T):
            raise ValueError(f"{name} must be symmetric")
        return matrix

    table = config.get("action_metrics", {})
    if not isinstance(table, dict):
        raise ValueError("action_metrics must map correction horizons B to metrics")
    return (
        resolve(config.get("history_metric", "identity"), spec.history_dim, "history_metric"),
        resolve(
            table.get(str(B), table.get(B, "identity")), B * spec.action_dim, f"action_metrics[{B}]"
        ),
    )


def config_at(path):
    raw = yaml.safe_load(path.read_text())
    base = raw.pop("inherits", None)
    cfg = {**(yaml.safe_load((path.parent / base).read_text()) if base else {}), **raw}
    from .solvers import DEFAULTS

    cfg["solver"] = {**DEFAULTS, **cfg.get("solver", {})}
    cfg.setdefault("history_metric", "identity")
    table = cfg.setdefault("action_metrics", {})
    if (
        not isinstance(table, dict)
        or any(
            not str(k).isdecimal() or str(int(k)) != str(k) or not 1 <= int(k) <= cfg["H"]
            for k in table
        )
        or len({str(k) for k in table}) != len(table)
    ):
        raise ValueError("action_metrics keys must be distinct integer horizons in [1,H]")
    # Round-trip tuple defaults to canonical JSON types.
    from rechunk.artifacts import serial

    cfg = serial(cfg)
    if cfg["scope"] not in ("development", "final") or cfg["task"] not in (
        "pusht",
        "pendulum_recovery",
    ):
        raise ValueError("Invalid task or explicit data scope")
    if (
        len(set(cfg["seeds"])) != len(cfg["seeds"])
        or not cfg["seeds"]
        or not set(cfg["families"]) <= {"fm", "dp"}
    ):
        raise ValueError("Invalid seeds or policy families")
    if cfg["study"] in ("geodesic", "paper") and cfg["scope"] != "final":
        raise ValueError("Paper and focused geodesic profiles must explicitly freeze final scope")
    if cfg["task"] == "pusht" and cfg["models"] != ["neural"]:
        raise ValueError("Push-T labels must use learned state dynamics")
    if (
        cfg["H"] != 16
        or cfg["K"] != 4
        or cfg["L_f"] != 8
        or cfg["L"] != 2
        or cfg["data_seed"] != 20261120
    ):
        raise ValueError("Geometric benchmarks require the declared native clock and data seed")
    if not (0 < cfg["synthetic_fraction"] < 1 and all(1 <= b <= cfg["H"] for b in cfg["B_panel"])):
        raise ValueError("Invalid mixture or correction horizon")
    # Validate all overrides, including those outside the current B screening panel.
    for B in set(cfg["B_panel"]) | {int(k) for k in table}:
        configured_metrics(cfg, SPECS[cfg["task"]], B)
    return cfg


def plan(config, root, run, device, selection=None, parent=None):
    config, root, run = Path(config).resolve(), Path(root).resolve(), Path(run).resolve()
    cfg = config_at(config)
    data = Data.open(cfg["task"], root)
    source = None
    if cfg["scope"] == "final":
        if not selection:
            raise ValueError("Final runs require --selection from a completed development pilot")
        sel = checked(selection)
        pilot = checked(Path(selection).resolve().parent / "plan.json")
        if (
            sel["task"] != cfg["task"]
            or sel["data_ids"] != data.ids
            or sel["scope"] != "development"
            or pilot["config"]["study"] != "pilot"
            or pilot["checksum"] != sel["plan_hash"]
        ):
            raise ValueError("Incompatible pilot selection or data parent")
        if freeze(Path(selection).resolve().parent)["checksum"] != sel["checksum"]:
            raise ValueError("Imported selection does not match the pilot screen")
        for key in FROZEN:
            if cfg[key] != sel["protocol"].get(key):
                raise ValueError(f"Final config contradicts selection rule for {key}")
        source = dict(path=str(Path(selection).resolve()), hash=file_hash(selection), record=sel)
    elif selection or parent:
        raise ValueError("Development studies cannot import final parents")
    ancestor = None
    if cfg["study"] == "geodesic":
        if not parent:
            raise ValueError("Focused geodesic study requires --parent-run")
        parent = Path(parent).resolve()
        prior = checked(parent / "plan.json")
        if (
            prior["config"]["study"] != "paper"
            or prior["config"]["task"] != cfg["task"]
            or prior["data_ids"] != data.ids
            or prior["selection"]["hash"] != source["hash"]
            or not compatible_code(pilot["code_hash"], prior["code_hash"])
            or cfg["seeds"] != prior["config"]["seeds"]
        ):
            raise ValueError("Incompatible parent paper run")
        for key in (*FROZEN, "fm_steps", "wm_steps", "wm_batch", "policy_batch", "train_proposals"):
            if cfg[key] != prior["config"][key]:
                raise ValueError(f"Parent mismatch: {key}")
        evidence = {}
        for seed in cfg["seeds"]:
            for stage in ("fit", "labels"):
                directory = stagepath(parent, seed, stage)
                record = checked(directory / "receipt.json")
                if (
                    record["parents"]["plan"] != prior["checksum"]
                    or file_hash(directory / "index.json") != record["files"]["index.json"]
                ):
                    raise ValueError("Invalid parent stage receipt")
                evidence[f"{seed}/{stage}"] = record["checksum"]
        ancestor = dict(path=str(parent), plan_hash=prior["checksum"], stages=evidence)
    elif parent:
        raise ValueError("--parent-run is for matched geodesic refinements")
    src = code_identity()
    ident = dict(
        config=cfg,
        device=device,
        root=str(root),
        data_ids=data.ids,
        selection=source,
        parent=ancestor,
        code_hash=src,
        audited_base=BASE,
    )
    path = run / "plan.json"
    if path.exists():
        old = checked(path)
        if not compatible_code(old["code_hash"], src) or any(
            old[k] != v for k, v in ident.items() if k != "code_hash"
        ):
            raise ValueError("Resolved plan or code changed; use a new run directory")
        return old
    plan = signed(
        dict(
            **ident,
            environment=runtime(),
            dependencies={s: list(STAGES[:i]) for i, s in enumerate(STAGES)},
            forecast_cost="Unknown until measured on this host. Solver stopping is data dependent.",
            model_fits=0 if ancestor else len(cfg["models"]) * len(cfg["seeds"]),
            proposer_fits=0 if ancestor else len(cfg["seeds"]) * len(cfg["families"]),
            max_augmented_students_per_seed=(
                3
                if ancestor
                else (7 if "fm" in cfg["families"] and "neural" in cfg["models"] else 0)
                + (2 if "dp" in cfg["families"] else 0)
                + (2 * len(set(cfg["models"]) - {"neural"}) if cfg["diagnostic_students"] else 0)
                + (3 if cfg["study"] in ("pilot", "smoke") else 0)
            ),
            stage_order=STAGES,
        )
    )
    write_json(path, plan)
    return plan


def stagepath(run, seed, stage):
    return run / "seeds" / str(seed) / stage


def footprint(directory):
    return {
        str(p.relative_to(directory)): file_hash(p)
        for p in sorted(directory.rglob("*"))
        if p.is_file()
        and p != directory / "receipt.json"
        and not p.name.endswith((".lock", ".tmp"))
    }


def receipt(directory, parents, *, validate=True):
    path = directory / "receipt.json"
    if not path.exists():
        return None
    r = checked(path)
    if r["parents"] != parents:
        raise ValueError(f"Changed stage parents at {directory}")
    if validate and r["files"] != footprint(directory):
        raise ValueError(f"Corrupt or missing stage output in {directory}")
    return r


def verify_plan(run, *, code=True):
    p = checked(run / "plan.json")
    if code and not compatible_code(p["code_hash"], code_identity()):
        raise ValueError("Implementation changed since planning. Start a newly planned run.")
    for src in [p["selection"]]:
        if src and file_hash(src["path"]) != src["hash"]:
            raise ValueError("Changed imported selection")
    if (
        p["parent"]
        and checked(Path(p["parent"]["path"]) / "plan.json")["checksum"] != p["parent"]["plan_hash"]
    ):
        raise ValueError("Changed parent paper configuration")
    if p["parent"]:
        for key, expected in p["parent"]["stages"].items():
            seed, stage = key.split("/")
            directory = stagepath(Path(p["parent"]["path"]), int(seed), stage)
            saved = checked(directory / "receipt.json")
            if (
                expected != saved["checksum"]
                or file_hash(directory / "index.json") != saved["files"]["index.json"]
            ):
                raise ValueError("Changed paper artifacts")
    return p


def freeze(run):
    p = verify_plan(run)
    c = p["config"]
    if c["scope"] == "final":
        return p["selection"]["record"]
    if len(c["seeds"]) != 1:
        raise ValueError("Development protocol selection is predeclared on one pilot seed")
    sdir = stagepath(run, c["seeds"][0], "screen")
    sr = checked(sdir / "receipt.json")
    index = read(sdir / "index.json")
    fit = checked(stagepath(run, c["seeds"][0], "fit") / "receipt.json")
    if (
        sr["parents"] != dict(plan=p["checksum"], fit=fit["checksum"])
        or file_hash(sdir / "index.json") != sr["files"]["index.json"]
    ):
        raise ValueError("Changed screening evidence")
    panels = [
        x
        for x in index["panels"]
        if x["method"] == "continuation"
        and x["family"] == "fm"
        and x["radius"] == c["edit_radius"]
        and x["model_kind"] == ("neural" if "neural" in c["models"] else c["models"][0])
    ]
    pens = c["task"] == "pendulum_recovery"
    eligible = [
        r["B"]
        for r in panels
        if r["reliable_fraction"] >= c["min_reliable"] and r["coverage"] >= c["min_coverage"]
    ]
    if not panels:
        raise ValueError("Missing validation continuation horizon panel")
    B = 4 if pens else min(eligible, default=None)
    tag = "fixed_pendulum_horizon" if pens else "selected" if B else "no_eligible_horizon"
    sel = signed(
        dict(
            task=c["task"],
            data_ids=p["data_ids"],
            scope=c["scope"],
            plan_hash=p["checksum"],
            evidence_hash=sr["checksum"],
            rule="Fixed B=4 for pendulum; smallest Push-T B with reliable>=0.9 and useful>=0.1 over all attempts at primary radius",
            B=B,
            status=tag,
            panels=panels,
            protocol={k: c[k] for k in FROZEN},
        )
    )
    once(run / "selection.json", sel)
    return sel
