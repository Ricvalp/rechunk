"""Development-only forecasts and action-response measurements, always on shared inputs."""

import tempfile
from pathlib import Path

import numpy as np
import torch

from rechunk.artifacts import digest, file_hash, write_json
from rechunk.data import Dataset
from rechunk.geometric import data as geometric_data
from rechunk.geometric import models as geometric_models
from rechunk.geometric.protocol import checked, signed
from rechunk.models.dynamics import Context
from rechunk.models.training import load_predictor
from rechunk.models.trajectory_eval import model_metadata

from .model import load_teacher, rollout, wm_settings

COMPONENTS = ("pusher_px", "block_px", "angle_deg")


def angle_diff(x):
    return np.arctan2(np.sin(x), np.cos(x))


def native_errors(pred, true):
    e = np.asarray(pred) - np.asarray(true)
    return np.stack(
        (
            np.linalg.norm(e[..., :2], axis=-1),
            np.linalg.norm(e[..., 2:4], axis=-1),
            np.abs(np.rad2deg(angle_diff(e[..., 4]))),
        ),
        axis=-1,
    )


def required_horizons(c, b):
    if not (1 <= b <= c["H"] and 1 <= c["K"] <= c["H"] and c["L_f"] >= 0):
        raise ValueError("Invalid execution or correction horizon")
    return sorted(
        {1, c["K"], b, c["K"] + b, c["H"], c["K"] + c["H"], c["K"] + b + c["L_f"]}
    )


def history(norm, row):
    return np.r_[
        norm.obs(np.asarray(row["previous_obs"], float)),
        norm.obs(np.asarray(row["obs"][0], float)),
        norm.action(np.asarray(row["previous_action"], float)),
    ]


def _predict(data, model, row):
    obs = np.asarray(row["obs"], float)
    commands = np.asarray(row["actions"], float)
    if (
        obs.shape != (len(commands) + 1, 5)
        or commands.shape != (len(obs) - 1, 2)
        or not np.isfinite(obs).all()
    ):
        raise ValueError("Invalid forecast case clock or native coordinates")
    if isinstance(model, str):
        y = np.broadcast_to(obs[0], obs.shape).copy()
        if model == "velocity":
            v = obs[0] - row["previous_obs"]
            v[4] = angle_diff(v[4])
            y += np.arange(len(obs))[:, None] * v
        return y
    norm, fn = model
    h = torch.tensor(history(norm, row), dtype=torch.float64)
    a = h.new_tensor(norm.action(commands))
    with torch.inference_mode():
        tr = rollout(fn, h, a)
        native = norm.decode_obs(tr[:, 6:12]).cpu().numpy()
    return np.r_[obs[0:1], native]


def _historical(config):
    repo = Path(__file__).resolve().parents[3]
    options = config.get("historical", {})
    benchmarks = {}
    evidence = {}
    root = Path(options.get("root", repo / "artifacts"))
    geo = Path(
        options.get(
            "geometric_checkpoint",
            root / "geometric/runs/pusht_smoke/seeds/17/fit/neural/model.pt",
        )
    )
    legacy = Path(
        options.get(
            "state_checkpoint",
            root
            / "checkpoints/rechunk-world-model-forecasts-20261126/pusht/ensemble-s20-536ffb6d849f/selected.pt",
        )
    )
    for name, path in [
        ("previous_geometric", geo),
        ("previous_ensemble_member", legacy),
    ]:
        if not path.is_file():
            evidence[name] = {
                "status": "unavailable",
                "reason": "checkpoint_missing",
                "path": str(path),
            }
            continue
        if name == "previous_geometric":
            data = geometric_data.Data.open("pusht", root / "geometric")
            fn = geometric_models.load_model(data, path)
        else:
            data = Dataset.open(root, "pusht")
            model_metadata(path, data, root)
            m = load_predictor(path).double().eval()
            if m.L != 2:
                raise ValueError(
                    "Historical baseline requires a different measured history"
                )

            def fn(h, a, member=m):
                return member.advance(Context(h), a).h

        benchmarks[name] = (data.norm, fn)
        evidence[name] = {
            "path": str(path),
            "sha256": file_hash(path),
            "status": "measured",
            "scope": "Historical split; archived families can overlap the new development split.",
        }
    return benchmarks, evidence


def _full_episodes(pool, seed):
    # A full sequence from each held-out family, selected by hash independently of learned errors.
    representatives = {}
    for eid in pool.split["validation"]:
        ep = pool.episode(eid)
        if len(ep.actions) < 2:
            continue
        family = str(pool.metadata(eid)["family"])
        rank = digest(["full-episode", seed, eid])
        if family not in representatives or rank < representatives[family][0]:
            representatives[family] = (rank, eid)
    rows = []
    for group, (_, eid) in sorted(representatives.items()):
        ep = pool.episode(eid)
        rows.append(
            {
                "id": f"full-{eid}",
                "group": group,
                "distribution": "full_episode",
                "cohort": "all",
                "episode_id": eid,
                "t": 1,
                "previous_obs": ep.obs[0],
                "previous_action": ep.actions[0],
                "obs": ep.obs[1:],
                "actions": ep.actions[1:],
                "contacts": None,
            }
        )
    return rows


def _terminal_fn(data, model, h, a):
    # Convert the complete terminal history back to two native poses and previous native target.
    last = rollout(model, h, data.norm.action(a))[-1]
    obs = data.norm.decode_obs(last[:12].reshape(2, 6))
    return torch.cat((obs.flatten(), data.norm.decode_action(last[12:])))


def _physical_vector(row, name, commands):
    poses = np.asarray(row[name], float)[-2:]
    if poses.shape != (2, 5):
        raise ValueError("Physical response has an incomplete endpoint")
    return np.r_[poses.reshape(-1), commands[-1]]


def difference(a, b):
    out = np.asarray(a) - np.asarray(b)
    out[[4, 9]] = angle_diff(out[[4, 9]])
    return out


def _response_stats(learned, actual, floor):
    mag = float(np.linalg.norm(actual))
    predmag = float(np.linalg.norm(learned))
    return {
        "observed": mag,
        "predicted": predmag,
        "cosine": (
            float(np.clip(np.dot(learned, actual) / (mag * predmag), -1, 1))
            if mag >= floor and predmag > 1e-14
            else (0.0 if mag >= floor else None)
        ),
        "relative_error": float(np.linalg.norm(learned - actual) / max(mag, floor)),
        "near_zero": mag < floor,
    }


def _components(v, radius):
    tr = v[[2, 3, 7, 8]]
    rot = v[[4, 9]] * radius
    return {
        "block": np.r_[tr, rot],
        "translation": tr,
        "rotation": rot,
        "pusher": v[[0, 1, 5, 6]],
        "last_command": v[-2:],
    }


def action_response(pool, model, row, gate):
    h = torch.tensor(history(pool.norm, row), dtype=torch.float64)
    a = h.new_tensor(row["actions"])
    v = h.new_tensor(row["direction"])
    eps = row["epsilon"]
    if (
        eps <= 0
        or v.shape != a.shape
        or not torch.isfinite(v).all()
        or torch.max(v.norm(dim=-1)) == 0
    ):
        raise ValueError("Missing or invalid native direction")
    fn = lambda u: _terminal_fn(pool, model, h, u)
    base, grad = torch.func.jvp(fn, (a,), (v,))
    high, low = (fn(a + s * eps * v).detach().numpy() for s in (1, -1))
    base, grad = base.detach().numpy(), grad.detach().numpy()
    actions = a.numpy()
    direction = v.numpy()
    mid = _physical_vector(row, "obs", actions)
    plus = _physical_vector(row, "plus", actions + eps * direction)
    minus = _physical_vector(row, "minus", actions - eps * direction)
    fd = difference(plus, minus) / (2 * eps)
    one_plus = difference(plus, mid) / eps
    one_minus = difference(mid, minus) / eps
    real = _components(fd, gate["rotation_radius_px"])
    learned = _components(grad, gate["rotation_radius_px"])
    metrics = {
        k: _response_stats(learned[k], g, gate["response_floor"])
        for k, g in real.items()
    }
    # Finite predictions in both directions are compared directly to measured endpoint poses;
    # action identity and pusher derivative never enter the block sensitivity criterion.
    plus_error = native_errors(high[:10].reshape(2, 5), plus[:10].reshape(2, 5))
    minus_error = native_errors(low[:10].reshape(2, 5), minus[:10].reshape(2, 5))
    contact_series = [
        np.asarray(row[key]) for key in ("contacts", "contacts_plus", "contacts_minus")
    ]
    if any(not np.isin(cs, [0, 1]).all() for cs in contact_series):
        raise ValueError("Physical response needs measured contact flags")
    contacts = [cs.astype(bool) for cs in contact_series]
    if any(len(cs) != len(actions) + 1 for cs in contacts):
        raise ValueError("Incomplete contact evolution")
    switch = any(np.any(cs[1:] != cs[:-1]) for cs in contacts) or any(
        np.any(contacts[0] != cs) for cs in contacts[1:]
    )
    regime = "switch" if switch else "sustained" if contacts[0].all() else "free"
    return dict(
        **{
            k: row[k]
            for k in ("id", "group", "episode_id", "t", "B", "kind", "epsilon")
        },
        regime=regime,
        metrics=metrics,
        origin_kind=row.get("origin_kind", "recorded"),
        source_t=row.get("source_t", row["t"]),
        native_jvp=grad,
        centered=fd,
        sim_plus=one_plus,
        sim_minus=one_minus,
        model_plus=difference(high, base) / eps,
        model_minus=difference(base, low) / eps,
        contacts=[c.tolist() for c in contacts],
        finite_errors_plus=plus_error[-1],
        finite_errors_minus=minus_error[-1],
        finite_change_error_plus=_components(
            difference(high, base) - difference(plus, mid), gate["rotation_radius_px"]
        )["block"],
        finite_change_error_minus=_components(
            difference(low, base) - difference(minus, mid), gate["rotation_radius_px"]
        )["block"],
    )


def implementation_check(data, model, cases, seed):
    rng = np.random.default_rng(seed)
    rows = []
    for r in cases[:8]:
        h = torch.tensor(history(data.norm, r), dtype=torch.float64)
        a = h.new_tensor(r["actions"][: min(4, len(r["actions"]))])
        if len(a) == 0:
            continue
        dh = h.new_tensor(rng.normal(size=h.shape))
        du = h.new_tensor(rng.normal(size=a.shape))
        fn = lambda x, u: rollout(model, x, data.norm.action(u))[-1]
        for tag, x, y in (
            ("history", dh, torch.zeros_like(du)),
            ("commands", torch.zeros_like(dh), du),
        ):
            _, j = torch.func.jvp(fn, (h, a), (x, y))
            eps = 1e-5
            fd = (fn(h + eps * x, a + eps * y) - fn(h - eps * x, a - eps * y)) / (
                2 * eps
            )
            err = float((j - fd).abs().max())
            bound = 1e-7 + 2e-5 * float(fd.abs().max())
            rows.append(
                {
                    "id": r["id"],
                    "direction": tag,
                    "max_abs_error": err,
                    "tolerance": bound,
                    "fd_magnitude": float(fd.norm()),
                    "passed": err <= bound,
                }
            )
    return {"passed": bool(rows) and all(v["passed"] for v in rows), "rows": rows}


def _array_file(path, arrays):
    # Never leave a partial array file visible after interrupt.
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".npz") as tmp:
        np.savez_compressed(tmp, **arrays)
        tmp.flush()
        import os
        import shutil

        stage = path.with_suffix(".npz.tmp")
        shutil.copyfile(tmp.name, stage)
        os.replace(stage, path)


def verified_bank(data, path, config):
    sensor = config.get("contact_sensor")
    if sensor == "pusher_T":
        from .collision_audit import verify_contact_bank

        return verify_contact_bank(path, data)
    if sensor is not None:
        raise ValueError(f"Unknown physical contact sensor {sensor}")
    bank = checked(path)
    if "contact_audit_checksum" in bank:
        raise ValueError(
            "An audited bank requires its matching pusher–T contact protocol"
        )
    return bank


def evaluate_models(data, out, config, bank_path):
    from .readiness import gate_settings

    out = Path(out)
    bank = verified_bank(data, bank_path, config)
    cfg = wm_settings(config)
    gate = gate_settings(config)
    if (
        bank["split"] != "validation"
        or bank["data_ids"] != data.ids
        or bank["domain"] != config["domain"]
    ):
        raise ValueError("Development bank disagrees with frozen data or domain")
    benchmarks, older = _historical(config)
    variants = list(cfg["widths"])
    models = {
        v: (data.norm, load_teacher(data, out / v / "selected.pt")) for v in variants
    }
    models.update(benchmarks)
    models.update(persistence="persistence", velocity="velocity")
    sig = digest(
        [
            bank["checksum"],
            {v: file_hash(out / v / "selected.pt") for v in variants},
            data.ids,
            gate,
            older,
            file_hash(__file__),
            {k: config[k] for k in ("H", "K", "B_panel", "L_f")},
        ]
    )
    dest = out / "development_evaluation.json"
    if dest.exists():
        r = checked(dest)
        if r["signature"] != sig or r["arrays_sha256"] != file_hash(
            out / "forecasts.npz"
        ):
            raise ValueError("World-model evaluation inputs changed")
        return r
    fs = list(bank["forecasts"]) + _full_episodes(data, cfg["seed"])
    if len({r["id"] for r in fs}) != len(fs):
        raise ValueError("Duplicate validation case")
    arrays = {}
    scores = []
    horizons = sorted(
        set.union(*(set(required_horizons(config, b)) for b in config["B_panel"]))
    )
    for r in fs:
        cid = r["id"]
        obs = np.asarray(r["obs"], float)
        n = len(obs) - 1
        e = r["episode_id"]
        if e not in data.split["validation"] or str(data.metadata(e)["family"]) != str(
            r["group"]
        ):
            raise ValueError("Invalid validation group")
        arrays[cid + "_truth"] = obs
        arrays[cid + "_actions"] = np.asarray(r["actions"], float)
        for name, model in models.items():
            pred = _predict(data, model, r)
            arrays[cid + "_" + name] = pred
            errors = native_errors(pred[1:], obs[1:])
            for horizon in sorted({h for h in horizons if h <= n} | {n}):
                scores.append(
                    {
                        "id": cid,
                        "group": r["group"],
                        "episode": e,
                        "t": r["t"],
                        "distribution": r["distribution"],
                        "cohort": r["cohort"],
                        "cohorts": r.get("horizon_cohorts", {}).get(
                            str(horizon), r.get("cohorts", [])
                        ),
                        "magnitude": r.get("requested_magnitude"),
                        "applied_offset": r.get("max_applied_offset"),
                        "prefix_scale": r.get("prefix_scale"),
                        "prefix_type": r.get("prefix_type"),
                        "horizon": horizon,
                        "length": n,
                        "model": name,
                        "end": errors[horizon - 1],
                        "peak": np.max(errors[:horizon], axis=0),
                    }
                )
    # Case origins, rather than noise realizations, remain the independent validation units.
    responses = {}
    checks = {}
    for v in variants:
        model = models[v][1]
        checks[v] = implementation_check(data, model, bank["forecasts"], cfg["seed"])
        responses[v] = []
        for row in bank["sensitivities"]:
            if row["episode_id"] not in data.split["validation"] or str(
                data.metadata(row["episode_id"])["family"]
            ) != str(row["group"]):
                raise ValueError("Sensitivity case belongs to another data split")
            responses[v].append(action_response(data, model, row, gate))
    _array_file(out / "forecasts.npz", arrays)
    rec = signed(
        {
            "schema": 1,
            "signature": sig,
            "data_ids": data.ids,
            "bank": bank["checksum"],
            "contact_sensor": config.get("contact_sensor", "aggregate_callbacks"),
            "source_bank": bank.get("source_bank_checksum", bank["checksum"]),
            "contact_audit": bank.get("contact_audit_checksum"),
            "bank_path": str(Path(bank_path).resolve()),
            "selection_checkpoints": {
                k: file_hash(out / k / "selected.pt") for k in variants
            },
            "historical": older,
            "arrays_sha256": file_hash(out / "forecasts.npz"),
            "scores": scores,
            "responses": responses,
            "implementation": checks,
            "unavailable": bank["unavailable"],
            "variants": variants,
            "media_cases": [
                {
                    "id": r["id"],
                    "episode_id": r["episode_id"],
                    "t": r["t"],
                    "group": r["group"],
                    "distribution": r["distribution"],
                    "contacts": r.get("contacts"),
                }
                for r in fs
            ],
        }
    )
    write_json(dest, rec)
    return checked(dest)
