"""Frozen proposal draws, validation-only calibration and model-only teacher attempts."""

import numpy as np
import torch
from scipy.spatial import cKDTree

from rechunk.artifacts import digest, serial
from .protocol import configured_metrics
from .solvers import AngleChart, Problem, solve


def stream(*parts):
    return int(digest(list(parts))[:15], 16)


def vector(x):
    return torch.as_tensor(np.asarray(x), dtype=torch.float64, device="cpu")


def array(x):
    return x.detach().cpu().numpy() if isinstance(x, torch.Tensor) else np.asarray(x)


def windows(data, split, config, max_b):
    result = {}
    for e in data.split[split]:
        ts = data.correction_times(e, config["H"], config["K"], max_b, config["L_f"])
        if ts:
            result[int(e)] = list(ts)
    return result


def make_bank(data, policy, family, seed, split, count, config, policy_hash):
    """Balanced source episodes and within-episode anchors, one saved fresh draw per row."""
    anchors = windows(data, split, config, max(config["B_panel"]))
    if not anchors:
        raise ValueError(f"No valid {split} windows")
    rng = np.random.default_rng(stream("source-windows", seed, split))
    episodes = list(anchors)
    draws = []
    # Shuffle each episode's anchor cycle independently. Paired methods share the whole bank.
    cycles = {e: [] for e in episodes}
    for i in range(count):
        if i % len(episodes) == 0:
            rng.shuffle(episodes)
        e = episodes[i % len(episodes)]
        if not cycles[e]:
            cycles[e] = rng.permutation(anchors[e]).tolist()
        t = cycles[e].pop()
        noise = stream("proposer-noise", family, seed, split, e, t, i)
        ep, k = data.episode(e), config["K"]
        row = dict(
            id=digest([data.ids, policy_hash, split, e, t, noise])[:24],
            index=i,
            family=family,
            episode_id=e,
            t=t,
            q=t + k,
            split=split,
            seed=seed,
            noise_seed=noise,
            data_ids=data.ids,
            proposer_hash=policy_hash,
            history=data.history(e, t),
            expert_prefix=ep.actions[t : t + k],
            H=config["H"],
            K=k,
        )
        try:
            intended, applied = policy.sample(data.policy_history(e, t), noise)
            intended, applied = np.asarray(intended), np.asarray(applied)
            if any(chunk.dtype.kind not in "iuf" for chunk in (intended, applied)):
                raise FloatingPointError("policy draw is not a real numeric action block")
            row.update(intended_chunk=intended, applied_chunk=applied)
            expected = (config["H"], data.spec.action_dim)
            if intended.shape != expected or applied.shape != expected:
                raise FloatingPointError(
                    f"expected intended and applied shapes {expected}; received {intended.shape} and {applied.shape}"
                )
            if not np.isfinite(intended).all() or not np.isfinite(applied).all():
                raise FloatingPointError("nonfinite policy draw")
            if not np.array_equal(applied, data.project(intended)):
                raise FloatingPointError(
                    "applied chunk differs from the native projection of the intended chunk"
                )
            row.update(applied_prefix=applied[:k], status="sampled")
        except FloatingPointError as exc:
            row.update(status="invalid_proposal", error=str(exc), applied_prefix=None)
        draws.append(serial(row))
    return draws


def ccil_draw(data, row, B, sigma):
    """Disturb a demonstrated block, independently of stochastic policy sampling."""
    e, q = row["episode_id"], row["q"]
    noise = stream("ccil-block", data.ids, row["seed"], row["split"], e, row["t"], row["index"], B)
    native = data.episode(e).actions[q : q + B]
    normalized = np.array(data.norm.action(native), dtype=np.float64, copy=True)
    normalized[:-1] += np.random.default_rng(noise).normal(0, sigma, normalized[:-1].shape)
    return serial(
        dict(
            id=digest(["CCIL", noise, sigma])[:24],
            source_window_id=row["id"],
            episode_id=e,
            q=q,
            B=B,
            sigma=sigma,
            noise_seed=noise,
            normalized=normalized,
            native=data.norm.decode_action(normalized),
        )
    )


class Support:
    def __init__(self, data, c):
        def pool(split):
            chunks = []
            for e in data.split[split]:
                ep = data.episode(e)
                a = np.arange(1, min(len(ep.actions), len(ep.obs) - 1))
                if len(a):
                    o = data.norm.obs(ep.obs)
                    u = data.norm.action(ep.actions)
                    chunks.append(np.concatenate([o[a - 1], o[a], u[a - 1], u[a]], axis=1))
            return np.concatenate(chunks)

        train, val = pool("train"), pool("validation")
        self.tree = cKDTree(train)
        self.k = c["support_k"]
        self.scale = np.sqrt(train.shape[-1])
        self.threshold = float(np.quantile(self.distance(val), c["support_quantile"]))
        self.record = dict(
            k=self.k,
            threshold=self.threshold,
            training_pairs=len(train),
            validation_pairs=len(val),
            metric="kth Euclidean distance / sqrt(feature count)",
            data_ids=data.ids,
        )

    def distance(self, x):
        return self.tree.query(x, k=[self.k])[0][..., 0] / self.scale


def rollout(model, h, actions):
    rows = [h]
    for u in actions:
        rows.append(model(rows[-1], u))
    return torch.stack(rows)


def native_errors(data, pred, ref):
    """Max per-slot native errors, over the complete L=2 history (and optional batch)."""
    d = data.spec.obs_dim
    shape = pred.shape[:-1] + (2, d)
    p = array(data.norm.decode_obs(pred[..., : 2 * d].reshape(shape)))
    r = array(data.norm.decode_obs(ref[..., : 2 * d].reshape(shape)))
    delta = p - r
    if data.task == "pendulum_recovery":
        return dict(
            angle_rad=np.abs(delta[..., 0]).max(axis=-1),
            velocity=np.abs(delta[..., 1, 0] - delta[..., 0, 0]) / data.spec.dt,
        )
    angle = delta[..., 4]
    return dict(
        pusher_px=np.linalg.norm(delta[..., :2], axis=-1).max(-1),
        block_px=np.linalg.norm(delta[..., 2:4], axis=-1).max(-1),
        angle_deg=np.abs(np.rad2deg(np.arctan2(np.sin(angle), np.cos(angle)))).max(-1),
    )


def rms(x):
    return np.sqrt(np.mean(np.square(x), axis=-1))


def calibrate(data, model, c, B, support):
    # All valid aligned validation anchors for this B, independent of proposal acceptance.
    hs, actions, refs = [], [], []
    k, lf = c["K"], c["L_f"]
    for e, ts in windows(data, "validation", c, B).items():
        ep = data.episode(e)
        for t in ts:
            hs.append(data.history(e, t))
            actions.append(data.norm.action(ep.actions[t : t + k + B + lf]))
            refs.append([data.history(e, t + j) for j in range(k, k + B + lf + 1)])
    with torch.no_grad():
        tr = array(rollout(model, vector(hs), vector(actions).transpose(0, 1))).swapaxes(0, 1)
    nonfinite = int((~np.isfinite(tr).all(axis=(1, 2))).sum())
    if nonfinite:
        return dict(
            B=B,
            scope="validation",
            cases=len(hs),
            nonfinite_cases=nonfinite,
            status="nonfinite_calibration",
            data_ids=data.ids,
            support=support.record,
        )
    ref = np.asarray(refs)
    dif = tr[:, k:] - ref
    q = c["replay_quantile"]

    def summary(pred, truth):
        return {
            key: float(np.quantile(v, q)) for key, v in native_errors(data, pred, truth).items()
        }

    # A machine-precision floor only absorbs arithmetic roundoff for exact reference replay.
    return dict(
        B=B,
        scope="validation",
        cases=len(hs),
        data_ids=data.ids,
        quantile=q,
        query_rms=max(1e-12, float(np.quantile(rms(dif[:, 0]), q))),
        endpoint_rms=max(1e-12, float(np.quantile(rms(dif[:, B]), q))),
        follow_rms=max(1e-12, float(np.quantile(rms(dif[:, B + 1 :]).max(-1), q))),
        native_q=summary(tr[:, k], ref[:, 0]),
        native_end=summary(tr[:, k + B], ref[:, B]),
        support=support.record,
    )


class Case:
    def __init__(
        self,
        data,
        model,
        bank,
        B,
        c,
        model_kind,
        cal,
        support,
        model_hash,
        radius=None,
        *,
        prescribed=True,
    ):
        self.data, self.bank, self.c = data, bank, c
        if isinstance(model, torch.nn.Module) and (
            model.training or any(p.requires_grad for p in model.parameters())
        ):
            raise ValueError("Teacher dynamics must be frozen and in evaluation mode")
        self.model_transitions = 0

        def counted_transition(h, u):
            self.model_transitions += 1
            return model(h, u)

        self.model = counted_transition
        self.B, self.kind, self.cal, self.support, self.model_hash = (
            B,
            model_kind,
            cal,
            support,
            model_hash,
        )
        self.radius = c["edit_radius"] if radius is None else radius
        self.Q, self.R = configured_metrics(c, data.spec, B)
        self.metrics = {}
        for key, matrix, coordinates in (
            ("Q", self.Q, "full normalized encoded history"),
            ("R", self.R, "time-major normalized action block"),
        ):
            value = array(matrix)
            self.metrics[key] = dict(
                coordinates=coordinates,
                dimension=len(value),
                sha256=digest(value),
                form="identity" if np.array_equal(value, np.eye(len(value))) else "dense_spd",
            )
        self.metric_hash = digest(self.metrics)
        e, q = bank["episode_id"], bank["q"]
        ep = data.episode(e)
        self.ue = np.array(ep.actions[q : q + B])
        self.suffix = np.array(ep.actions[q + B : q + c["H"]])
        self.follow = vector(data.norm.action(ep.actions[q + B : q + B + c["L_f"]]))
        self.refs = np.asarray([data.history(e, q + i) for i in range(B + c["L_f"] + 1)])
        self.pe = vector(data.norm.action(bank["expert_prefix"]))
        self.ppi = (
            vector(data.norm.action(bank["applied_prefix"]))
            if bank["applied_prefix"] is not None
            else None
        )
        self.p = None
        if prescribed and self.ppi is not None:
            self.p = self.problem(self.ppi)

    def problem(self, prefix):
        d = self.data
        chart = AngleChart([(4, 5), (10, 11)]) if d.task == "pusht" else None
        return Problem(
            self.model,
            vector(self.bank["history"]),
            self.pe,
            prefix,
            vector(d.norm.action(self.ue)),
            admissible=self.margins,
            admissibility_rollout=True,
            chart=chart,
            Q=self.Q,
            R=self.R,
        )

    def domain(self, histories):
        data = self.data
        d, a = data.spec.obs_dim, data.spec.action_dim
        h = array(histories).reshape(-1, 2 * d + a)
        prev = data.norm.decode_action(h[:, -a:])
        lo, hi = np.asarray(data.spec.low), np.asarray(data.spec.high)
        o = data.norm.decode_obs(h[:, : 2 * d].reshape(-1, d))
        bounds = float(min((prev - lo).min(), (hi - prev).min()))
        if data.task == "pendulum_recovery":
            return dict(previous_command=bounds, upright=float(np.pi / 2 - np.abs(o).max()))
        pairs = h[:, : 2 * d].reshape(-1, d)[:, 4:6]
        return dict(
            previous_command=bounds,
            workspace=float(min(o[:, :4].min(), (512 - o[:, :4]).min())),
            angle_representation=float(1e-8 - np.abs(np.linalg.norm(pairs, axis=-1) - 1).max()),
        )

    def path(self, h, actions):
        with torch.no_grad():
            states = rollout(self.model, h, actions)
        if not torch.isfinite(states).all():
            return states, dict(nonfinite=-1.0)
        margins = self.domain(states)
        if self.kind != "oracle":
            features = np.concatenate([array(states[:-1]), array(actions)], axis=1)
            margins["support"] = self.support.threshold - float(
                self.support.distance(features).max()
            )
        return states, margins

    def margins(self, h, u):
        # Entire B-command recovery, including source and resulting endpoint.
        actions = array(self.data.norm.decode_action(u))
        _, m = self.path(h, u)
        m.update(
            action_box=float(
                min((actions - self.data.spec.low).min(), (self.data.spec.high - actions).min())
            ),
            edit=float(self.radius - np.linalg.norm(actions - self.ue, axis=-1).max()),
        )
        return m, len(u)

    def attempt(self, method, *, initial=None, draw=None):
        b, c, d = self.B, self.c, self.data
        is_ccil = method == "ccil_block_disturbed_action"
        # CCIL has a demonstrated prefix even when the policy draw is invalid.
        p = self.problem(self.pe) if is_ccil else self.p
        row = {
            k: self.bank[k]
            for k in (
                "episode_id",
                "t",
                "q",
                "split",
                "family",
                "seed",
                "K",
                "H",
                "data_ids",
                "proposer_hash",
            )
        }
        rid = self.bank["id"]
        if is_ccil and (draw is None or draw["source_window_id"] != rid or draw["B"] != b):
            raise ValueError("CCIL requires its own presampled proposal")
        cid = draw["id"] if is_ccil else rid
        row.update(
            id=cid,
            candidate_id=cid,
            source_window_id=rid,
            method=method,
            model_kind=self.kind,
            model_hash=self.model_hash,
            B=b,
            L_f=c["L_f"],
            edit_radius=self.radius,
            expert_block=self.ue,
            applied_prefix=None if is_ccil else self.bank["applied_prefix"],
            expert_prefix=self.bank["expert_prefix"],
            precision="float64",
            metrics=self.metrics,
            metric_hash=self.metric_hash,
            sampling_seed=self.bank["noise_seed"],
            calibration_hash=digest(self.cal),
            privilege="analytic_oracle" if self.kind == "oracle" else "learned_original_train",
            recorded_query=self.refs[0],
            recorded_endpoint=self.refs[b],
            candidate_actions=None,
            accepted=False,
            label=None,
            native_reliable=False,
            solver=None,
        )
        if is_ccil:
            row.update(
                query_origin="generated_history_root",
                initialization_history=array(p.he),
                generated_history=None,
                predicted_query=None,
                query_deviation=None,
                history_displacement=None,
                history_displacement_Q=None,
                history=None,
                already_adequate=None,
                unchanged_path=None,
                unchanged_norm=None,
                proposed_normalized=draw["normalized"],
                ccil_sigma=draw["sigma"],
                ccil_seed=draw["noise_seed"],
            )
        else:
            row["query_origin"] = "policy_prefix_rollout"
        if self.cal.get("status") == "nonfinite_calibration":
            return serial(
                {
                    **row,
                    "reasons": ["nonfinite_calibration"],
                    "primary_reason": "nonfinite_calibration",
                }
            )
        if p is None:
            # Reliability measures undisturbed expert replay on the entire source bank.
            expert = self.problem(self.pe)
            eq = native_errors(d, array(expert.he), self.refs[0])
            end = native_errors(d, array(expert.y), self.refs[b])
            row.update(
                native_reliable=all(
                    np.isfinite(v) and v <= c["replay_caps"][key]
                    for errors in (eq, end)
                    for key, v in errors.items()
                ),
                expert_replay=dict(
                    query_rms=rms(array(expert.he) - self.refs[0]),
                    endpoint_rms=rms(array(expert.y) - self.refs[b]),
                    query_native=eq,
                    endpoint_native=end,
                ),
            )
            return serial(
                {**row, "reasons": ["invalid_proposal"], "primary_reason": "invalid_proposal"}
            )
        if any(not torch.isfinite(x).all() for x in (p.he, p.hq, p.y)):
            return serial(
                {**row, "reasons": ["nonfinite_model"], "primary_reason": "nonfinite_model"}
            )
        with torch.no_grad():
            pre, pm = self.path(p.h0, self.pe if is_ccil else self.ppi)
            eq = rms(array(p.he) - self.refs[0])
            end = rms(array(p.y) - self.refs[b])
            native_q = native_errors(d, array(p.he), self.refs[0])
            native_end = native_errors(d, array(p.y), self.refs[b])
        flags = []

        def check(ok, name):
            if not ok:
                flags.append(name)

        reliable = all(
            x <= c["replay_caps"][key]
            for errors in (native_q, native_end)
            for key, x in errors.items()
        )
        check(reliable, "native_replay")
        check(eq <= self.cal["query_rms"] + 1e-12, "query_replay")
        check(end <= self.cal["endpoint_rms"] + 1e-12, "endpoint_replay")
        for key, v in pm.items():
            check(v >= -1e-12, "prefix_" + key)
        row.update(
            model_anchor=array(p.he),
            model_target=array(p.y),
            native_reliable=reliable,
            expert_replay=dict(
                query_rms=eq, endpoint_rms=end, query_native=native_q, endpoint_native=native_end
            ),
            prefix_path=array(pre),
            prefix_margins=pm,
        )
        settings = dict(
            c.get("solver", {}),
            mesh_intervals=c["mesh_intervals"],
            ccil_radius=c["ccil_history_radius"],
        )
        disturbed = np.asarray(draw["normalized"]) if is_ccil else None
        sol = solve(p, method, settings=settings, initial=initial, disturbed=disturbed)
        row["solver"] = sol
        if is_ccil and not sol["success"]:
            check(False, sol["status"])
            return serial({**row, "reasons": flags, "primary_reason": flags[0]})
        h = vector(sol["h"]) if is_ccil else p.hq
        delta = h - p.he
        row.update(predicted_query=array(h), query_deviation=float(delta.norm()))
        if is_ccil:
            distance = float((delta @ p.Q @ delta).clamp_min(0).sqrt())
            row.update(
                generated_history=array(h),
                history_displacement=distance,
                history_displacement_Q=distance,
            )
        ue = p.ue
        with torch.no_grad():
            base = rollout(self.model, h, torch.cat((ue, self.follow)))
        original = np.linalg.norm(array(base[b]) - array(p.y))
        tol = settings.get("endpoint_atol", 1e-8) + settings.get("endpoint_rtol", 1e-7) * max(
            1.0, np.abs(array(p.y)).max()
        )
        adequate = np.max(np.abs(array(base[b]) - array(p.y))) <= tol
        row.update(
            history=array(h),
            unchanged_path=array(base),
            unchanged_norm=original,
            already_adequate=bool(adequate),
        )
        check(not adequate, "already_adequate")
        if not sol["success"]:
            check(False, sol["status"])
        candidate = sol.get("U") if sol["success"] else sol.get("trial_U")
        if candidate is not None:
            # Legal one-shot trials with an inaccurate endpoint are auditable failed predictions.
            u = vector(candidate)
            with torch.no_grad():
                tr, m = self.path(h, torch.cat((u, self.follow)))
                native = array(d.norm.decode_action(u))
                target = np.concatenate((native, self.suffix), axis=0)
                error = array(tr[b]) - array(p.y)
                inf = float(np.abs(error).max())
                norm = float(np.linalg.norm(error))
                follow_err = float(rms(array(tr[b + 1 :]) - self.refs[b + 1 :]).max())
                recovery, _ = self.margins(h, u)
            row.update(
                candidate_actions=native,
                predicted_path=array(tr),
                endpoint_inf=inf,
                endpoint_norm=norm,
                model_endpoint_native=native_errors(d, array(tr[b]), array(p.y)),
                predicted_recorded_endpoint_rms=rms(array(tr[b]) - self.refs[b]),
                predicted_recorded_follow_rms=follow_err,
                final_margins=recovery,
                follow_margins=m,
            )
            check(
                np.isfinite(target).all() and target.shape == (c["H"], d.spec.action_dim),
                "invalid_target",
            )
            check(inf <= tol, "numerical_endpoint")
            check(
                original > 0 and norm <= (1 - c["min_improvement"]) * original,
                "insufficient_improvement",
            )
            check(follow_err <= self.cal["follow_rms"] + 1e-12, "recorded_follow")
            for key, v in {**recovery, **{f"suffix_{key}": x for key, x in m.items()}}.items():
                check(v >= -1e-12, key)
            if is_ccil:
                check(distance <= c["ccil_history_radius"] + 1e-12, "ccil_history_radius")
            if not flags:
                row["accepted"] = True
                row["label"] = dict(
                    id=cid,
                    episode_id=row["episode_id"],
                    history=array(h),
                    target=target,
                    source_split=row["split"],
                    data_ids=d.ids,
                    model_kind=self.kind,
                    augmentation=method,
                    proposer_family=row["family"],
                    proposer_hash=row["proposer_hash"],
                    model_hash=self.model_hash,
                    metric_hash=self.metric_hash,
                    source_kind="model_generated_training_target"
                    if row["split"] == "train"
                    else "diagnostic_target",
                )
        row.update(reasons=flags, primary_reason=flags[0] if flags else "accepted")
        return serial(row)


def unchanged(case, attempt):
    """Paired control keeps the exact input and ID and replaces only the target."""
    if not attempt["accepted"]:
        raise ValueError("unchanged control requires an accepted continuation")
    label = {
        **attempt["label"],
        "augmentation": "unchanged_at_continuation",
        "target": np.concatenate((case.ue, case.suffix)),
    }
    tr = np.asarray(attempt["unchanged_path"])
    h = vector(attempt["history"])
    recovery, _ = case.margins(h, case.p.ue)
    _, follow = case.path(h, torch.cat((case.p.ue, case.follow)))
    return serial(
        {
            **attempt,
            "method": "unchanged_at_continuation",
            "solver": None,
            "model_endpoint_native": native_errors(case.data, tr[case.B], array(case.p.y)),
            "final_margins": recovery,
            "follow_margins": follow,
            "paired_acceptance_of": attempt["id"],
            "candidate_actions": case.ue,
            "endpoint_inf": np.abs(tr[case.B] - attempt["model_target"]).max(),
            "endpoint_norm": attempt["unchanged_norm"],
            "predicted_recorded_endpoint_rms": rms(tr[case.B] - case.refs[case.B]),
            "predicted_recorded_follow_rms": rms(tr[case.B + 1 :] - case.refs[case.B + 1 :]).max(),
            "predicted_path": tr,
            "label": label,
            "acceptance_rule": "exact continuation cohort; unchanged expert target",
        }
    )
