"""Causal measured dynamics episodes, immutable group splits and one-demonstration supervision."""

from collections import Counter, defaultdict
from dataclasses import asdict
import hashlib
import os
from pathlib import Path
import tempfile

import numpy as np

from rechunk.artifacts import digest, file_hash, read, write_json
from rechunk.data import Dataset, Episode, prepare_pusht
from rechunk.data.prepare import ARCHIVE_SHA
from rechunk.environments.pusht import PushT
from rechunk.geometric.data import Data, PUSHT, PushTNormalizer
from .collection import collect
from .protocol import locked

POSE_TOL = 1e-4
ANGLE_TOL = 2e-6
DEFAULT_SOURCES = ("original", "dino", "gpc", "collection")


def pose_error(a, b):
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    return float(np.abs(d[..., :4]).max()), float(
        np.abs(np.arctan2(np.sin(d[..., 4]), np.cos(d[..., 4]))).max()
    )


def fingerprint(obs, actions):
    """Canonical angle and tolerances for exact/rounding-equivalent full episodes."""

    def hash_rows(o, a):
        h = hashlib.sha256()
        for value in (o, a):
            x = np.ascontiguousarray(value, dtype="<f8")
            h.update(np.asarray(x.shape, dtype="<i8").tobytes())
            h.update(x.tobytes())
        return h.hexdigest()

    o = np.asarray(obs, dtype=float)
    chart = np.column_stack((o[:, :4], np.sin(o[:, 4]), np.cos(o[:, 4])))
    return hash_rows(chart, actions), hash_rows(
        np.round(chart * np.array([1e2] * 4 + [1e4] * 2)), np.round(np.asarray(actions) * 1e2)
    )


def replay_audit(obs, actions, seed, *, final_command=None, pose_reset=False, contacts=None):
    """Measure absolute-coordinate, wrapped-angle and contact differences at every command."""
    env = PushT(int(seed))
    sim = []
    touch = []
    try:
        if pose_reset:
            env.reset_to(obs[0])
        sim.append(env.state.copy())
        touch.append(env.sim.n_contact_points)
        success = False
        coverage = None
        for cmd in actions:
            state, _, done, info = env.step(cmd)
            sim.append(state)
            touch.append(env.sim.n_contact_points)
            success, coverage = info["success"], info["coverage"]
            if done:
                break
        measured_commands = len(touch) - 1
        position, angle = pose_error(sim, obs[: len(sim)])
        mismatches = (
            None
            if contacts is None
            else int(
                np.count_nonzero(
                    (np.asarray(contacts[: len(sim)]).ravel() > 0) != (np.asarray(touch) > 0)
                )
            )
        )
        final_probe = 0
        if final_command is not None and not env.done and measured_commands == len(actions):
            _, _, _, info = env.step(final_command)
            success, coverage = info["success"], info["coverage"]
            final_probe = 1
        return dict(
            native_steps=measured_commands + final_probe,
            compared_steps=measured_commands,
            archived_final_action_probe=final_probe,
            max_coord_px=position,
            max_wrapped_angle_rad=angle,
            strict_pose_verified=position <= POSE_TOL and angle <= ANGLE_TOL,
            success=success,
            final_coverage=coverage,
            archived_contact_disagreements=mismatches,
            measured_contact_ticks=int(np.count_nonzero(touch[1:])),
        ), np.array(touch)
    finally:
        env.close()


def validate(obs, actions, contacts):
    if (
        np.shape(obs) != (len(actions) + 1, 5)
        or np.shape(actions) != (len(actions), 2)
        or not len(actions)
    ):
        raise ValueError("expected pre-command poses plus one measured successor and XY commands")
    if (
        not np.isfinite(obs).all()
        or not np.isfinite(actions).all()
        or np.min(actions) < 0
        or np.max(actions) > 512
    ):
        raise ValueError("nonfinite pose or impossible issued command")
    if contacts is not None and np.shape(contacts) != (len(obs),):
        raise ValueError("contacts must use the observation clock")


def split_families(rows, seed):
    groups = sorted({row["family"] for row in rows})
    perm = np.random.default_rng(seed).permutation(groups)
    n = len(groups)
    a, b = round(n * 0.8), round(n * 0.9)
    parts = dict(zip(("train", "validation", "test"), np.split(perm, [a, b]), strict=True))
    membership = {str(f): key for key, families in parts.items() for f in families}
    return {key: [r["episode_id"] for r in rows if membership[r["family"]] == key] for key in parts}


class _SingleDemo(Data):
    """The policy fitting API owns precisely one immutable Episode and no broad-pool handle."""

    def __init__(self, pool):
        i = pool.demo_id
        self.demo_id, self.demo_manifest = i, pool.demo_manifest
        self.root, self.spec, self.task, self.norm = pool.root, PUSHT, "pusht", pool.norm
        payload = pool.root / "data" / "policy_demo.npz"
        with np.load(payload, allow_pickle=False) as arrays:
            n = self.demo_manifest["policy_command_count"]
            m = self.demo_manifest["measured_pose_count"]
            self._selected = Episode(
                arrays["obs"][:m], arrays["actions"][:n], contacts=pool.episode(i).contacts, id=i
            )
        self._selected.obs.flags.writeable = False
        self._selected.actions.flags.writeable = False
        self._meta = pool.metadata(i)
        self.action_dim, self.obs_dim, self.project = 2, 6, PUSHT.project
        self.split = {"train": [i], "validation": [], "test": []}
        self.ids = {
            **pool.ids,
            "dataset_hash": pool.demo_manifest["checksum"],
            "split_hash": digest(self.split),
        }
        self._split_ids = {k: tuple(v) for k, v in self.split.items()}

    def episode(self, eid):
        if eid != self.demo_id:
            raise ValueError("policy loader admits only the selected demonstration")
        return self._selected

    def metadata(self, eid):
        self.episode(eid)
        return self._meta


class Pool(Data):
    @classmethod
    def open(cls, root):
        data = cls()
        data.root = Path(root).resolve()
        directory = data.root / "data"
        manifest = read(directory / "manifest.json")
        checksum = manifest.pop("checksum")
        if digest(manifest) != checksum:
            raise ValueError("dynamics manifest identity mismatch")
        data.manifest = manifest
        data.task, data.spec = "pusht", PUSHT
        data.action_dim, data.obs_dim, data.project = 2, 6, PUSHT.project
        data.original = Dataset.open((directory / manifest["original_root"]).resolve(), "pusht")
        if data.original.dataset_hash != manifest["original_dataset_hash"]:
            raise ValueError("wrong original demonstration archive")
        data._arrays = {}
        for name, sha in manifest["arrays"].items():
            path = directory / (name + ".npy")
            if file_hash(path) != sha:
                raise ValueError(f"{name} checksum mismatch")
            data._arrays[name] = np.load(path, allow_pickle=False, mmap_mode="r")
        data._rows = {r["episode_id"]: r for r in manifest["episodes"]}
        data.split = manifest["split"]
        data._split_ids = {k: tuple(v) for k, v in data.split.items()}
        data.norm = PushTNormalizer(manifest["normalizer"])
        data.ids = manifest["ids"]
        if data.ids["task_spec_hash"] != digest(asdict(PUSHT)):
            raise ValueError("world model task changed")
        if (
            set(data._rows) != set().union(*data.split.values())
            or digest(data.split) != data.ids["split_hash"]
        ):
            raise ValueError("invalid split")
        groups = [set(data.metadata(i)["family"] for i in v) for v in data.split.values()]
        if any(groups[i] & groups[j] for i in range(len(groups)) for j in range(i)):
            raise ValueError("family shared across splits")
        if file_hash(directory / "compatibility.json") != manifest["compatibility_hash"]:
            raise ValueError("compatibility report checksum mismatch")
        for key in data.split:
            if (
                file_hash(directory / f"dynamics_{key}_manifest.json")
                != manifest["split_receipts"][key]
            ):
                raise ValueError(f"{key} split receipt changed")
            record = read(directory / f"dynamics_{key}_manifest.json")
            if record["ids"] != data.ids or record["episode_ids"] != data.split[key]:
                raise ValueError(f"invalid dynamics {key} parent")
        data.demo_manifest = read(directory / "policy_demo_manifest.json")
        if (
            digest({k: v for k, v in data.demo_manifest.items() if k != "checksum"})
            != data.demo_manifest["checksum"]
            or file_hash(directory / "policy_demo.npz") != data.demo_manifest["raw_payload_sha256"]
            or data.demo_manifest["checksum"] != manifest["policy_demo_hash"]
            or len(data.demo_manifest["episode_ids"]) != 1
        ):
            raise ValueError("one-demo manifest identity mismatch")
        data.demo_id = data.demo_manifest["episode_ids"][0]
        data.check_lineage()
        return data

    def episode(self, eid):
        if not isinstance(eid, (int, np.integer)) or eid not in self._rows:
            raise IndexError("unknown dynamics episode")
        row = self._rows[eid]
        o, a, n = row["obs_offset"], row["action_offset"], row["transitions"]
        contacts = (
            self._arrays["contacts"][o : o + n + 1] if row["contact_field"] != "absent" else None
        )
        return Episode(
            self._arrays["obs"][o : o + n + 1],
            self._arrays["actions"][a : a + n],
            contacts=contacts,
            id=int(eid),
        )

    def metadata(self, eid):
        return self._rows[eid]

    def policy_view(self):
        return _SingleDemo(self)

    def restore(self, eid, t):
        ep = self.episode(eid)
        row = self.metadata(eid)
        if not 0 <= t < len(ep.obs) or row.get("reset_seed") is None:
            raise ValueError("unknown reset provenance or invalid branch clock")
        env = PushT(row["reset_seed"])
        try:
            obs = [env.state.copy()]
            for cmd in ep.actions[:t]:
                if env.done:
                    raise ValueError("terminal command before requested branch clock")
                obs.append(env.step(cmd)[0])
            p, a = pose_error(obs, ep.obs[: t + 1])
            if p > POSE_TOL or a > ANGLE_TOL:
                raise ValueError(f"full prefix replay mismatch ({p:.4g} px, {a:.4g} rad)")
            if env.done:
                raise ValueError("terminal branch")
            return env
        except BaseException:
            env.close()
            raise


class Builder:
    def __init__(self):
        self.rows, self.arrays = [], {"obs": [], "actions": [], "contacts": []}
        self.hashes, self.aliases = {}, []
        self._family_lengths = defaultdict(list)
        self.no, self.na = 0, 0

    def append(self, eid, meta, obs, actions, contacts, field):
        validate(obs, actions, contacts)
        exact, rounded = fingerprint(obs, actions)
        orig = self.hashes.get(rounded)
        group_key = (meta["family"], len(actions))
        if orig is None:
            # Hash-grid boundaries and the sign bit of IEEE zero can separate two
            # copies of the same measured series. Compare candidates within the
            # matched reset family using the physical circular-angle distance.
            for j in self._family_lengths[group_key]:
                other = self.arrays["actions"][j]
                if (
                    np.max(np.abs(other[0] - actions[0])) <= 0.005
                    and np.max(np.abs(other - actions)) <= 0.005
                ):
                    xy, angle = pose_error(obs, self.arrays["obs"][j])
                    if xy <= 0.01 and angle <= 1e-4:
                        orig = self.rows[j]
                        break
        if orig is not None:
            if orig["family"] != meta["family"]:
                raise ValueError(f"conflicting family assignment for same sequence: {meta}, {orig}")
            self.aliases.append(
                dict(
                    source=meta["source"],
                    original_id=meta["original_id"],
                    retained=orig["episode_id"],
                )
            )
            return
        row = dict(
            **meta,
            episode_id=int(eid),
            group_id=meta["family"],
            transitions=len(actions),
            obs_offset=self.no,
            action_offset=self.na,
            fingerprint=exact,
            quantized_fingerprint=rounded,
            contact_field=field,
            contact_ticks=None
            if contacts is None
            else int(np.count_nonzero(np.asarray(contacts)[1:])),
        )
        self.hashes[rounded] = row
        self._family_lengths[group_key].append(len(self.rows))
        self.rows.append(row)
        self.arrays["obs"].append(np.asarray(obs))
        self.arrays["actions"].append(np.asarray(actions))
        self.arrays["contacts"].append(
            np.asarray(contacts, dtype=np.int16)
            if contacts is not None
            else np.full(len(obs), -1, dtype=np.int16)
        )
        self.no += len(obs)
        self.na += len(actions)


def prepare(
    root,
    *,
    original_root="artifacts",
    source_root=None,
    sources=DEFAULT_SOURCES,
    collection_episodes=12,
    collection_steps=96,
    seed=20261210,
    demo_id=None,
):
    root, original_root = Path(root).resolve(), Path(original_root).resolve()
    src = Path(source_root).resolve() if source_root is not None else root
    if (
        len(set(sources)) != len(sources)
        or "original" not in sources
        or set(sources) - (set(DEFAULT_SOURCES) | {"local"})
    ):
        raise ValueError("source allow-list requires original and known unique adapters")
    dataset = (
        Dataset.open(original_root, "pusht")
        if (original_root / "original_data/pusht/dataset.json").exists()
        else prepare_pusht(original_root)
    )
    if dataset.meta["archive_sha256"] != ARCHIVE_SHA:
        raise ValueError("wrong original archive")
    config = dict(
        allow_list=sorted(sources),
        seed=seed,
        collection_episodes=collection_episodes,
        collection_steps=collection_steps,
        requested_demo=demo_id,
        conversion_version=2,
    )
    if "local" in sources:
        config["local_source_index"] = file_hash(src / "downloads/local/manifest.json")
    directory = root / "data"
    with locked(root):
        if directory.exists():
            if read(directory / "manifest.json")["config"] != config:
                raise ValueError("different resolved data configuration; use a new pool root")
            return Pool.open(root)
        builder = Builder()
        compat = {"original": {}, "physical_cost": {"archive_replay": 0, "new_collection": 0}}
        for eid in range(len(dataset.meta["lengths"])):
            ep = dataset.episode(eid)
            audit, touch = replay_audit(
                ep.obs, ep.actions[:-1], eid, final_command=ep.actions[-1], contacts=ep.contacts
            )
            n = audit["compared_steps"]
            compat["original"][str(eid)] = audit
            compat["physical_cost"]["archive_replay"] += audit["native_steps"]
            field = (
                "canonical_replay_contacts"
                if audit["strict_pose_verified"]
                else "archive_contact_proxy"
            )
            cs = touch if audit["strict_pose_verified"] else ep.contacts[: n + 1].ravel()
            builder.append(
                eid,
                dict(
                    source="original",
                    original_id=eid,
                    reset_seed=eid,
                    reset_kind="legacy_seed",
                    family=f"expert-{eid}",
                    source_rows=len(ep.obs),
                ),
                ep.obs[: n + 1],
                ep.actions[:n],
                cs,
                field,
            )
        if "collection" in sources:
            ledger = collect(
                root,
                original_root=original_root,
                episodes=collection_episodes,
                steps=collection_steps,
                seed=seed,
            )
            compat["physical_cost"]["new_collection"] = ledger["simulator_steps"]
            compat["collection"] = dict(
                checksum=ledger["checksum"], episodes=len(ledger["episodes"])
            )
            for row in ledger["episodes"]:
                with np.load(root / "collection" / row["file"], allow_pickle=False) as record:
                    builder.append(
                        1_000_000 + row["original_id"],
                        dict(
                            source="collection",
                            family=row["family"],
                            original_id=row["original_id"],
                            reset_seed=row["reset_seed"],
                            mode=row["mode"],
                            reset_kind="legacy_seed",
                            source_checksum=row["sha256"],
                        ),
                        record["obs"],
                        record["actions"],
                        record["contacts"],
                        "canonical_measured_contacts",
                    )
        if set(sources) & {"dino", "gpc"}:
            from .sources import append_public

            append_public(builder, compat, dataset, src, sources)
        if "local" in sources:
            from .sources import append_local

            append_local(builder, compat, dataset, src)
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            out = Path(tmp) / "data"
            out.mkdir()
            rows = builder.rows
            split = split_families(rows, seed)
            hashes = {}
            for name, chunks in builder.arrays.items():
                np.save(out / (name + ".npy"), np.concatenate(chunks))
                hashes[name] = file_hash(out / (name + ".npy"))
            tr = set(split["train"])
            norm = dict(
                task="pusht",
                source_ids=split["train"],
                method="population std over measured dynamics training rows only",
            )
            for key, name, dim in (("obs", "obs", 4), ("action", "actions", 2)):
                values = np.concatenate(
                    [
                        x[:, :dim]
                        for x, r in zip(builder.arrays[name], rows, strict=True)
                        if r["episode_id"] in tr
                    ]
                ).astype(float)
                norm[key + "_mean"] = values.mean(0).tolist()
                norm[key + "_std"] = np.maximum(values.std(0), 1e-6).tolist()
            ids = dict(
                dataset_hash=digest([hashes, rows, config]),
                split_hash=digest(split),
                normalizer_hash=digest(norm),
                task_spec_hash=digest(asdict(PUSHT)),
            )
            eligible = []
            for j, r in enumerate(rows):
                if r["source"] != "original" or r["episode_id"] not in tr:
                    continue
                e = r["episode_id"]
                audit = compat["original"][str(e)]
                o = builder.arrays["obs"][j]
                c = builder.arrays["contacts"][j]
                if (
                    audit["success"]
                    and audit["strict_pose_verified"]
                    and len(o) >= 49
                    and np.any(c[1:] == 0)
                    and np.any(c > 0)
                    and np.ptp(np.unwrap(o[:, 4])) >= np.deg2rad(15)
                    and np.linalg.norm(o[:, 2:4] - o[0, 2:4], axis=1).max() >= 25
                ):
                    eligible.append(r)
            chosen = (
                next((r for r in eligible if r["episode_id"] == demo_id), None)
                if demo_id is not None
                else min(eligible, key=lambda r: r["episode_id"], default=None)
            )
            if chosen is None:
                raise ValueError(
                    "no selected, successful, replayable training-source demo satisfies predeclared rule"
                )
            i = chosen["episode_id"]
            relatives = [
                r["episode_id"]
                for r in rows
                if r["family"] == chosen["family"] and r["episode_id"] != i
            ]
            selected_archive = dataset.episode(i)
            np.savez(
                out / "policy_demo.npz",
                obs=selected_archive.obs,
                actions=selected_archive.actions,
                archived_contacts=selected_archive.contacts,
            )
            measured = chosen["transitions"] + 1
            targets = (
                chosen["transitions"] + compat["original"][str(i)]["archived_final_action_probe"]
            )
            demo = dict(
                raw_payload_sha256=file_hash(out / "policy_demo.npz"),
                measured_pose_count=measured,
                policy_command_count=targets,
                valid_measured_pose_indices=[0, measured - 1],
                valid_imitation_command_indices=[0, targets - 1],
                episode_ids=[i],
                original_id=i,
                source="original",
                family=chosen["family"],
                rule="lowest eligible canonical training ID; >=49 poses, native success, verified replay, free + contact, angle range >=15deg, translation >=25px",
                fingerprint=chosen["fingerprint"],
                archive_sha256=ARCHIVE_SHA,
                transitions=chosen["transitions"],
                policy_demo_seen_by_world_model=True,
                training_descendant_ids=relatives,
                dynamics_normalizer_shared=True,
                normalizer_hash=ids["normalizer_hash"],
                replay=compat["original"][str(i)],
                eligible_ids=[r["episode_id"] for r in eligible],
            )
            demo["checksum"] = digest(demo)
            write_json(out / "policy_demo_manifest.json", demo)
            for key, members in split.items():
                used = set(members)
                part = [r for r in rows if r["episode_id"] in used]
                write_json(
                    out / f"dynamics_{key}_manifest.json",
                    dict(
                        ids=ids,
                        episode_ids=members,
                        families=sorted({r["family"] for r in part}),
                        physical_episodes=len(part),
                        transitions=sum(r["transitions"] for r in part),
                        source_counts=Counter(r["source"] for r in part),
                        contact_known_ticks=sum(
                            r["transitions"] for r in part if r["contact_ticks"] is not None
                        ),
                        contact_ticks=sum(r["contact_ticks"] or 0 for r in part),
                        model_windows={
                            str(h): sum(max(r["transitions"] - h, 0) for r in part)
                            for h in (1, 4, 8, 16, 24, 32)
                        },
                    ),
                )
            write_json(out / "compatibility.json", compat)
            manifest = dict(
                config=config,
                original_root=os.path.relpath(original_root, directory),
                original_dataset_hash=dataset.dataset_hash,
                arrays=hashes,
                ids=ids,
                normalizer=norm,
                split=split,
                episodes=rows,
                policy_demo_hash=demo["checksum"],
                aliases=builder.aliases,
                contract=dict(
                    task_spec=asdict(PUSHT),
                    physics="Pymunk 6.2.1; canonical Diffusion Policy legacy T",
                    action="actual absolute XY px; ten 0.01 s substeps per command",
                    controller="kp=100; kv=20",
                    stored="one extra successor observation; no synthetic/padded successor; angles rad",
                    velocity_inputs=False,
                    schema_version=1,
                ),
                split_receipts={k: file_hash(out / f"dynamics_{k}_manifest.json") for k in split},
                compatibility_hash=file_hash(out / "compatibility.json"),
            )
            write_json(out / "manifest.json", {**manifest, "checksum": digest(manifest)})
            out.rename(directory)
    return Pool.open(root)
