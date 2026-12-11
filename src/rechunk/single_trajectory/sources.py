"""Pinned public low-dimensional Push-T releases and selective retrieval."""

import io
import json
import os
from pathlib import Path
import pickle
import hashlib
import inspect
import subprocess
import tempfile
import zipfile
from urllib.request import Request, urlopen

import numpy as np
import torch
import zarr

from rechunk.artifacts import file_hash, read, write_json

HF = "https://huggingface.co"
PINS = {
    "dino": ("gaoyuezhou/dino_wm", "d5c69e8fe60c3ed6b01d2f6e88fbfd66be078e57"),
    "gpc": ("han2019/gpc_pushT_data", "2e852997c3fc38e855353e232a9141b78a496470"),
    "lerobot": ("lerobot/pusht", "7628202a2180972f291ba1bc6723834921e72c19"),
}
DINO_ARCHIVE = "datasets/pusht_noise.zip"
DINO_ARCHIVE_SIZE = 2785304515
DINO_ARCHIVE_SHA = "442f5dee246edf670964ed7bdecd248683cd6d00580fa0e4d458abb53f92da08"
DINO_FILES = {
    "abs_actions.pth": "3882462dc000936a4359af8cf9e0489c826c5e10c20863fb614a04c66dafa4d0",
    "rel_actions.pth": "99a023838d0a9215848c1640cedf3e53c3ae241cfc5365bc642d508c02dcf53c",
    "seq_lengths.pkl": "60b98f3e84b05717f088948b895a8c37debc93a0f46f16887bd749fbb87681a1",
    "states.pth": "e539d89d18637f5d35cf429c13ba04ce9a578d208e3e8a8d93043ea60213042e",
    "velocities.pth": "b953d994ed736c85ecc64975192d6365be136866656019f76c19d7569f5292b8",
}
DINO_CODE = "0a9492fa12044b852ae9e001cc74604b79c8bb0c"
GPC_CODE = "a96146e568826ef46134f73c22fdf59a675e7264"


def _url(source, path):
    repo, rev = PINS[source]
    return f"{HF}/datasets/{repo}/resolve/{rev}/{path}"


class Ranges(io.RawIOBase):
    """Seekable remote ZIP. Read only requested central-directory and member bytes."""

    def __init__(self, url, size):
        self.url, self.size, self.pos = url, size, 0
        self.transferred = 0

    def seekable(self):
        return True

    def seek(self, offset, whence=0):
        self.pos = (0, self.pos, self.size)[whence] + offset
        if self.pos < 0:
            raise OSError("negative ZIP offset")
        return self.pos

    def tell(self):
        return self.pos

    def read(self, size=-1):
        end = self.size if size < 0 else min(self.pos + size, self.size)
        if end <= self.pos:
            return b""
        spec = f"{self.pos}-{end - 1}"
        request = Request(self.url + "?byte_range=" + spec, headers={"Range": "bytes=" + spec})
        with urlopen(request, timeout=90) as stream:
            if (
                stream.status != 206
                or stream.headers["Content-Range"] != f"bytes {spec}/{self.size}"
            ):
                raise OSError("server did not honor the selected byte range")
            body = stream.read()
        if len(body) != end - self.pos:
            raise OSError("short range response")
        self.transferred += len(body)
        self.pos = end
        return body


class NumericalMetadata(pickle.Unpickler):
    """Metadata can contain NumPy integer scalars from the original lengths file."""

    def find_class(self, module, name):
        allowed = {
            ("numpy.core.multiarray", "scalar"): np.core.multiarray.scalar,
            ("numpy", "dtype"): np.dtype,
        }
        if (module, name) in allowed:
            return allowed[module, name]
        raise pickle.UnpicklingError(f"unexpected metadata class {module}.{name}")


def dino_payload(root):
    path = Path(root) / "downloads/dino"
    path.mkdir(parents=True, exist_ok=True)
    record = path / "files.json"
    if record.is_file():
        saved = read(record)
        if saved["files"] == DINO_FILES and all(
            file_hash(path / name) == sha for name, sha in saved["files"].items()
        ):
            return saved
        raise ValueError("DINO-WM raw payload changed")
    raw = Ranges(_url("dino", DINO_ARCHIVE), DINO_ARCHIVE_SIZE)
    with zipfile.ZipFile(raw) as z:
        names = {
            Path(p).name: p
            for p in z.namelist()
            if Path(p).name
            in {
                "states.pth",
                "abs_actions.pth",
                "seq_lengths.pkl",
                "shapes.pkl",
                "velocities.pth",
                "rel_actions.pth",
            }
        }
        required = {"states.pth", "abs_actions.pth", "seq_lengths.pkl"}
        if not required <= names.keys():
            raise ValueError("Missing canonical DINO-WM input fields")
        hashes = {}
        for name, member in sorted(names.items()):
            # A single bounded HTTP request per compressed ZIP member.
            data = z.read(member)
            with tempfile.NamedTemporaryFile(dir=path, delete=False) as temp:
                temp.write(data)
            os.replace(temp.name, path / name)
            hashes[name] = file_hash(path / name)
        if hashes != DINO_FILES:
            raise ValueError("pinned DINO member checksums disagree")
        out = dict(
            revision=PINS["dino"][1],
            archive_sha256=DINO_ARCHIVE_SHA,
            archive_size=DINO_ARCHIVE_SIZE,
            members=len(z.infolist()),
            transfer_bytes=raw.transferred,
            files=hashes,
        )
    write_json(record, out)
    return out


def dino_episodes(directory):
    path = Path(directory)
    with (path / "seq_lengths.pkl").open("rb") as f:
        lengths = np.asarray(NumericalMetadata(f).load())
    states = torch.load(path / "states.pth", weights_only=True, map_location="cpu").numpy()
    actions = torch.load(path / "abs_actions.pth", weights_only=True, map_location="cpu").numpy()
    if (
        lengths.ndim != 1
        or lengths.dtype.kind not in "iu"
        or len(states) != len(actions)
        or len(states) != len(lengths)
    ):
        raise ValueError("DINO lengths or alignment mismatch")
    shapes = ["T"] * len(lengths)
    if (path / "shapes.pkl").exists():
        with (path / "shapes.pkl").open("rb") as f:
            shapes = NumericalMetadata(f).load()
        if len(shapes) != len(lengths):
            raise ValueError("DINO shape metadata count differs")
    rel_path = path / "rel_actions.pth"
    relative = (
        torch.load(rel_path, weights_only=True, map_location="cpu").numpy()
        if rel_path.is_file()
        else None
    )
    if relative is not None and relative.shape != actions.shape:
        raise ValueError("relative and absolute action arrays differ in shape")
    for i, size in enumerate(lengths):
        size = int(size)
        if (
            not 2 <= size <= min(states.shape[1], actions.shape[1])
            or states.shape[-1] != 5
            or actions.shape[-1] != 2
        ):
            raise ValueError(f"Invalid DINO-WM sequence {i}")
        if relative is not None and not np.allclose(
            actions[i, :size] - states[i, :size, :2], relative[i, :size], rtol=0, atol=1e-4
        ):
            raise ValueError(f"DINO absolute/relative verification disagrees in true sequence {i}")
        yield str(i), states[i, :size], actions[i, : size - 1], None, str(shapes[i])


def gpc_payload(root):
    """Raw small Git blobs, excluding RGB, keypoints, and LFS image payloads."""
    parent = Path(root) / "downloads"
    parent.mkdir(parents=True, exist_ok=True)
    git, dest = parent / "gpc.git", parent / "gpc"
    ref = PINS["gpc"][1]
    if not git.is_dir():
        subprocess.run(
            [
                "git",
                "clone",
                "--bare",
                "--depth=1",
                "--filter=blob:limit=4096",
                f"{HF}/datasets/{PINS['gpc'][0]}",
                str(git),
            ],
            check=True,
        )
    cmd = ["git", "--git-dir", str(git)]
    if subprocess.run(cmd + ["cat-file", "-e", ref + "^{commit}"], capture_output=True).returncode:
        subprocess.run(cmd + ["fetch", "--depth=1", "origin", ref], check=True)
    listing = (
        subprocess.check_output(cmd + ["ls-tree", "-r", ref, "world_model_data"])
        .decode()
        .splitlines()
    )
    files = []
    stores = set()
    for line in listing:
        fields, raw = line.split("\t", 1)
        if ".zarr/" not in raw:
            continue
        base, inner = raw.split(".zarr/", 1)
        stores.add(base + ".zarr")
        if inner in (".zgroup", "data/.zgroup", "meta/.zgroup") or inner.startswith(
            ("data/state/", "data/action/", "data/n_contacts/", "meta/episode_ends/")
        ):
            files.append((fields.split()[-1], dest / raw))
    # Streaming cat-file avoids one git process per chunk.
    for oid, path in files:
        if path.is_file():
            payload = path.read_bytes()
            if hashlib.sha1(f"blob {len(payload)}\0".encode() + payload).hexdigest() != oid:
                raise ValueError(f"GPC cached payload differs from Git tree: {path}")
    missing = [(oid, path) for oid, path in files if not path.is_file()]
    if missing:
        with tempfile.TemporaryFile() as batch:
            batch.write("".join(oid + "\n" for oid, _ in missing).encode())
            batch.seek(0)
            with subprocess.Popen(
                cmd + ["cat-file", "--batch"], stdin=batch, stdout=subprocess.PIPE
            ) as proc:
                for oid, path in missing:
                    header = proc.stdout.readline().decode().strip().split()
                    if len(header) != 3 or header[:2] != [oid, "blob"]:
                        raise ValueError(f"Unresolved GPC raw blob {oid}")
                    size = int(header[2])
                    data = proc.stdout.read(size)
                    if (
                        proc.stdout.read(1) != b"\n"
                        or hashlib.sha1(f"blob {size}\0".encode() + data).hexdigest() != oid
                    ):
                        raise ValueError(f"GPC blob integrity failure {oid}")
                    path.parent.mkdir(parents=True, exist_ok=True)
                    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
                        f.write(data)
                    os.replace(f.name, path)
                if proc.wait():
                    raise OSError("GPC low-dimensional object read failed")
    out = dict(
        revision=ref,
        stores=sorted(stores),
        retained_git_blobs=len(files),
        transfer="filtered Git objects; only observation, command, contacts and boundary chunks exported",
    )
    write_json(dest / "files.json", out)
    return out


def gpc_episodes(directory, store):
    group = zarr.open_group(str(Path(directory) / store), mode="r")
    ends = np.array(group["meta/episode_ends"][:], dtype=np.int64)
    states, actions = group["data/state"][:], group["data/action"][:]
    contacts = group["data/n_contacts"][:] if "data/n_contacts" in group else None
    if (
        not len(ends)
        or ends[-1] != len(states)
        or len(actions) != len(states)
        or np.any(np.diff(ends, prepend=0) < 2)
    ):
        raise ValueError(f"GPC episode boundaries invalid for {store}")
    for i, (start, stop) in enumerate(zip(np.r_[0, ends[:-1]], ends, strict=True)):
        yield (
            f"{Path(store).stem}/{i}",
            states[start:stop],
            actions[start : stop - 1],
            None if contacts is None else contacts[start:stop].ravel(),
            "T-unverified",
        )


def inventory(root, *, download=False):
    from rechunk.data.prepare import ARCHIVE_SHA, ARCHIVE_URL

    root = Path(root)
    result = {
        "original": dict(url=ARCHIVE_URL, sha256=ARCHIVE_SHA, kind="archived human demonstrations"),
        "collection": dict(kind="new measured canonical simulator trajectories"),
    }
    for name, (repo, rev) in PINS.items():
        dest = root / "downloads" / name / "revision.json"
        if not dest.exists():
            with urlopen(f"{HF}/api/datasets/{repo}/revision/{rev}", timeout=30) as f:
                meta = json.load(f)
            if meta["sha"] != rev:
                raise ValueError("source pin mismatch")
            files = [r["rfilename"] for r in meta.get("siblings", [])]
            write_json(
                dest,
                dict(
                    revision=rev,
                    license=meta.get("cardData", {}).get("license", "unspecified"),
                    file_count=len(files),
                    stores=[
                        f[:-8]
                        for f in files
                        if f.startswith("world_model_data/") and f.endswith(".zarr/.zgroup")
                    ],
                ),
            )
        result[name] = {**read(dest), "url": f"{HF}/datasets/{repo}/tree/{rev}"}
    info_path = root / "downloads/lerobot/info.json"
    if not info_path.exists():
        with urlopen(_url("lerobot", "meta/info.json"), timeout=30) as f:
            write_json(info_path, json.load(f))
    mirror = read(info_path)
    result["lerobot"]["metadata"] = {
        k: mirror[k] for k in ("total_episodes", "total_frames", "fps", "features")
    }
    result["lerobot"]["decision"] = "alternate 206-episode encoding; only pusher state; excluded"
    if download:
        result["dino"]["payload"] = dino_payload(root)
        result["gpc"]["payload"] = gpc_payload(root)
    write_json(root / "downloads/inventory.json", result)
    return result


def _check_dino(task):
    """Audit every retained command of each DINO episode, stopping at first bad clock."""
    from .data import ANGLE_TOL, POSE_TOL, pose_error
    from rechunk.environments.pusht import PushT

    key, obs, actions, seed = task
    max_xy = max_angle = 0.0
    reason = "source_end"
    env = PushT(seed)
    contacts = [env.sim.n_contact_points]
    attempted = 0
    try:
        for i, u in enumerate(actions):
            if np.any(u < 0.0) or np.any(u > 512.0):
                reason = "first_out_of_bounds_raw_command"
                break
            state, _, done, info = env.step(u)
            attempted += 1
            xy, angle = pose_error(state, obs[i + 1])
            # Compatibility tolerance is 1/4 px and 0.057 degrees across the complete
            # replayed prefix, including contact. Branch reconstruction is far stricter.
            if xy > 0.25 or angle > 0.001:
                reason = "first_canonical_pose_disagreement"
                break
            max_xy, max_angle = max(max_xy, xy), max(max_angle, angle)
            contacts.append(env.sim.n_contact_points)
            if done:
                reason = "canonical_" + info["termination"]
                break
        audit = dict(
            id=key,
            original_steps=len(actions),
            eligible_steps=len(contacts) - 1,
            attempted_commands=attempted,
            reset_seed=seed,
            stop=reason,
            max_retained_coord_error_px=max_xy,
            max_retained_wrapped_angle_error_rad=max_angle,
            full_prefix_strict=max_xy <= POSE_TOL and max_angle <= ANGLE_TOL,
        )
        if reason == "first_canonical_pose_disagreement":
            audit.update(first_excluded_coord_error_px=xy, first_excluded_wrapped_angle_rad=angle)
        return audit, np.array(contacts, dtype=np.int16)
    finally:
        env.close()


def _append_dino(builder, compat, dataset, root, workers):
    from concurrent.futures import ProcessPoolExecutor
    import multiprocessing
    from .data import pose_error
    from collections import Counter

    raw = dino_payload(root)
    directory = Path(root) / "downloads/dino"
    episodes = list(dino_episodes(directory))
    starts = np.stack([dataset.episode(i).obs[0] for i in range(len(dataset.meta["lengths"]))])

    # Multiple encodings of the same original start, including angle wrap, must not
    # yield different families. Avoid inferring ancestry from merely nearby positions.
    def match(o):
        equal = np.max(np.abs(starts[:, :4] - o[:4]), axis=1) <= 1e-4
        da = starts[:, 4] - o[4]
        equal &= np.abs(np.arctan2(np.sin(da), np.cos(da))) <= 2e-6
        matches = np.flatnonzero(equal)
        return int(matches[0]) if len(matches) == 1 else None

    tasks = []
    disposition = []
    for key, o, a, c, shape in episodes:
        seed = match(o[0])
        if shape != "T" or seed is None:
            disposition.append(
                dict(
                    id=key,
                    stop="unknown_shape_or_reset_family",
                    original_steps=len(a),
                    eligible_steps=0,
                )
            )
            continue
        tasks.append((key, o, a, seed))
    # Keep an immutable per-source compatibility cache. Physical verification is more
    # expensive than fitting the tiny smoke model, and does not depend on split seed.
    from rechunk.artifacts import digest

    version = digest(
        [
            raw["files"],
            dataset.dataset_hash,
            inspect.getsource(_check_dino),
            "pymunk-6.2.1",
            0.25,
            0.001,
        ]
    )
    cache = directory / f"canonical_{version}"
    from .protocol import locked

    with locked(cache):
        manifest = cache / "audits.json"
        if not manifest.exists():
            if workers > 1:
                context = multiprocessing.get_context("fork")
                with ProcessPoolExecutor(max_workers=workers, mp_context=context) as pool:
                    results = list(pool.map(_check_dino, tasks, chunksize=20))
            else:
                results = [_check_dino(t) for t in tasks]
            touch = np.concatenate([c for _, c in results])
            with tempfile.NamedTemporaryFile(dir=cache, delete=False) as f:
                np.save(f, touch)
            os.replace(f.name, cache / "contacts.npy")
            write_json(
                manifest,
                dict(
                    results=[r for r, _ in results],
                    contacts_sha256=file_hash(cache / "contacts.npy"),
                ),
            )
        payload = read(manifest)
        if file_hash(cache / "contacts.npy") != payload["contacts_sha256"]:
            raise ValueError("DINO cached replay contact payload changed")
        touch = np.load(cache / "contacts.npy", mmap_mode="r")
        offset = 0
        native_examples = []
        for (key, o, a, seed), row in zip(tasks, payload["results"], strict=True):
            if key != row["id"] or seed != row["reset_seed"]:
                raise ValueError("DINO cached verification is misaligned")
            n = row["eligible_steps"]
            cs = touch[offset : offset + n + 1]
            offset += n + 1
            disposition.append(row)
            if n == 0:
                continue
            if int(key) in (0, 104, 500, 5000):
                onset = np.flatnonzero(cs[1:n] > 0)
                anchor = int(onset[0]) if len(onset) else n // 2
                anchor = min(anchor, n - 4)
                if anchor >= 0:
                    m = anchor + 4
                    native_examples.append(
                        dict(
                            id=key,
                            obs=o[: m + 1],
                            actions=a[:m],
                            seed=seed,
                            contacts=None,
                            anchor=anchor,
                        )
                    )
            ep = dataset.episode(seed)
            nominal = builder.hashes[builder.rows[seed]["quantized_fingerprint"]]
            if len(a) == len(ep.actions) - 1 and np.allclose(
                a, ep.actions[:-1], rtol=0, atol=0.005
            ):
                builder.aliases.append(
                    dict(
                        source="dino",
                        original_id=key,
                        retained=seed,
                        reason="identical_reset_and_full_nominal_control_program",
                    )
                )
                continue
            # Exact nominal prefixes re-encoded in floating point must not inflate counts.
            if (
                n <= nominal["transitions"]
                and np.allclose(a[:n], ep.actions[:n], rtol=0, atol=0.005)
                and all(
                    x <= y
                    for x, y in zip(
                        pose_error(o[: n + 1], ep.obs[: n + 1]), (0.01, 1e-4), strict=True
                    )
                )
            ):
                builder.aliases.append(
                    dict(
                        source="dino",
                        original_id=key,
                        retained=seed,
                        reason="nominal_actions_and_full_retained_pose_prefix",
                    )
                )
                continue
            builder.append(
                10000 + int(key),
                dict(
                    source="dino",
                    original_id=key,
                    reset_seed=seed,
                    reset_kind="matched_canonical_seed",
                    family=f"expert-{seed}",
                    source_rows=len(o),
                    source_revision=PINS["dino"][1],
                    retention=row["stop"],
                    strict_full_prefix=row["full_prefix_strict"],
                ),
                o[: n + 1],
                a[:n],
                cs if row["full_prefix_strict"] else None,
                "verified_replay_contact_proxy" if row["full_prefix_strict"] else "absent",
            )
    compat["dino"] = dict(
        revision=PINS["dino"][1],
        code_revision=DINO_CODE,
        files=raw,
        source_episodes=len(episodes),
        raw_measured_transitions=sum(len(a) for _, _, a, _, _ in episodes),
        matched_families=len({t[3] for t in tasks}),
        stop_counts=Counter(r["stop"] for r in disposition),
        bounded_command_rule="terminate prefix at first out-of-range absolute command; never clip an unexecuted target into a label",
        comparison="all candidate native prefixes replayed from matched canonical seed; retain poses only through .25 px and .001 rad discrepancy, canonical success/timeout, or true length",
        decision="use verified, nonduplicate measured prefixes",
        audits=disposition,
    )
    probes = _native_comparison(root, "dino", native_examples)
    compat["dino"]["upstream_replay_and_short_branches"] = probes
    compat["physical_cost"]["dino_upstream_and_paired_canonical_probes"] = (
        probes["source_native_steps"] + probes["canonical_comparison_commands"]
    )
    compat["physical_cost"]["dino_verification"] = sum(
        r.get("attempted_commands", 0) for r in disposition
    )


def _gpc_pose_in_canonical(obs):
    """GPC local T vertices equal canonical vertices translated by [0, -45]."""
    o = np.array(obs, dtype=float, copy=True)
    o[:, 2] += 45 * np.sin(o[:, 4])
    o[:, 3] -= 45 * np.cos(o[:, 4])
    return o


def _check_gpc(compat, root):
    from .data import replay_audit

    meta = gpc_payload(root)
    stores = {}
    commands = 0
    native_examples = []
    for store in meta["stores"]:
        seq = gpc_episodes(Path(root) / "downloads/gpc", store)
        num = total = 0
        probes = []
        for i, (key, o, a, c, _) in enumerate(seq):
            if i in (0, len(stores) + 1, 37):
                invalid = np.flatnonzero(np.any((a < 0) | (a > 512), axis=1))
                n = min(len(a), 240, int(invalid[0]) if len(invalid) else len(a))
                if n >= 8 and i == 0 and len(native_examples) < 4:
                    positive = np.flatnonzero(c[1:n] > 0) if c is not None else []
                    anchor = min(int(positive[0]) if len(positive) else n // 2, n - 4)
                    m = anchor + 4
                    native_examples.append(
                        dict(
                            id=key,
                            obs=o[: m + 1],
                            actions=a[:m],
                            seed=None,
                            contacts=c[: m + 1] if c is not None else None,
                            anchor=anchor,
                        )
                    )
                transformed = _gpc_pose_in_canonical(o[: n + 1])
                audit, _ = replay_audit(transformed, a[:n], 0, pose_reset=True, contacts=c)
                commands += audit["native_steps"]
                probes.append(dict(source_id=key, canonical_with_recentered_pose=audit))
            num += 1
            total += len(a)
        stores[store] = dict(episodes=num, transitions=total, checks=probes)
    compat["gpc"] = dict(
        revision=PINS["gpc"][1],
        code_revision=GPC_CODE,
        stores=stores,
        decision="excluded all domain18 stores: changed inertia, mass, recentered shape and response under identical commands",
        pose_conversion="x_c=x_g+45*sin(theta), y_c=y_g-45*cos(theta), same pusher and angle",
        source_geometry="domain_id=18, 30 px T, no obstacles; source body mass=2; original body mass=1",
    )
    probes = _native_comparison(root, "gpc", native_examples)
    compat["gpc"]["upstream_replay_and_short_branches"] = probes
    compat["physical_cost"]["gpc_upstream_and_paired_canonical_probes"] = (
        probes["source_native_steps"] + probes["canonical_comparison_commands"]
    )
    compat["physical_cost"]["gpc_verification"] = commands


def append_public(builder, compat, dataset, root, sources, workers=None):
    if workers is None:
        workers = int(os.getenv("RECHUNK_REPLAY_WORKERS", min(12, len(os.sched_getaffinity(0)))))
    if workers < 1:
        raise ValueError("replay workers must be positive")
    if "dino" in sources:
        _append_dino(builder, compat, dataset, root, workers)
    if "gpc" in sources:
        _check_gpc(compat, root)


def _native_comparison(root, name, examples):
    """Same command intervention in upstream and canonical engines after full prefix."""
    from .source_replay import native_probe
    from .data import pose_error
    from rechunk.environments.pusht import PushT

    upstream = native_probe(root, name, examples)
    count = 0
    for case, report in zip(examples, upstream["cases"], strict=True):
        t = case["anchor"]

        def canonical(perturb):
            env = PushT(case["seed"] if name == "dino" else 0)
            try:
                if name == "gpc":
                    env.reset_to(_gpc_pose_in_canonical(case["obs"][:1])[0])
                contacts = [env.sim.n_contact_points]
                for i, u in enumerate(case["actions"]):
                    if perturb and t <= i < t + 4:
                        u = np.clip(u + [5.0, -3.0], 0.0, 512.0)
                    env.step(u)
                    contacts.append(env.sim.n_contact_points)
                    if env.done:
                        break
                return env.state.copy(), contacts
            finally:
                env.close()

        for branch in ("baseline", "branch"):
            final, touch = canonical(branch == "branch")
            count += len(touch) - 1
            state = np.array(report["source_" + branch])[None, :]
            if name == "gpc":
                state = _gpc_pose_in_canonical(state)
            r = report.setdefault("canonical", {})
            r[branch + "_commands"] = len(touch) - 1
            if len(touch) != len(case["actions"]) + 1:
                r[branch + "_terminal_early"] = True
                continue
            xy, angle = pose_error(state[0], final)
            r[branch + "_max_endpoint_xy_difference_px"] = xy
            r[branch + "_wrapped_endpoint_angle_difference_rad"] = angle
            source_c = report[
                "source_contacts" if branch == "baseline" else "source_branch_contacts"
            ]
            r[branch + "_source_contact_disagreements"] = int(
                np.count_nonzero((np.array(touch) > 0) != (np.array(source_c) > 0))
            )
    upstream["canonical_comparison_commands"] = count
    return upstream


def local_payload(root):
    """A local archive is immutable NPZ records declared in a checksum-bound index.

    A locally submitted trajectory must identify a canonical reset seed. Descendant
    family follows that reset. An uploader cannot give a held-out family a new name.
    """
    base = Path(root) / "downloads/local"
    record = read(base / "manifest.json")
    if record.get("contract") != "pusht-abs-target-10Hz-L2-normalized-xy-sincos-14-v1":
        raise ValueError("unrecognized local observation/action contract")
    for row in record["episodes"]:
        path = (base / row["file"]).resolve()
        if not path.is_relative_to(base.resolve()) or file_hash(path) != row["sha256"]:
            raise ValueError("local measured source checksum or path mismatch")
        with np.load(path, allow_pickle=False) as arrays:
            yield (
                row,
                arrays["obs"],
                arrays["actions"],
                arrays["contacts"].ravel() if "contacts" in arrays else None,
            )


def append_local(builder, compat, dataset, root):
    from .data import replay_audit, validate

    rows = []
    ids = set()
    commands = 0
    for i, (r, o, a, c) in enumerate(local_payload(root)):
        original_id = str(r["id"])
        if original_id in ids:
            raise ValueError("duplicate local source key")
        ids.add(original_id)
        validate(o, a, c)
        seed = r["reset_seed"]
        if type(seed) is not int or not 0 <= seed <= 2**32 - 1:
            raise ValueError("local recordings require canonical reset seeds")
        identity = dict(
            id=original_id,
            sha256=r["sha256"],
            reset_seed=seed,
            source_rows=len(o),
            notice=r["notice"],
        )
        test, cs = replay_audit(o, a, seed, contacts=c)
        commands += test["native_steps"]
        if not test["strict_pose_verified"] or test["compared_steps"] != len(a):
            rows.append(dict(**identity, decision="excluded_failed_native_replay", replay=test))
            continue
        parent = r["parent_demo_id"]
        if parent is not None and (
            type(parent) is not int or not 0 <= parent < len(dataset.meta["lengths"])
        ):
            raise ValueError("invalid claimed local demonstration ancestor")
        if seed < len(dataset.meta["lengths"]) and parent not in (seed, None):
            raise ValueError("local parent differs from known canonical initialization")
        family = (
            f"expert-{parent}"
            if parent is not None
            else (f"expert-{seed}" if seed < len(dataset.meta["lengths"]) else f"reset-{seed}")
        )
        builder.append(
            2_000_000 + i,
            dict(
                source="local",
                original_id=original_id,
                reset_seed=seed,
                reset_kind="legacy_seed",
                family=family,
                source_checksum=r["sha256"],
            ),
            o,
            a,
            cs,
            "canonical_replay_contacts",
        )
        rows.append(dict(**identity, decision="eligible_before_dedup", replay=test))
    compat["local"] = dict(episodes=rows)
    compat["physical_cost"]["local_verification"] = commands
