#!/usr/bin/env python3
"""Read-only, plan-scoped release verification. Never loads a pickle or runs physics."""

import argparse
from collections import Counter
import hashlib
from html.parser import HTMLParser
import json
from pathlib import Path
import sys
from urllib.parse import unquote, urlsplit

import imageio_ffmpeg
import numpy as np
from PIL import Image

from rechunk.artifacts import digest, file_hash, read
from rechunk.data.core import split_ids


class Invalid(ValueError):
    pass


def require(ok, message):
    if not ok:
        raise Invalid(str(message))


def joined(base, relative, within):
    rel = Path(relative)
    require(not rel.is_absolute(), f"absolute artifact path: {relative}")
    dest = (base / rel).resolve(strict=True)
    require(dest.is_relative_to(within.resolve()), f"path escapes artifact root: {relative}")
    return dest


class Verifier:
    def __init__(self, media_samples):
        self.cache = {}
        self.count = Counter()
        self.media_samples = media_samples
        self.visited_pages = set()
        self.decoded = set()
        self.support_cache = {}

    def sha(self, p):
        p = Path(p).resolve(strict=True)
        s = p.stat()
        stamp = (p, s.st_size, s.st_mtime_ns)
        if stamp not in self.cache:
            self.cache[stamp] = file_hash(p)
            self.count["hashed_bytes"] += s.st_size
        return self.cache[stamp]

    def check_hash(self, p, sha):
        require(self.sha(p) == sha, f"SHA-256 mismatch: {p}")

    def index(self, p):
        records = read(p)
        if not isinstance(records, list):
            return []
        items = []
        for ent in records:
            if "file" in ent:
                require("sha256" in ent, f"unhashed index entry at {p}")
                item = joined(p.parent, ent["file"], self.root)
                self.check_hash(item, ent["sha256"])
                items.append((ent, item))
                self.count["indexed_payloads"] += 1
        return items

    def dataset(self, task, cfg):
        d = self.root / "original_data" / task
        m = read(d / "dataset.json")
        require(m["task"] == task and m["source_kind"] == "original_demonstrations", d)
        dsha = digest({k: v for k, v in m.items() if k != "dataset_hash"})
        require(m["dataset_hash"] == dsha, d)
        for name, rec in m["arrays"].items():
            src = joined(d, name + ".npy", d)
            require(src.stat().st_size == rec["bytes"], src)
            self.check_hash(src, rec["sha256"])
        split = read(self.root / "splits" / (task + ".json"))
        ids = split_ids(len(m["lengths"]))
        require(split["ids"] == ids and split["dataset_hash"] == dsha, f"split changed: {task}")
        ids["train"] = ids["train"][: cfg.get("train_limit")]
        norm = read(self.root / "normalizers" / f"{task}-{len(ids['train'])}.json")
        ssha = digest({"dataset_hash": dsha, "ids": ids})
        require(
            norm["split_hash"] == ssha and norm["source_ids"] == ids["train"],
            f"normalizer parents: {task}",
        )
        return (
            ids,
            dict(dataset_hash=dsha, split_hash=ssha, normalizer_hash=digest(norm)),
            m["lengths"],
            norm,
        )

    def html(self, path):
        class Links(HTMLParser):
            def __init__(self):
                super().__init__()
                self.assets = []

            def handle_starttag(self, tag, attrs):
                self.assets.extend(v for k, v in attrs if k in ("href", "src", "poster") and v)

        pending = [Path(path).resolve()]
        while pending:
            page = pending.pop()
            if page in self.visited_pages:
                continue
            self.visited_pages.add(page)
            links = Links()
            links.feed(page.read_text())
            media = {".mp4": [], ".gif": []}
            for raw in links.assets:
                url = urlsplit(raw)
                if url.scheme or url.netloc or not url.path:
                    continue
                target = joined(page.parent, unquote(url.path), self.root)
                require(target.is_file(), f"missing link in {page}: {target}")
                self.count["local_links"] += 1
                if target.suffix.lower() in media:
                    if target not in media[target.suffix.lower()]:
                        media[target.suffix.lower()].append(target)
                if target.suffix.lower() in (".html", ".htm"):
                    pending.append(target)
            for ext, paths in media.items():
                if not paths or not self.media_samples:
                    continue
                for i in np.linspace(
                    0, len(paths) - 1, min(len(paths), self.media_samples), dtype=int
                ):
                    movie = paths[i]
                    if movie in self.decoded:
                        continue
                    self.decoded.add(movie)
                    if ext == ".gif":
                        with Image.open(movie) as im:
                            require(
                                im.format == "GIF" and im.n_frames > 0 and min(im.size) > 0, movie
                            )
                            im.seek(im.n_frames - 1)
                            im.convert("RGB").load()
                    else:
                        frames = imageio_ffmpeg.read_frames(str(movie), pix_fmt="rgb24")
                        try:
                            meta = next(frames)
                            w, h = meta["size"]
                            rgb = next(frames)
                            require(
                                w * h > 0
                                and meta["fps"] > 0
                                and meta["duration"] > 0
                                and len(rgb) == w * h * 3,
                                movie,
                            )
                        finally:
                            frames.close()
                    self.count["decoded_" + ext[1:]] += 1

    def calibration(self, cal_path, parents, ids, normalizer):
        c = read(cal_path)
        args = {k: c[k] for k in (*parents, "config", "central_hash", "members", "task")}
        require(c["signature"] == digest(args), f"calibration signature: {cal_path}")
        require(
            all(c[k] == v for k, v in parents.items()) and c["native_scales"] == normalizer,
            cal_path,
        )
        require(
            all(r["episode_id"] in ids["validation"] for r in c.get("disagreement_validation", [])),
            cal_path,
        )
        if c.get("disagreement_validation") and "spread_calibration_failure" not in c:
            q = np.quantile(
                [r["spread"] for r in c["disagreement_validation"]],
                c["config"]["spread_quantile"],
                axis=0,
            )
            np.testing.assert_allclose(q, c["spread_max_by_step"], atol=1e-12, rtol=1e-12)
        if str(c["config"]["support_quantile"]) in c["support_quantiles"]:
            require(
                c["support_max"] == c["support_quantiles"][str(c["config"]["support_quantile"])][1],
                cal_path,
            )
        # Older manifests store the parameter/parent signature, then bind the
        # numerical support cut to each attempt. Recompute the train-only index
        # and held-out quantiles directly from read-only native arrays as well.
        key = (str(self.root), parents["split_hash"], c["config"]["L"], c["config"]["k_neighbors"])
        if key not in self.support_cache:
            from scipy.spatial import cKDTree
            from rechunk.data.core import Normalizer

            d = self.root / "original_data" / c["task"]
            norm = Normalizer(normalizer)
            obs = np.load(d / "obs.npy", mmap_mode="r")
            actions = np.load(d / "actions.npy", mmap_mode="r")
            lengths = read(d / "dataset.json")["lengths"]
            offsets = np.r_[0, np.cumsum(lengths)]
            L = key[-2]

            def pairs(subset):
                chunks = []
                for i in subset:
                    t = np.arange(offsets[i] + L - 1, offsets[i + 1] - 1)
                    if len(t):
                        index = t[:, None] + np.arange(1 - L, 1)
                        chunks.append(
                            np.concatenate(
                                (
                                    norm.obs(obs[index]).reshape(len(t), -1),
                                    norm.action(actions[index]).reshape(len(t), -1),
                                ),
                                axis=1,
                            )
                        )
                return np.concatenate(chunks)

            train = pairs(ids["train"])
            val = pairs(ids["validation"])
            distances = cKDTree(train).query(val, k=[1, key[-1]])[0] / np.sqrt(train.shape[1])
            self.support_cache[key] = (distances, len(train))
        distances, n_train = self.support_cache[key]
        require(
            len(distances) == c["validation_pairs"] and n_train == c["training_pairs"], cal_path
        )
        for q, stored in c["support_quantiles"].items():
            np.testing.assert_allclose(
                np.quantile(distances, float(q), axis=0), stored, rtol=1e-10, atol=1e-12
            )
        np.testing.assert_allclose(
            np.quantile(distances[:, 1], c["config"]["support_quantile"]),
            c["support_max"],
            rtol=1e-10,
            atol=1e-12,
        )
        self.count["calibrations"] += 1
        return c

    def labels(self, p, cal, ids, lengths, parents):
        m = read(p)
        require(
            m["source_kind"] == "model_generated_training_target" and m["source_split"] == "train",
            p,
        )
        require(all(m[k] == v for k, v in parents.items()), p)
        require(
            m["calibration_hash"] == cal["signature"]
            and m["world_model_checkpoint_hash"] == cal["central_hash"],
            p,
        )
        require(m["teacher_config_hash"] == digest(m["config"]), p)
        accepted = joined(p.parent, m["examples"], p.parent)
        attempts = p.parent / "attempts.jsonl"
        self.check_hash(accepted, m["sha256"])
        self.check_hash(attempts, m["attempts_hash"])
        accepted_ids = []
        accepted_digests = {}
        seen = set()
        rejection = Counter()
        n = 0
        for lineno, line in enumerate(attempts.open(), 1):
            r = json.loads(line)
            eid = r["episode_id"]
            key = r["example_id"]
            require(
                eid in ids["train"]
                and r["source_split"] == "train"
                and r["source_kind"] == m["source_kind"],
                f"{attempts}:{lineno} split",
            )
            require(
                key not in seen
                and all(
                    r[k] == m[k]
                    for k in (
                        *parents,
                        "proposal_checkpoint_hash",
                        "world_model_checkpoint_hash",
                        "teacher_config_hash",
                        "calibration_hash",
                    )
                ),
                f"{attempts}:{lineno} parents",
            )
            seen.add(key)
            L, H, K, B, F = (r[k] for k in ("L", "H", "K", "B", "L_f"))
            t, q = r["t"], r["q"]
            require(
                q == t + K
                and t >= L - 1
                and t % K == 0
                and q + H <= lengths[eid]
                and q + B + F < lengths[eid],
                f"{attempts}:{lineno} times",
            )
            if r.get("support") is not None:
                require(
                    r["support"]["threshold"] == cal["support_max"],
                    f"{attempts}:{lineno} calibration changed",
                )
            if r["accepted"]:
                require(
                    not r["rejection_reasons"]
                    and r["target"] is not None
                    and not r.get("evaluation_only"),
                    f"{attempts}:{lineno} accepted",
                )
                require(
                    r["cache"] == r["chunk"][K:]
                    and r["target"][:B] == r["final_commands"]
                    and r["target"][B:] == r["reference_target"][B:],
                    f"{attempts}:{lineno} target alignment",
                )
                accepted_ids.append(key)
                accepted_digests[key] = hashlib.sha256(line.strip().encode()).digest()
            else:
                require(
                    bool(r["rejection_reasons"]), f"{attempts}:{lineno} missing rejection reason"
                )
                rejection.update(r["rejection_reasons"])
            n += 1
        found = []
        for line in accepted.open():
            r = json.loads(line)
            key = r["example_id"]
            require(
                key in accepted_digests
                and accepted_digests[key] == hashlib.sha256(line.strip().encode()).digest(),
                f"accepted row is not the exact attempted record: {key}",
            )
            found.append(key)
        require(
            found == accepted_ids
            and len(found) == m["count"]
            and n == m["attempts"]
            and dict(rejection) == m["overlapping_rejections"],
            p,
        )
        self.count["attempt_records"] += n
        self.count["accepted_records"] += len(found)
        return m, accepted_ids

    def policy_trace(self, m, example_ids):
        cfg = m["cfg"]
        seed = cfg["seed"]
        batch = cfg["batch_size"]
        a = np.random.default_rng(np.random.SeedSequence([seed, 1]))
        b = np.random.default_rng(np.random.SeedSequence([seed, 2]))
        total_syn = 0
        counts = Counter()
        rolling = bytes(32)
        for st in range(1, m["completed_updates"] + 1):
            n = int(st * batch * cfg["synthetic_fraction"]) - total_syn if example_ids else 0
            oo = a.integers(m["original_anchor_count"], size=batch - n).astype("<i8")
            ss = (
                b.integers(len(example_ids), size=n).astype("<i8")
                if n
                else np.array([], dtype="<i8")
            )
            rolling = hashlib.sha256(rolling + oo.tobytes() + ss.tobytes()).digest()
            counts.update(example_ids[i] for i in ss)
            total_syn += n
        require(
            rolling.hex() == m["sampling_trace"]
            and m["synthetic_targets"] == total_syn
            and dict(counts) == m["label_draw_counts"]
            and m["stage_targets"] == batch * m["completed_updates"]
            and m["original_targets"] + total_syn == m["stage_targets"],
            f"draw trace or target counters: {m['task']} {cfg['method']}",
        )
        self.count["sampling_traces"] += 1

    def run(self, p, allow_pending=False):
        p = p.resolve(strict=True)
        plan = read(p)
        self.root = p.parents[2]
        cfg = plan["config"]
        require(plan["config_hash"] == digest(cfg) and not plan["over_budget"], p)
        jobs = {j["id"]: j for j in plan["jobs"]}
        recs = {
            jid: read(q) if (q := p.parent / "jobs" / jid / "stage.json").exists() else j
            for jid, j in jobs.items()
        }
        final = plan["scope"] == "final"
        held = "test" if final else "validation"
        if final and any(
            j["status"] == "completed"
            and j["kind"] in ("recorded", "audit", "evaluate", "report", "proposals")
            for j in recs.values()
        ):
            frozen = read(p.parent / "frozen.json")
            require(
                frozen["config_hash"] == plan["config_hash"]
                and frozen["selection_sha256"]
                == hashlib.sha256(frozen["rationale"].encode()).hexdigest(),
                "final metrics without matching selection receipt",
            )
            self.count["freeze_receipts"] += 1
        datasets = {t: self.dataset(t, cfg) for t in cfg["tasks"]}
        traces = {}
        labels = {}
        completed = 0
        for jid, j in recs.items():
            st = j["status"]
            kind = j["kind"]
            prefix = jid.rsplit("/", 1)[0]
            task = j["task"]
            if st != "completed":
                require(st == "not-run" or allow_pending, f"{jid} status {st}")
                if st == "not-run":
                    require(bool(j.get("reason")), jid)
                continue
            completed += 1
            ids, parents, lengths, norm = datasets[task]
            require(
                j["config_hash"] == plan["config_hash"]
                and all(j[k] == v for k, v in parents.items()),
                f"{jid} lineage",
            )
            for dep in j["dependencies"]:
                require(
                    j["parents"][dep] == digest(recs[dep]), f"{jid} parent stage changed: {dep}"
                )
            outputs = {}
            for k, v in j["outputs"].items():
                path = joined(self.root, v["path"], self.root)
                if not final:
                    require(
                        not {"final_prediction_tests", "final_policy_tests"}.intersection(
                            path.parts
                        ),
                        f"unfrozen access to final results: {path}",
                    )
                self.check_hash(path, v["sha256"])
                outputs[k] = path
            require(outputs, f"{jid} empty completed stage")
            if kind == "proposals":
                for split, path in outputs.items():
                    require(split in ("train", held), path)
                    for r in read(path):
                        require(
                            r["episode_id"] in ids[split]
                            and r["source_split"] == split
                            and all(r[k] == v for k, v in parents.items()),
                            path,
                        )
            if kind == "wm":
                tr = read(outputs["model"].parent / "training.json")
                require(
                    tr["checkpoint_hash"] == self.sha(outputs["model"])
                    and all(tr[k] == v for k, v in parents.items()),
                    jid,
                )
                for member in tr.get("members", []):
                    mp = joined(outputs["model"].parent, member["path"], outputs["model"].parent)
                    self.check_hash(mp, member["hash"])
                    member_data = read(mp.parent / "training.json")
                    require(set(member_data["episode_sample"]) <= set(ids["train"]), mp)
                require(set(tr.get("episode_sample", [])) <= set(ids["train"]), jid)
            if kind == "recorded":
                for name, r in read(outputs["scores"]).items():
                    require(r["split"] == held and all(r[k] == v for k, v in parents.items()), jid)
                    cases = read(
                        joined(outputs["scores"].parent / name, r["cases_file"], self.root)
                    )
                    require(
                        len(cases) == r["cases"]
                        and all(c["episode_id"] in ids[held] for c in cases),
                        jid,
                    )
            if kind == "labels":
                cal = self.calibration(
                    self.root / "calibration" / p.parent.name / prefix / "teacher_calibration.json",
                    parents,
                    ids,
                    norm,
                )
                manifest, rows = self.labels(outputs["labels"], cal, ids, lengths, parents)
                producer = (
                    recs.get(prefix + "/R", {}).get("outputs", {}).get("policy", {}).get("sha256")
                )
                if producer is not None:
                    require(manifest["proposal_checkpoint_hash"] == producer, jid)
                labels[prefix] = (rows, self.sha(outputs["labels"]))
            if kind == "policy":
                m = read(outputs["training"])
                require(
                    m["checkpoint_hash"] == self.sha(outputs["policy"])
                    and m["train_episode_ids"] == ids["train"],
                    jid,
                )
                require(
                    m["original_anchor_count"]
                    == sum(
                        max(0, (lengths[i] - m["cfg"]["H"]) // m["cfg"]["K"] + 1)
                        for i in ids["train"]
                    ),
                    jid,
                )
                eids = []
                if m["label_manifest_hash"] is not None:
                    eids, h = labels[prefix]
                    require(
                        h == m["label_manifest_hash"] and len(eids) == m["accepted_example_count"],
                        jid,
                    )
                self.policy_trace(m, eids)
                traces[jid] = m
            if kind == "audit":
                for _, item in self.index(outputs["cases"]):
                    r = read(item)
                    if r["status"] in ("completed", "partial"):
                        reference_split = held if r["source"] == "A" else "validation"
                        require(
                            r["split"] == held
                            and r["episode_id"] in ids[reference_split]
                            and r["proposal"]["episode_id"] in ids[held],
                            item,
                        )
            if kind == "evaluate":
                self.index(outputs["rollouts"])
            if kind == "report":
                self.html(outputs["gallery"])
        for prefix in {j.rsplit("/", 1)[0] for j in traces}:
            for left, right in (("F", "R"), ("F+C", "R+C")):
                a, b = traces.get(prefix + "/" + left), traces.get(prefix + "/" + right)
                if a is not None and b is not None:
                    require(
                        all(
                            a[k] == b[k]
                            for k in (
                                "warm_start_hash",
                                "label_manifest_hash",
                                "sampling_trace",
                                "label_draw_counts",
                                "stage_targets",
                            )
                        ),
                        f"paired control mismatch: {prefix} {left}/{right}",
                    )
                    self.count["paired_controls"] += 1
        print(
            f"{p.parent.name}: {completed}/{len(jobs)} completed stages; remaining statuses {dict(Counter(j['status'] for j in recs.values() if j['status'] != 'completed'))}"
        )
        self.count["stages"] += completed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, action="append", required=True)
    parser.add_argument(
        "--allow-pending",
        action="store_true",
        help="Verify existing completed branches of an in-progress or planned run",
    )
    parser.add_argument(
        "--media-samples",
        type=int,
        default=2,
        help="Representative MP4s and GIFs per linked HTML page",
    )
    args = parser.parse_args()
    require(args.media_samples >= 0, "media sample count must be nonnegative")
    v = Verifier(args.media_samples)
    for p in args.plan:
        v.run(p, args.allow_pending)
    print(
        json.dumps(
            {**v.count, "unique_files_hashed": len(v.cache), "html_pages": len(v.visited_pages)},
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, KeyError, AssertionError) as exc:
        print(f"verification failed: {exc}", file=sys.stderr)
        raise SystemExit(1)
