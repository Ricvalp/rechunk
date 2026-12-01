import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch

from rechunk.data import project

from .network import TemporalUNet, sample_normalized
from .records import Anchors, data_ids, file_digest, require_original, verify_ids


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    os.replace(tmp, path)


def model_digest(net):
    h = hashlib.sha256()
    for key, value in net.state_dict().items():
        h.update(key.encode())
        h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def read_completed(checkpoint, ds):
    # A best or periodic alias points to an immutable snapshot. Resolve it once
    # so weights and the sibling receipt come from the same selected update.
    checkpoint = Path(checkpoint).resolve()
    manifest = json.loads(checkpoint.with_name("manifest.json").read_text())
    verify_ids(manifest, ds)
    if manifest.get("status") != "completed" or manifest.get(
        "checkpoint_hash"
    ) != file_digest(checkpoint):
        raise ValueError("incomplete or mismatched policy checkpoint")
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    verify_ids(state, ds)
    return state, manifest


class FrozenPolicy:
    def __init__(self, net, ds, cfg, device):
        self.net = net.eval()
        self.ds = ds
        self.cfg = cfg
        self.device = torch.device(device)

    @torch.inference_mode()
    def _sample(self, hist, padded_cache, mask, noise, M, *, trace=None):
        d = self.device
        hist, cache, mask, noise = (
            torch.as_tensor(x, dtype=torch.float32, device=d)
            for x in (hist, padded_cache, mask, noise)
        )
        normalized = sample_normalized(
            self.net, self.cfg, hist, cache, mask, noise, M, trace=trace
        )
        native = project(self.ds.task, self.ds.norm.decode_action(normalized))
        if not torch.isfinite(native).all():
            raise FloatingPointError("non-finite policy action chunk")
        return native.cpu().numpy()

    def sample(self, history_features, cache, noise, M=None, *, trace=None):
        """Sample a projected chunk. Histories append the causal mask; cache is native [H-K,A]."""
        hist = np.asarray(history_features, dtype=np.float32)
        single = hist.ndim == 1
        hist = np.atleast_2d(hist)
        H, K = self.cfg["H"], self.cfg["K"]
        eps = np.asarray(noise, dtype=np.float32)
        if single:
            eps = eps[None]
        action_dim = self.cfg.get("action_dim", len(self.ds.norm.record["action_mean"]))
        if eps.shape != (len(hist), H, action_dim):
            raise ValueError(
                "noise shape must agree with policy horizon and action dimension"
            )
        padded = np.zeros_like(eps)
        mask = np.zeros((len(hist), H, 1), np.float32)
        if cache is not None and np.asarray(cache).size:
            native = np.asarray(cache)
            if single:
                native = native[None]
            if native.shape != (len(hist), H - K, action_dim):
                raise ValueError("incompatible retained cache length or batch size")
            if self.cfg["method"] in ("R", "R+C", "R+E"):
                padded[:, : H - K] = self.ds.norm.action(native)
                mask[:, : H - K] = 1
        result = self._sample(
            hist, padded, mask, eps, self.cfg["M"] if M is None else M, trace=trace
        )
        return result[0] if single else result


def load_policy(checkpoint, ds, device="cpu"):
    state, _ = read_completed(checkpoint, ds)
    net = TemporalUNet(
        state["history_dim"],
        state["cfg"]["width"],
        state["cfg"].get("action_dim", 2),
        revision=state["cfg"].get("revision", True),
    ).to(device)
    net.load_state_dict(state["ema"])
    net.requires_grad_(False)
    return FrozenPolicy(net, ds, state["cfg"], device)


def decision_seed(seed, episode_id, t):
    return int(
        np.random.SeedSequence([seed, episode_id, t]).generate_state(1, np.uint64)[0]
    )


def build_chains(policy, anchors, seed, selected=()):
    """Build each trajectory from t=0, with a fresh independent stream per (episode,t)."""
    cfg = policy.cfg
    H, K = cfg["H"], cfg["K"]
    action_dim = anchors.targets.shape[-1]
    bank = np.zeros((len(anchors.ids), H - K, action_dim), np.float32)
    native_sources = np.zeros_like(bank)
    index = {key: i for i, key in enumerate(anchors.ids)}
    selected = set(selected)
    outputs = {}
    for t, group in sorted(anchors.groups.items()):
        for start in range(0, len(group), cfg["bank_batch"]):
            indices = group[start : start + cfg["bank_batch"]]
            ids = [anchors.ids[i] for i in indices]
            seeds = [decision_seed(seed, e, t) for e, t in ids]
            noise = np.stack(
                [
                    np.random.default_rng(s).standard_normal(
                        (H, action_dim), dtype=np.float32
                    )
                    for s in seeds
                ]
            )
            use_cache = t > 0 and cfg["method"] in ("R", "R+C", "R+E")
            chunks = policy.sample(
                anchors.histories[indices],
                native_sources[indices] if use_cache else None,
                noise,
            )
            for j, (e, at) in enumerate(ids):
                successor = index.get((e, at + K))
                if successor is not None:
                    suffix = chunks[j, K:]
                    native_sources[successor] = suffix
                    bank[successor] = policy.ds.norm.action(suffix)
                if (e, at) in selected:
                    outputs[(e, at)] = dict(
                        chunk=chunks[j].tolist(),
                        proposal_seed=seeds[j],
                        source_cache=native_sources[indices[j]].tolist()
                        if use_cache
                        else [],
                    )
    return bank, outputs


def generate_proposals(
    ds,
    checkpoint,
    cases,
    *,
    seed,
    split="train",
    out=None,
    device="cpu",
    final_frozen=False,
):
    require_original(ds)
    if split not in ("train", "validation", "test") or (
        split == "test" and not final_frozen
    ):
        raise ValueError("use a declared development or explicitly frozen final split")
    cases = [(int(e), int(t)) for e, t in cases]
    if not cases or len(cases) != len(set(cases)):
        raise ValueError(
            "proposal cases must be a nonempty list of unique episode/anchor pairs"
        )
    if any(e not in ds.split[split] for e, _ in cases):
        raise ValueError("proposal parent belongs to another split")
    policy = load_policy(checkpoint, ds, device)
    cfg = policy.cfg
    if split == "train" and cfg["method"] not in ("W0", "F", "R", "DP"):
        raise ValueError(
            "production proposals require a frozen demonstration-only policy"
        )
    episodes = sorted(set(e for e, _ in cases))
    anchors = Anchors.recorded(
        ds, episodes, cfg["L"], cfg["H"], cfg["K"], fitting=split == "train"
    )
    if not set(cases).issubset(anchors.ids):
        raise ValueError("proposal requires an in-bounds recorded decision anchor")
    _, available = build_chains(policy, anchors, seed, cases)
    provenance = {
        **data_ids(ds),
        "proposal_checkpoint_hash": file_digest(checkpoint),
        "source_split": split,
        "source_kind": "frozen_policy_proposal",
        "chain_seed": seed,
        "method": cfg["method"],
        **{k: cfg[k] for k in ("H", "K", "M", "L")},
    }
    rows = [
        {**provenance, "episode_id": e, "t": t, **available[(e, t)]} for e, t in cases
    ]
    if out is not None:
        write_json(out, rows)
    return rows
