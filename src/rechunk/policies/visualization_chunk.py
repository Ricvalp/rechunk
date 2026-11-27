"""Draw a single EMA policy plan from a recorded validation history."""

from pathlib import Path

import numpy as np

from rechunk.artifacts import file_hash, read
from .records import encoded_history, require_original
from .sampling import decision_seed, load_policy


def load_visualization_chunk(ds, checkpoint, episode_id, t, *, seed=31, device="cpu"):
    """Return native commands and their source, including the cache supplied to R.

    R follows its checkpoint's decision clock on the recorded history. Sampling
    requires no recorded commands after the requested decision, so a proposal can
    also be drawn near a demonstration's end. The caller chooses how many of the
    returned actions to execute in the diagnostic.
    """
    require_original(ds)
    if (
        not isinstance(episode_id, (int, np.integer))
        or isinstance(episode_id, (bool, np.bool_))
        or episode_id not in ds.split["validation"]
    ):
        raise ValueError("Policy visualization requires an original validation episode")
    if not isinstance(seed, (int, np.integer)) or isinstance(seed, (bool, np.bool_)) or seed < 0:
        raise ValueError("The policy sampling seed must be a nonnegative integer")
    ep = ds.episode(episode_id)
    if (
        not isinstance(t, (int, np.integer))
        or isinstance(t, (bool, np.bool_))
        or not 0 <= t < len(ep.obs)
    ):
        raise ValueError("The policy decision step must index an observed validation pose")
    t = int(t)
    requested = Path(checkpoint).expanduser().absolute()
    path = requested.resolve(strict=True)
    receipt = read(path.with_name("manifest.json"))
    policy = load_policy(path, ds, device)
    cfg = policy.cfg
    method = cfg["method"]
    if method not in ("W0", "R"):
        raise ValueError(f"Policy visualization requires a W0 or R checkpoint, received {method}")
    if file_hash(path) != receipt["checkpoint_hash"]:
        raise ValueError("Policy checkpoint changed while loading the illustration")
    H, K, L = cfg["H"], cfg["K"], cfg["L"]
    if method == "R" and t % K:
        raise ValueError(
            f"R samples every {K} actions from demonstration step 0. "
            f"Choose --t on a multiple of {K} (received {t})."
        )

    # Each draw uses the same explicit noise stream and native cache convention as
    # build_chains. W0 has no dependence on earlier decisions. For R, walk only
    # through the requested decision, carrying its own projected commands forward.
    cache = None
    decisions = range(0, t + 1, K) if method == "R" else (t,)
    for at in decisions:
        proposal_seed = decision_seed(seed, episode_id, at)
        noise = np.random.default_rng(proposal_seed).standard_normal((H, 2), dtype=np.float32)
        context = encoded_history(ep, at, L, ds.norm)
        chunk = policy.sample(context, cache, noise)
        if at < t:
            cache = chunk[K:]

    return chunk, {
        "source_kind": "frozen_policy_proposal",
        "source_split": "validation",
        "history_source": "recorded validation observations and previous expert actions",
        "method": method,
        **{key: cfg[key] for key in ("H", "K", "L", "M")},
        "weights": "EMA",
        "requested_checkpoint": str(requested),
        "checkpoint": str(path),
        "checkpoint_hash": receipt["checkpoint_hash"],
        "checkpoint_update": receipt["completed_updates"],
        "training_seed": cfg["seed"],
        "episode_id": int(episode_id),
        "t": t,
        "chain_seed": int(seed),
        "proposal_seed": proposal_seed,
        "previous_decision_step": t - K if cache is not None else None,
        "source_cache": cache.tolist() if cache is not None else [],
    }
