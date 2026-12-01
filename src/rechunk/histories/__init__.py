"""Causal histories with observation slots before command slots. Last axis is features."""

import numpy as np


def _cat(xs):
    if isinstance(xs[0], np.ndarray):
        return np.concatenate(xs, axis=-1)
    import torch

    return torch.cat(xs, dim=-1)


def history(episode, t, L, norm):
    if L < 1 or not 0 <= t < len(episode.obs):
        raise IndexError("invalid observation anchor or history length")
    times = np.arange(t - L + 1, t + 1)
    measured = times >= 0
    observations = norm.obs(episode.obs[times.clip(min=0)])
    # Zero in normalized coordinates is the training mean command. Invalid slots are
    # explicitly masked. No command at or beyond the decision time is read.
    issued = np.zeros((L - 1, episode.actions.shape[-1]), dtype=np.float32)
    if measured[:-1].any():
        issued[measured[:-1]] = norm.action(episode.actions[times[:-1][measured[:-1]]])
    flat = np.concatenate([observations.reshape(-1), issued.reshape(-1)])
    return flat.astype(np.float32), np.concatenate([measured, measured[:-1]])


def shift_history(flat, next_encoded, issued_encoded, L, d):
    action_dim = issued_encoded.shape[-1]
    if L < 1 or flat.shape[-1] != L * d + (L - 1) * action_dim:
        raise ValueError("history shape disagrees with L and d")
    if L == 1:
        return next_encoded
    return _cat((flat[..., d : L * d], next_encoded, flat[..., L * d + action_dim :], issued_encoded))


def valid_anchors(rows, kind, *, L=2, H=16, K=4, B=4, L_f=2, horizon=1):
    """A policy may use the last command, a measured forecast needs its successor."""
    if min(H, L, K, B, horizon) < 1 or L_f < 0 or B > H or K > H:
        raise ValueError("invalid horizon")
    if kind == "policy":
        return range(max(0, rows - H + 1))
    if kind == "forecast":
        return range(max(0, rows - horizon))
    if kind == "teacher":
        if not (1 <= B <= H and 1 <= K < H):
            raise ValueError("teacher requires 1 <= B <= H and 1 <= K < H")
        # q+H-1 is a command index, q+B+L_f is an observation index.
        return range(L - 1, max(0, rows - K - max(H - 1, B + L_f)))
    raise ValueError(f"unknown anchor kind {kind}")
