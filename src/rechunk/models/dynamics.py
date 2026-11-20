"""Differentiable, native-rate predictors. State and latent contexts advance together."""

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from rechunk.data import shift_history


def tensor(x, like=None):
    if isinstance(x, np.ndarray) and not x.flags.writeable:
        x = x.copy()
    return torch.as_tensor(
        x,
        dtype=like.dtype if like is not None else torch.float32,
        device=like.device if like is not None else "cpu",
    )


def tower(inputs, width, outputs):
    return nn.Sequential(
        nn.Linear(inputs, width),
        nn.SiLU(),
        nn.Linear(width, width),
        nn.SiLU(),
        nn.Linear(width, width),
        nn.SiLU(),
        nn.Linear(width, outputs),
    )


def rotate_pair(pair, delta):
    s, c = pair.unbind(-1)
    return torch.stack((s * delta.cos() + c * delta.sin(), c * delta.cos() - s * delta.sin()), -1)


@dataclass
class Context:
    h: torch.Tensor
    z: torch.Tensor | None = None

    def expand(self, n):
        return Context(self.h.expand(n, -1), None if self.z is None else self.z.expand(n, -1, -1))


class Predictor(nn.Module):
    def __init__(self, task, L):
        super().__init__()
        self.task, self.L = task, L
        self.d = 6 if task == "pusht" else 4
        self.flat = self.L * self.d + (self.L - 1) * 2
        self.register_buffer("origin", torch.empty(0))
        self.checkpoint_hash = None
        self.lineage = None
        self.evaluation_only = False

    def start(self, h, images=None):
        return Context(h)

    def current(self, h):
        return h[..., (self.L - 1) * self.d : self.L * self.d]

    def advance(self, ctx, action):
        obs, z = self.next_obs(ctx, action)
        return Context(shift_history(ctx.h, obs, action, self.L, self.d), z)


class StateMLP(Predictor):
    def __init__(self, task, L, width=256, probabilistic=False):
        super().__init__(task, L)
        self.native_dim = 5 if task == "pusht" else 4
        self.probabilistic = probabilistic
        self.net = tower(self.flat + 2, width, self.native_dim * (1 + probabilistic))

    def output(self, ctx, a):
        raw = self.net(torch.cat((ctx.h, a), -1))
        delta = raw[..., : self.native_dim]
        old = self.current(ctx.h)
        if self.task == "pusht":
            mean = torch.cat(
                (old[..., :4] + delta[..., :4], rotate_pair(old[..., -2:], delta[..., 4])), -1
            )
        else:
            mean = old + delta
        return mean, raw[..., self.native_dim :].clamp(-8, 4)

    def next_obs(self, ctx, a):
        return self.output(ctx, a)[0], None

    def loss_and_advance(self, ctx, a, reference):
        mean, logvar = self.output(ctx, a)
        new_ctx = Context(shift_history(ctx.h, mean, a, self.L, self.d))
        if not self.probabilistic:
            return F.mse_loss(mean, reference), new_ctx
        residual = mean[..., :4] - reference[..., :4]
        nll = 0.5 * (residual.square() * (-logvar[..., :4]).exp() + logvar[..., :4])
        if self.task == "pusht":
            # von Mises around the mean direction. log I0 is stable for large concentration.
            kappa = (-logvar[..., 4:5]).exp()
            similarity = (mean[..., 4:] * reference[..., 4:]).sum(-1, keepdim=True)
            circular_nll = kappa * (1 - similarity) + torch.special.i0e(kappa).log()
            nll = torch.cat((nll, circular_nll), -1)
        return nll.mean(), new_ctx


class LinearToy(Predictor):
    def __init__(self, task, L):
        super().__init__(task, L)
        self.register_buffer("coef", torch.zeros(7, 4))

    def next_obs(self, ctx, a):
        x = self.current(ctx.h)
        design = torch.cat((x, a, torch.ones_like(a[..., :1])), -1)
        return x + design @ self.coef, None


class Reference(Predictor):
    def __init__(self, ds, name, L):
        super().__init__(ds.task, L)
        self.norm, self.name = ds.norm, name
        self.evaluation_only = True

    def next_obs(self, ctx, a):
        x = self.current(ctx.h)
        if self.name == "persistence":
            return x, None
        raw = self.norm.decode_obs(x)
        if self.name == "exact":
            velocity = 0.94 * raw[..., 2:] + 0.1 * self.norm.decode_action(a)
            pred = torch.cat((raw[..., :2] + 0.1 * velocity, velocity), -1)
        elif self.task != "pusht":
            pred = torch.cat((raw[..., :2] + 0.1 * raw[..., 2:], raw[..., 2:]), -1)
        else:
            if self.L < 2:
                raise ValueError("constant velocity Push-T needs two poses")
            prev = self.norm.decode_obs(ctx.h[..., (self.L - 2) * self.d : (self.L - 1) * self.d])
            da = raw[..., 4:] - prev[..., 4:]
            pred = torch.cat(
                (2 * raw[..., :4] - prev[..., :4], raw[..., 4:] + torch.atan2(da.sin(), da.cos())),
                -1,
            )
        return self.norm.obs(pred), None


def rollout(model, ctx, actions):
    """actions is normalized and shaped [batch, time, 2], with no teacher forcing."""
    trajectory = []
    for command in actions.unbind(-2):
        ctx = model.advance(ctx, command)
        trajectory.append(ctx)
    return trajectory


def forecast(ds, model, history, commands, images=None):
    """Return trajectories after each supplied native command, preserving batch dimensions."""
    with torch.no_grad():
        h = tensor(history, model.origin)
        a = tensor(commands, model.origin)
        single = a.ndim == 2
        if single:
            a, h = a[None], h.reshape(1, -1)
            images = None if images is None else np.asarray(images)[None]
        elif h.ndim == 1:
            h = h.expand(len(a), -1)
            images = None if images is None else np.repeat(np.asarray(images)[None], len(a), axis=0)
        traj = rollout(model, model.start(h, images), ds.norm.action(a))
        hs = torch.stack([c.h for c in traj], 1)
        obs = model.current(hs)
        result = {"history": hs, "obs": obs, "native": ds.norm.decode_obs(obs)}
        if traj[-1].z is not None:
            result["latent"] = torch.stack([c.z[:, -1] for c in traj], 1)
        return {k: (v[0] if single else v).cpu().numpy() for k, v in result.items()}
