"""Joint temporal U-Net and conditional flow / DDIM sampling in normalized actions."""

import math

import torch
from torch import nn
from torch.nn import functional as F


class Block(nn.Module):
    """Two temporal convolutions with a history- and time-conditioned affine map."""

    def __init__(self, n_in, n_out, n_cond):
        super().__init__()
        groups = math.gcd(8, n_out)
        self.first = nn.Sequential(
            nn.Conv1d(n_in, n_out, 3, padding=1), nn.GroupNorm(groups, n_out)
        )
        self.affine = nn.Linear(n_cond, 2 * n_out)
        self.second = nn.Sequential(
            nn.Conv1d(n_out, n_out, 3, padding=1), nn.GroupNorm(groups, n_out)
        )
        self.skip = nn.Conv1d(n_in, n_out, 1) if n_in != n_out else nn.Identity()

    def forward(self, x, cond):
        scale, bias = self.affine(cond).unsqueeze(-1).chunk(2, dim=1)
        h = F.silu(self.first(x) * (1 + scale) + bias)
        return F.silu(self.second(h) + self.skip(x))


class TemporalUNet(nn.Module):
    def __init__(self, history_dim, width, action_dim=2, *, revision=True):
        super().__init__()
        d = width
        self.revision = revision
        self.register_buffer("frequencies", torch.exp(torch.linspace(0, math.log(1000), 16)))
        self.condition = nn.Sequential(
            nn.Linear(history_dim + 32, 2 * d), nn.SiLU(), nn.Linear(2 * d, 2 * d)
        )
        self.high = Block(2 * action_dim + 1 if revision else action_dim, d, 2 * d)
        self.middle = Block(d, 2 * d, 2 * d)
        self.low = Block(2 * d, 4 * d, 2 * d)
        self.up_middle = Block(6 * d, 2 * d, 2 * d)
        self.up_high = Block(3 * d, d, 2 * d)
        self.out = nn.Conv1d(d, action_dim, 1)

    def forward(self, time, noisy, history, cache, mask):
        phase = time.reshape(-1, 1) * self.frequencies
        cond = self.condition(torch.cat((history, phase.sin(), phase.cos()), dim=1))
        inputs = torch.cat((noisy, cache, mask), dim=-1) if self.revision else noisy
        high = self.high(inputs.transpose(1, 2), cond)
        middle = self.middle(F.avg_pool1d(high, 2, ceil_mode=True), cond)
        low = self.low(F.avg_pool1d(middle, 2, ceil_mode=True), cond)
        mid = self.up_middle(
            torch.cat((F.interpolate(low, size=middle.shape[-1]), middle), dim=1), cond
        )
        high = self.up_high(torch.cat((F.interpolate(mid, size=high.shape[-1]), high), dim=1), cond)
        return self.out(high).transpose(1, 2)


def flow_source(noise, cache, mask, sigma):
    return torch.where(mask.bool(), cache + sigma * noise, noise)


def alpha_schedule(steps, device):
    # Improved DDPM cosine schedule. Index zero is the exactly clean endpoint.
    tau = torch.arange(steps + 1, device=device, dtype=torch.float64) / steps
    curve = torch.cos((tau + 0.008) * math.pi / (2 * 1.008)).square()
    beta = (1 - curve[1:] / curve[:-1]).clamp(max=0.999)
    return torch.cat((curve.new_ones(1), (1 - beta).cumprod(0))).float()


def policy_family(cfg):
    """The family determines the generative objective independently of the training dataset."""
    if "family" in cfg:
        family = cfg["family"]
    else:
        historical = {
            "W0": "fm",
            "F": "fm",
            "R": "fm",
            "F+C": "fm",
            "R+C": "fm",
            "R+E": "fm",
            "DP": "dp",
        }
        family = historical.get(cfg.get("method"))
    if family not in ("fm", "dp"):
        raise ValueError(f"unknown policy family: {family!r}")
    return family


def train_loss(net, cfg, histories, cache, mask, target, rng):
    batch = len(histories)
    device = target.device
    noise = torch.randn(target.shape, device=device, generator=rng)
    if policy_family(cfg) == "dp":
        steps = cfg["diffusion_steps"]
        t = torch.randint(1, steps + 1, (batch,), device=device, generator=rng)
        a = alpha_schedule(steps, device)[t, None, None]
        x = a.sqrt() * target + (1 - a).sqrt() * noise
        # Velocity parameterization of Gaussian denoising. It avoids division by
        # tiny signal-to-noise ratios in the few-step clean-sample estimate.
        velocity = a.sqrt() * noise - (1 - a).sqrt() * target
        return F.mse_loss(net(t.float() / steps, x, histories, cache, mask), velocity)
    t = torch.rand((batch,), device=device, generator=rng)
    source = flow_source(noise, cache, mask, cfg["sigma_c"]) if cfg.get("revision", True) else noise
    current = torch.lerp(source, target, t[:, None, None])
    return F.mse_loss(net(t, current, histories, cache, mask), target - source)


@torch.inference_mode()
def sample_normalized(net, cfg, history, cache, mask, noise, evaluations, *, trace=None):
    if isinstance(evaluations, bool) or int(evaluations) != evaluations or evaluations < 1:
        raise ValueError("a sampler needs a positive integer number of network evaluations")
    evaluations = int(evaluations)
    time = noise.new_empty(len(history))
    if policy_family(cfg) == "dp":
        steps = cfg["diffusion_steps"]
        if evaluations > steps:
            raise ValueError("DDIM evaluations exceed the number of training noise levels")
        a = alpha_schedule(steps, noise.device)
        times = [round(steps * i / evaluations) for i in range(evaluations, -1, -1)]
        x = noise
        if trace is not None:
            trace.append((1.0, x.detach().cpu().numpy().copy()))
        for t, prev in zip(times, times[1:]):
            v = net(time.fill_(t / steps), x, history, cache, mask)
            clean = a[t].sqrt() * x - (1 - a[t]).sqrt() * v
            eps = (1 - a[t]).sqrt() * x + a[t].sqrt() * v
            x = a[prev].sqrt() * clean + (1 - a[prev]).sqrt() * eps
            if trace is not None:
                trace.append((prev / steps, x.detach().cpu().numpy().copy()))
        return x
    x = flow_source(noise, cache, mask, cfg["sigma_c"]) if cfg.get("revision", True) else noise
    if trace is not None:
        trace.append((0.0, x.detach().cpu().numpy().copy()))
    for i in range(evaluations):
        x = x + net(time.fill_(i / evaluations), x, history, cache, mask) / evaluations
        if trace is not None:
            trace.append(((i + 1) / evaluations, x.detach().cpu().numpy().copy()))
    return x
