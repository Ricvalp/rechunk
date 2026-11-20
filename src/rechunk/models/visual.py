"""Native-rate LeWM and generic-pretrained DINO-feature JEPA adaptations."""

import math
import numpy as np

import torch
from torch import nn
from torch.nn import functional as F

from .dynamics import Context, Predictor, tower


DINO_ID = "facebook/dinov2-small"
DINO_REV = "ed25f3a31f01632728cabb09d1542f84ab7b0056"


def sigreg(emb, projections=128):
    """Sliced empirical characteristic-function distance. emb shape [batch,time,dim].

    Same Gaussian window, 17 trapezoidal knots and Epps-Pulley statistic as
    LeWM revision 8edfeb33. Random directions are shared over time.
    """
    directions = F.normalize(torch.randn(emb.shape[-1], projections, device=emb.device), dim=0)
    grid = torch.linspace(0.0, 3.0, 17, device=emb.device)
    phi = (-grid.square() / 2).exp()
    characteristic = (emb @ directions).unsqueeze(-1) * grid
    discrepancy = (characteristic.cos().mean(0) - phi).square() + characteristic.sin().mean(
        0
    ).square()
    return (2 * torch.trapezoid(discrepancy * phi, grid, dim=-1) * len(emb)).mean()


class PixelEncoder(nn.Module):
    def __init__(self, dim):
        super().__init__()
        # Spatial bottleneck preserves image-plane position.
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 5, 3, 1),
            nn.GroupNorm(4, 32),
            nn.SiLU(),
            nn.Conv2d(32, 48, 3, 2, 1),
            nn.GroupNorm(6, 48),
            nn.SiLU(),
            nn.Conv2d(48, 64, 3, 2, 1),
            nn.GroupNorm(8, 64),
            nn.SiLU(),
            nn.AdaptiveAvgPool2d(4),
            nn.Flatten(),
            nn.Linear(64 * 16, dim),
        )

    def forward(self, images):
        return self.features(images)


class FrozenFeatures(nn.Module):
    def __init__(self):
        super().__init__()
        from transformers import Dinov2Model

        self.vit = Dinov2Model.from_pretrained(DINO_ID, revision=DINO_REV, use_safetensors=True)
        self.vit.requires_grad_(False)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).reshape(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).reshape(1, 3, 1, 1))

    @torch.no_grad()
    def forward(self, images):
        self.vit.eval()
        x = F.interpolate(images, (224, 224), mode="bilinear", align_corners=False, antialias=True)
        patches = self.vit((x - self.mean) / self.std).last_hidden_state[:, 1:]
        side = math.isqrt(patches.shape[1])
        # Fixed 2x2 pooled patch grid, not an adaptive task-trained target projector.
        grid = patches.transpose(1, 2).reshape(len(x), -1, side, side)
        return F.adaptive_avg_pool2d(grid, 2).flatten(1)


class VisualPredictor(Predictor):
    def __init__(self, task, L, width, dim, family):
        super().__init__(task, L)
        if task != "pusht":
            raise ValueError("visual predictor requires original recorded Push-T RGB")
        self.family = family
        self.visual = True
        self.encoder = FrozenFeatures() if family == "dino" else PixelEncoder(dim)
        self.dim = 384 * 4 if family == "dino" else dim
        self.transition = tower(L * (self.dim + 2), width, self.dim)
        self.readout = tower(self.dim, width, self.d)

    def encode(self, images):
        if isinstance(images, np.ndarray) and not images.flags.writeable:
            images = images.copy()
        x = torch.as_tensor(images, device=self.origin.device)
        if x.dtype != torch.uint8 or x.shape[-1] != 3:
            raise ValueError("expected recorded uint8 RGB frames, channels last")
        batch, length = x.shape[:2]
        x = x.flatten(0, 1).permute(0, 3, 1, 2).float() / 255
        return self.encoder(x).reshape(batch, length, self.dim)

    def decode(self, latent):
        y = self.readout(latent)
        unit = F.normalize(y[..., 4:], dim=-1)
        fallback = torch.zeros_like(unit)
        fallback[..., 1] = 1
        return torch.cat(
            (y[..., :4], torch.where(y[..., 4:].norm(dim=-1, keepdim=True) > 1e-8, unit, fallback)),
            -1,
        )

    def start(self, h, images=None):
        if images is None:
            raise ValueError("initialize visual context from the original observed image history")
        z = self.encode(images)
        if z.shape[1] != self.L:
            raise ValueError("image history length mismatch")
        return Context(h, z)

    def predict_z(self, z, previous, action):
        inputs = torch.cat((z.flatten(1), previous, action), -1)
        return z[:, -1] + self.transition(inputs)

    def next_obs(self, ctx, a):
        zn = self.predict_z(ctx.z, ctx.h[..., self.d * self.L :], a)
        return self.decode(zn), torch.cat((ctx.z[:, 1:], zn[:, None]), 1)
