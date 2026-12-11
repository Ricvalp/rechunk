"""Frozen released DINO-WM endpoint from a measured Push-T observation history."""

import sys
from functools import lru_cache
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import yaml

from rechunk.artifacts import file_hash

# The upstream release uses Python-pickled modules. Verify the known archive members
# before deserializing. Give no user-supplied checkpoint an unverified pickle loader.
CHECKPOINTS = {
    "downloads/outputs/pusht/checkpoints/model_latest.pth": "e909f0cec958fc0b49a79f2e85730ae6b5f83dee61a224705f91883eb3bb74c5",
    "downloads/dinov2_vits14_pretrain.pth": "b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9",
    "downloads/outputs/pusht/hydra.yaml": "e4d7f21b85c778ab8b83c0bb83bc7625fdfb193a6a0619fef25f4a2afd7f8049",
}

# From the pinned publisher's datasets/pusht_dset.py.
ACTION_MEAN = (-0.0087, 0.0068)
ACTION_STD = (0.2019, 0.2002)
PROPRIO_MEAN = (236.6155, 264.5674, -2.93032027, 2.54307914)
PROPRIO_STD = (101.1202, 87.0112, 74.84556075, 74.14009094)

# Exact fixed-target, one-control-tick integration of the canonical kinematic pusher.
# Ten semi-implicit Euler updates with dt=.01, position gain 100, velocity gain 20.
_PD = np.linalg.matrix_power(np.array([[0.99, 0.008], [-1.0, 0.8]]), 10)


def convert_absolute(commands, position, velocity):
    """Return all native relative controls and the causally computed terminal pusher XY."""
    relative = []
    for target in commands.unbind():
        offset = target - position
        relative.append(offset)
        position = target - _PD[0, 0] * offset + _PD[0, 1] * velocity
        velocity = -_PD[1, 0] * offset + _PD[1, 1] * velocity
    return torch.stack(relative), position


@lru_cache(maxsize=1)
def _load_model(root, device):
    checkpoint, backbone_weights, cfg_path = (root / f for f in CHECKPOINTS)
    for name, digest in CHECKPOINTS.items():
        if file_hash(root / name) != digest:
            raise ValueError(f"Unexpected DINO-WM release artifact {name}")
    cfg = yaml.safe_load(cfg_path.read_text())
    # torch.load must resolve the qualified names embedded by the upstream author.
    for directory in (root / "upstream", root / "python_deps"):
        if str(directory) not in sys.path:
            sys.path.insert(0, str(directory))
    # Upstream models.dino replaces a global Hub validator at import time. It
    # plays no role in this local checkout; leave the caller's Hub state intact.
    with patch.object(
        torch.hub, "_validate_not_a_forked_repo", torch.hub._validate_not_a_forked_repo
    ):
        from models.dino import DinoV2Encoder
    from models.visual_world_model import VWorldModel

    backbone = torch.hub.load(
        str(root / "dinov2"), cfg["encoder"]["name"], source="local", pretrained=False
    )
    backbone.load_state_dict(
        torch.load(backbone_weights, map_location="cpu", weights_only=True)
    )
    with patch.object(torch.hub, "load", return_value=backbone):
        encoder = DinoV2Encoder(cfg["encoder"]["name"], cfg["encoder"]["feature_key"])
    parts = torch.load(checkpoint, map_location="cpu", weights_only=False)
    wm = VWorldModel(
        image_size=224,
        num_hist=3,
        num_pred=1,
        encoder=encoder,
        predictor=parts["predictor"],
        proprio_encoder=parts["proprio_encoder"],
        action_encoder=parts["action_encoder"],
        decoder=parts["decoder"],
        action_dim=cfg["action_emb_dim"],
        proprio_dim=cfg["proprio_emb_dim"],
        concat_dim=cfg["concat_dim"],
        num_proprio_repeat=cfg["num_proprio_repeat"],
        num_action_repeat=cfg["num_action_repeat"],
        train_encoder=False,
        train_predictor=False,
        train_decoder=False,
    ).to(device)
    if wm.decoder.quantize or (
        cfg["frameskip"],
        wm.num_hist,
        wm.concat_dim,
        wm.num_action_repeat,
    ) != (5, 3, 1, 1):
        raise ValueError("This adapter requires the released three-frame Push-T model")
    wm.requires_grad_(False)
    wm.eval()
    # Cache the observation encoder output in the publisher's float32 precision.
    # All operations downstream of the variable actions/prefix use float64.
    for module in (wm.predictor, wm.decoder, wm.proprio_encoder, wm.action_encoder):
        module.double()
    for attention, _ in wm.predictor.transformer.layers:
        # The upstream attention mask is a plain tensor; Module.to does not move it.
        attention.bias = attention.bias.to(device)
    return wm


class DinoEndpoint:
    """Replay five-command groups from an anchor; the terminal observable is differentiable.

    Only RGB/proprio at three measured frames and the ten preceding controls enter the
    cached history. The effective pusher is the known native controller; block geometry
    comes from the decoded visual forecast. No measured state after the anchor is used.
    """

    def __init__(self, root, episode, anchor, device):
        root = Path(root).resolve()
        self.device = torch.device(device)
        if anchor < 10 or anchor >= len(episode["rgb"]):
            raise ValueError("DINO-WM needs observations at t−10, t−5 and t")
        self.wm = wm = _load_model(root, str(self.device))
        ticks = np.array([anchor - 10, anchor - 5, anchor])
        frames = episode["rgb"][ticks]
        if frames.shape != (3, 224, 224, 3) or frames.dtype != np.uint8:
            raise ValueError("Expected three released 224x224 RGB observations")
        proprio = torch.as_tensor(
            episode["proprio_raw"][ticks], device=self.device, dtype=torch.float64
        )
        self.position = proprio[-1, :2].clone()
        self.velocity = proprio[-1, 2:].clone()
        self.action_mean = proprio.new_tensor(ACTION_MEAN)
        self.action_std = proprio.new_tensor(ACTION_STD)
        past_actions = torch.as_tensor(
            episode["actions_abs"][anchor - 10 : anchor],
            device=self.device,
            dtype=torch.float64,
        )
        relative, check = convert_absolute(past_actions, proprio[0, :2], proprio[0, 2:])
        if not torch.allclose(check, self.position, rtol=0, atol=1e-4):
            raise ValueError(
                "Recorded pusher and preceding absolute commands have inconsistent timing"
            )
        self.past_groups = self._normalize(relative)
        with torch.no_grad():
            # Here the 224x224 publisher crop/resize is identity before the encoder-specific resize.
            visual = (
                torch.as_tensor(frames, device=self.device)
                .permute(0, 3, 1, 2)
                .float()
                .div(255)
            )
            visual = wm.encoder_transform((visual - 0.5) / 0.5)
            patches = wm.encoder(visual)[None].double()
            norm_proprio = (
                proprio - proprio.new_tensor(PROPRIO_MEAN)
            ) / proprio.new_tensor(PROPRIO_STD)
            emb = wm.encode_proprio(norm_proprio[None])
            proprio_tokens = emb[:, :, None].expand(-1, -1, patches.shape[2], -1)
            self.obs_features = torch.cat((patches, proprio_tokens), dim=-1)
        self.metadata = {
            "checkpoint_sha256": next(iter(CHECKPOINTS.values())),
            "anchor": int(anchor),
            "control_hz": 10,
            "frameskip": 5,
            "encoder_dtype": "float32",
            "action_predictor_decoder_dtype": "float64",
            "pusher_source": "analytic native PD, shared by absolute-to-relative conversion and endpoint",
            "rgb_readout": "continuous decoder, (output+1)/2 clipped to [0,1] as in released forecast visualization; piecewise differentiable, no 8-bit rounding",
        }

    def _normalize(self, relative):
        return ((relative / 100 - self.action_mean) / self.action_std).reshape(
            1, -1, 10
        )

    def latent_window(self, prefix, recovery):
        """Return native pusher XY and the last three observation/action token frames.

        The final frame's outgoing action channels will be overwritten by the
        next issued group if the forecast continues. Its observation channels
        are the forecast at the rejoin clock.
        """
        for block in (prefix, recovery):
            if block.ndim != 2 or block.shape[1] != 2 or len(block) % 5:
                raise ValueError(
                    "DINO-WM native blocks must contain complete groups of five 2D actions"
                )
            if block.dtype != torch.float64 or block.device != self.position.device:
                raise ValueError(
                    "Expected float64 native commands on the adapter device"
                )
        if not len(recovery):
            raise ValueError("Expected at least one future correction group")
        commands = torch.cat((prefix, recovery))
        relative, pusher = convert_absolute(commands, self.position, self.velocity)
        grouped = torch.cat((self.past_groups, self._normalize(relative)), dim=1)
        # Match the author's latent rollout recurrence, reusing the fixed measured
        # features and replacing the action channels functionally (also supports JVP).
        embed = self.wm.encode_act(grouped)
        action = embed[:, :, None].expand(-1, -1, self.obs_features.shape[2], -1)
        window = torch.cat((self.obs_features, action[:, :3]), dim=-1)
        for t in range(3, grouped.shape[1]):
            z = self.wm.predict(window)[:, -1:]
            new = torch.cat(
                (z[..., : -self.wm.action_dim], action[:, t : t + 1]), dim=-1
            )
            window = torch.cat((window[:, 1:], new), dim=1)
        endpoint = self.wm.predict(window)[:, -1:]
        return pusher, torch.cat((window[:, 1:], endpoint), dim=1)

    def predict(self, prefix, recovery):
        """Return native pusher XY and decoded RGB [3,224,224] on the unit scale."""
        pusher, window = self.latent_window(prefix, recovery)
        pred, _ = self.wm.separate_emb(window[:, -1:])
        image, _ = self.wm.decoder(pred["visual"])
        return pusher, ((image[0] + 1) / 2).clamp(0, 1)

    def features(self, prefix, recovery):
        from .ivp_observable import image_moments

        pusher, image = self.predict(prefix, recovery)
        return image_moments(image, pusher)
