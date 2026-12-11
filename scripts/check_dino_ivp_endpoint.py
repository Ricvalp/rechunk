"""Cross-check the DINO corrective map against saved publisher rollouts and finite differences."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from rechunk.artifacts import file_hash
from rechunk.single_trajectory.dino_endpoint import DinoEndpoint, convert_absolute
from rechunk.single_trajectory.ivp_observable import project_observable


def check(root, device):
    anchor, k, b = 10, 5, 10
    official = root / "input/episodes/episode_006.npz"
    saved = root / "results/episode_006.npz"
    receipt = json.loads((root / "results/metrics.json").read_text())
    case = next(row for row in receipt["episodes"] if row["episode"] == 6)
    if (
        file_hash(official) != case["source_sha256"]
        or file_hash(saved) != case["result_sha256"]
    ):
        raise ValueError(
            "Saved DINO-WM forecast or publisher recording differs from evaluation receipt"
        )
    with np.load(official, allow_pickle=False) as record:
        adapter = DinoEndpoint(root, record, anchor, device)
        tick = anchor + k + b
        cmds = torch.as_tensor(
            record["actions_abs"][anchor:tick], device=device, dtype=torch.float64
        )
        rel = torch.as_tensor(
            record["actions_rel"][anchor:tick], device=device, dtype=torch.float64
        )
        truth = torch.as_tensor(
            record["states"][tick, :2], device=device, dtype=torch.float64
        )
    with np.load(saved, allow_pickle=False) as z:
        j = np.flatnonzero(z["ticks"] == tick).item()
        original_frame = torch.as_tensor(z["prediction"][j], device=device).permute(
            2, 0, 1
        )

    prefix, correction = cmds[:k], cmds[k:]
    with torch.no_grad():
        relative, pusher = convert_absolute(cmds, adapter.position, adapter.velocity)
        torch.testing.assert_close(relative, rel, rtol=0, atol=1e-4)
        torch.testing.assert_close(pusher, truth, rtol=0, atol=1e-4)
        _, rgb = adapter.predict(prefix, correction)
        # Includes float32 vs float64 rollout/decoder and original 8-bit rounding.
        channel_diff = (rgb * 255 - original_frame).abs()
        if channel_diff.max() > 2:
            raise ValueError(
                "Decoded nominal image differs from the original author-code rollout"
            )
        ref = adapter.features(prefix, correction)
    result = {
        "publisher_episode": 6,
        "anchor_tick": anchor,
        "K": k,
        "B": b,
        "input_sha256": case["source_sha256"],
        "nominal_release_forecast_sha256": case["result_sha256"],
        **adapter.metadata,
        "max_relative_control_difference_px": float((relative - rel).abs().max()),
        "terminal_analytic_pusher_error_px": float(
            torch.linalg.vector_norm(pusher - truth)
        ),
        "saved_uint8_forecast_max_difference_in_255": float(channel_diff.max()),
        "saved_uint8_forecast_mean_difference_in_255": float(channel_diff.mean()),
        "directions": {},
    }

    # At B=10 the three-frame DINO carry at q+B contains q, q+5 and q+10.
    # Its visual token frame at q depends on the prefix but none of the B
    # corrective commands: their first group is issued from q. A nonzero
    # prefix derivative in this subspace certifies a locally incompatible
    # full-history equality, even if the terminal projected IVP solves.
    def oldest_visual(p, u):
        _, carry = adapter.latent_window(p, u)
        observation, _ = adapter.wm.separate_emb(carry[:, :1])
        return observation["visual"].flatten()

    shift = prefix.new_tensor((3.0, 0.0)).expand_as(prefix)
    test_edit = torch.arange(
        correction.numel(), device=device, dtype=correction.dtype
    ).reshape_as(correction)
    test_edit = test_edit / test_edit.norm()
    initial, ds = torch.func.jvp(
        lambda p: oldest_visual(p, correction), (prefix,), (shift,)
    )
    _, du = torch.func.jvp(
        lambda u: oldest_visual(prefix, u), (correction,), (test_edit,)
    )
    with torch.no_grad():
        edited = oldest_visual(prefix, correction + 5.0 * test_edit)
        changed_prefix = oldest_visual(prefix + shift, correction)
    if ds.norm() < 1e-8 or du.abs().max() != 0 or not torch.equal(initial, edited):
        raise ValueError("Unexpected dependence of the carried q visual frame")
    result["full_latent_history"] = {
        "carry_native_ticks": [anchor + k, anchor + k + 5, tick],
        "inspected_frame": anchor + k,
        "visual_feature_coordinates": initial.numel(),
        "prefix_direction_native_px_per_command": [3.0, 0.0],
        "carried_q_prefix_derivative_rms": float(ds.square().mean().sqrt()),
        "carried_q_prefix_derivative_l2": float(ds.norm()),
        "carried_q_expert_vs_applied_prefix_rms": float(
            (changed_prefix - initial).square().mean().sqrt()
        ),
        "carried_q_unit_correction_derivative_max": float(du.abs().max()),
        "carried_q_unchanged_under_finite_correction_edit": bool(
            torch.equal(initial, edited)
        ),
        "scope": "At this K, B and source point the carried q visual frame has zero action Jacobian columns for every correction by causality. Its nonzero prefix response cannot be canceled under full latent-history equality.",
    }
    # Two independent action-space directions; nonzero prefix + recovery perturbations.
    generator = torch.Generator(device="cpu").manual_seed(613)
    for name in ("prefix", "recovery"):
        if name == "prefix":
            x = prefix

            def function(z):
                return project_observable(adapter.features(z, correction), ref)
        else:
            x = correction

            def function(z):
                return project_observable(adapter.features(prefix, z), ref)

        direction = torch.randn(x.shape, generator=generator, dtype=x.dtype).to(device)
        direction = direction / direction.norm()
        _, forward = torch.func.jvp(function, (x,), (direction,))
        jacobian = torch.func.jacrev(function)(x).reshape(5, -1)
        reverse = jacobian @ direction.flatten()
        torch.testing.assert_close(reverse, forward, rtol=1e-7, atol=1e-7)
        differences = []
        with torch.no_grad():
            for eps in (0.05, 0.01, 0.002):
                centered = (
                    function(x + eps * direction) - function(x - eps * direction)
                ) / (2 * eps)
                differences.append(
                    {
                        "epsilon_px": eps,
                        "central": centered.tolist(),
                        "abs_error_native_observable_per_px": (centered - forward)
                        .abs()
                        .tolist(),
                        "relative_l2": float(
                            (centered - forward).norm() / forward.norm()
                        ),
                    }
                )
        # The released rectifier network is piecewise differentiable. At the smallest
        # step the independent centered estimate should approximate its local tangent.
        if differences[-1]["relative_l2"] > 0.03 or forward[2:].norm() < 1e-6:
            raise ValueError(
                f"{name}: small-step finite-difference or nonzero-block check failed: {differences}"
            )
        result["directions"][name] = {
            "unit_direction": direction.tolist(),
            "jvp": forward.tolist(),
            "reverse": reverse.tolist(),
            "spectrum": torch.linalg.svdvals(jacobian).tolist(),
            "finite_differences": differences,
        }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path, default=Path("artifacts/single_trajectory/dino_pretrained")
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    result = check(args.root, args.device)
    serialized = json.dumps(result, indent=2, allow_nan=False)
    if args.output:
        args.output.parent.mkdir(exist_ok=True, parents=True)
        args.output.write_text(serialized + "\n")
    print(serialized)
