"""Independent geometry and differentiation checks for the five-coordinate visual endpoint."""

import numpy as np
import torch

from rechunk.single_trajectory.ivp_observable import (
    ANGLE_LEVER_PX,
    image_moments,
    native_moments,
    observable_margins,
    project_observable,
    visible_moments,
)


def test_gaussian_axis_chart_matches_rigid_rotation_and_marks_its_domain():
    # A sampled anisotropic Gaussian has centroid m and covariance R diag(s^2) R^T.
    pusher = torch.tensor([71.0, 130.0], dtype=torch.float64)
    coords = (torch.arange(224, dtype=torch.float64) + 0.5) * 512 / 224 - 0.5
    y, x = torch.meshgrid(coords, coords, indexing="ij")
    dx, dy = x - 231.25, y - 247.5

    def moments(phi):
        u, v = phi.cos() * dx + phi.sin() * dy, -phi.sin() * dx + phi.cos() * dy
        density = torch.exp(-0.5 * ((u / 21) ** 2 + (v / 11) ** 2))
        return visible_moments(density, pusher)

    base_angle = torch.tensor(1.48, dtype=torch.float64)
    ref = moments(base_angle)
    angle = base_angle + 0.22  # crosses the global covariance-axis cut at pi/2
    raw = moments(angle)
    yhat, dyhat = torch.func.jvp(
        lambda a: project_observable(moments(a), ref),
        (angle,),
        (torch.ones_like(angle),),
    )
    torch.testing.assert_close(
        yhat, pusher.new_tensor([71, 130, 231.25, 247.5, 0.22 * ANGLE_LEVER_PX])
    )
    torch.testing.assert_close(
        dyhat, pusher.new_tensor([0.0, 0.0, 0.0, 0.0, ANGLE_LEVER_PX])
    )
    assert observable_margins(raw, ref).min() > 0
    assert observable_margins(moments(base_angle + 0.8), ref)[2] < 0
    assert (
        observable_margins(visible_moments(torch.zeros_like(x), pusher), ref).min() < 0
    )


def test_native_renderer_and_independently_drawn_image_agree_on_t_motion():
    # Compute pixel membership using the original two rectangles at each pixel center.
    # This independent hard renderer and the differentiable soft geometry must agree
    # on local axis rotation and translation, away from pusher occlusion and walls.
    coords = (np.arange(224) + 0.5) * 512 / 224 - 0.5
    y, x = np.meshgrid(coords, coords, indexing="ij")
    p = torch.tensor([32.0, 40.0, 225.0, 245.0, 0.32], dtype=torch.float64)

    def draw(q):
        _, _, cx, cy, theta = q.numpy()
        c, s = np.cos(theta), np.sin(theta)
        u, v = c * (x - cx) + s * (y - cy), -s * (x - cx) + c * (y - cy)
        fg = ((abs(u) <= 60) & (v >= 0) & (v <= 30)) | (
            (abs(u) <= 15) & (v >= 30) & (v <= 120)
        )
        img = np.where(fg[..., None], [143.0, 163.0, 184.0], [255.0, 255.0, 255.0])
        return image_moments(torch.from_numpy(img).permute(2, 0, 1) / 255, q[:2])

    ref_native, ref_image = native_moments(p), draw(p)
    q = p + p.new_tensor([0.0, 0.0, 4.0, -7.0, 0.16])
    real = project_observable(draw(q), ref_image)
    soft = project_observable(native_moments(q), ref_native)
    assert (real[2:4] - soft[2:4]).norm() < 2
    assert abs(real[-1] / ANGLE_LEVER_PX - 0.16) < 0.035
    assert abs(soft[-1] / ANGLE_LEVER_PX - 0.16) < 0.005
    # The unoccluded visible T translates with its physical origin.
    direction = p.new_tensor([0.0, 0.0, 1.0, -0.3, 0.0])
    _, tangent = torch.func.jvp(
        lambda a: project_observable(native_moments(a), ref_native), (p,), (direction,)
    )
    np.testing.assert_allclose(tangent[:4], [0, 0, 1, -0.3], atol=0.02)


def test_image_derivative_agrees_with_a_nontrivial_central_difference():
    # Perturb colour on one side of the block. The test uses float RGB all the way
    # through the five-coordinate map, independent of the DINO checkpoint.
    y, x = torch.meshgrid(torch.arange(224), torch.arange(224), indexing="ij")
    pusher = torch.tensor([400.0, 400.0], dtype=torch.float64)
    fg = ((x - 110).abs() < 27) & ((y - 110).abs() < 7) | ((x - 110).abs() < 6) & (
        y >= 110
    ) & (y < 155)
    rgb = torch.where(
        fg[None],
        pusher.new_tensor([0.58, 0.65, 0.76])[:, None, None],
        torch.ones(3, 1, 1, dtype=torch.float64),
    )
    change = (fg & (x > 115))[None] * pusher.new_tensor([0.19, 0.08, 0.04])[
        :, None, None
    ]
    ref = image_moments(rgb, pusher)
    fn = lambda a: project_observable(image_moments(rgb + a * change, pusher), ref)
    t = pusher.new_tensor(0.3)
    _, tangent = torch.func.jvp(fn, (t,), (torch.ones_like(t),))
    eps = 1e-4
    fd = (fn(t + eps) - fn(t - eps)) / (2 * eps)
    assert tangent.norm() > 0.1
    torch.testing.assert_close(fd, tangent, rtol=2e-6, atol=2e-8)
