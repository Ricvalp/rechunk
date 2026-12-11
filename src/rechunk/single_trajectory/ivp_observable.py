"""Differentiable, image-space Push-T observables for the exploratory continuation.

The pose model supplies soft occupancy from known geometry. The visual model
supplies soft occupancy from the renderer's RGB palette. Both use the same
visible-area moments, coordinate system, and final local angle chart.
"""

import torch

IMAGE_SIZE = 224
ARENA_SIZE = 512
ANGLE_LEVER_PX = 40.0
MIN_AREA_PX2 = 128.0
MIN_AXIS_GAP_PX2 = 1.0

# These are the published Push-T debug renderer's block outline and fill,
# followed by the background, wall, goal, and pusher outline and fill.
T_COLOURS = ((119, 136, 153), (143, 163, 184))
OTHER_COLOURS = (
    (255, 255, 255),
    (211, 211, 211),
    (144, 238, 144),
    (65, 105, 225),
    (78, 126, 255),
)


def _grid(like):
    coord = torch.arange(IMAGE_SIZE, dtype=like.dtype, device=like.device)
    coord = (coord + 0.5) * (ARENA_SIZE / IMAGE_SIZE) - 0.5
    return coord[None, :], coord[:, None]


def visible_moments(weight, pusher_xy):
    """Return pusher XY, centroid XY, axis double-angle vector and visible area."""
    x, y = _grid(weight)
    mass = weight.sum()
    density = weight / mass.clamp_min(1e-12)
    cx, cy = (density * x).sum(), (density * y).sum()
    dx, dy = x - cx, y - cy
    gap_x = (density * (dx.square() - dy.square())).sum()
    gap_y = (density * (2 * dx * dy)).sum()
    area = mass * (ARENA_SIZE / IMAGE_SIZE) ** 2
    return torch.cat((pusher_xy, torch.stack((cx, cy, gap_x, gap_y, area))))


def image_moments(rgb, pusher_xy):
    """Measure a float CHW forecast using smooth per-pixel colour memberships."""
    if rgb.shape != (3, IMAGE_SIZE, IMAGE_SIZE) or pusher_xy.shape != (2,):
        raise ValueError("Expected a 3×224×224 continuous RGB image and one pusher XY")
    pixel = (255 * rgb).permute(1, 2, 0)
    palette = pixel.new_tensor(T_COLOURS + OTHER_COLOURS)
    distance2 = (pixel[:, :, None, :] - palette).square().sum(dim=-1)
    # RGB standard deviation 12 levels. A uniform outlier component with the
    # likelihood at 48 levels prevents distant decoder colours acquiring a class.
    likelihood = (-distance2 / (2 * 12.0**2)).exp()
    probability = likelihood[..., :2].sum(-1) / (
        likelihood.sum(-1) + 0.00033546262790251185
    )
    return visible_moments(probability, pusher_xy)


def _smooth_abs(value):
    return (value.square() + 0.25**2).sqrt()


def _smooth_min(a, b):
    return 0.5 * (a + b - _smooth_abs(a - b))


def native_moments(pose):
    """Soft visible T at a native pose [pusher XY, block body origin XY, theta]."""
    if pose.shape != (5,):
        raise ValueError("Expected one native five-coordinate pose")
    x, y = _grid(pose)
    dx, dy = x - pose[2], y - pose[3]
    c, s = pose[4].cos(), pose[4].sin()
    u, v = c * dx + s * dy, -s * dx + c * dy
    # Two overlapping source rectangles, union dilated by the 2 px outline.
    bar = _smooth_min(60 - _smooth_abs(u), 15 - _smooth_abs(v - 15))
    stem = _smooth_min(15 - _smooth_abs(u), 52.5 - _smooth_abs(v - 67.5))
    union = -_smooth_min(-bar, -stem)
    block = torch.sigmoid((union + 2.0) / 0.85)
    pusher_distance = ((x - pose[0]).square() + (y - pose[1]).square() + 1e-8).sqrt()
    visible = block * torch.sigmoid((pusher_distance - 15) / 0.85)
    return visible_moments(visible, pose[:2])


def _axis_products(raw, reference):
    axis = raw[4:6]
    base = reference[4:6]
    return base[0] * axis[1] - base[1] * axis[0], base @ axis


def project_observable(raw, reference):
    """Five endpoint coordinates in px, with angle measured relative to this model's expert.

    The covariance major axis is an unoriented line. The factor of 1/2
    converts from the double angle. The admissibility chart stays within
    45 degrees of the expert axis, avoiding the wrap and the antipodal branch.
    """
    cross, dot = _axis_products(raw, reference)
    relative_angle = 0.5 * torch.atan2(cross, dot)
    return torch.cat((raw[:4], (ANGLE_LEVER_PX * relative_angle).reshape(1)))


def observable_margins(raw, reference):
    """Positive margins for visible area, covariance eigenvalue gap, and angle chart."""
    _, dot = _axis_products(raw, reference)
    base = reference[4:6].norm()
    axis = raw[4:6].norm()
    return torch.stack(
        (
            torch.minimum(raw[6], reference[6]) - MIN_AREA_PX2,
            torch.minimum(base, axis) - MIN_AXIS_GAP_PX2,
            dot / (base * axis).clamp_min(1e-12) - 1e-12,
        )
    )
