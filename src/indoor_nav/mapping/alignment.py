"""Manual scale calibration and orientation alignment for floor-plan maps."""

from __future__ import annotations

import numpy as np


def compute_scale_from_reference(
    point_a_px: tuple[float, float],
    point_b_px: tuple[float, float],
    known_distance_m: float,
) -> float:
    """Compute metres-per-pixel scale from two clicked pixels and a known measured distance."""
    if known_distance_m <= 0:
        raise ValueError("known_distance_m must be positive.")
    dist_px = float(np.linalg.norm(np.array(point_b_px, dtype=float) - np.array(point_a_px, dtype=float)))
    if dist_px < 1e-6:
        raise ValueError("Reference points must be distinct.")
    return float(known_distance_m / dist_px)


def compute_rotation_from_reference(
    point_a_px: tuple[float, float],
    point_b_px: tuple[float, float],
    target_heading_rad: float = 0.0,
) -> float:
    """Compute map rotation (rad) aligning pixel vector A->B with a known navigation heading."""
    dx = float(point_b_px[0] - point_a_px[0])
    # Flip image y axis to match navigation +y up frame
    dy = float(-(point_b_px[1] - point_a_px[1]))
    img_angle = float(np.arctan2(dy, dx))
    return float(target_heading_rad - img_angle)
