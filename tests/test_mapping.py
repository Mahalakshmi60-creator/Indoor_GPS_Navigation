"""Tests for perspective transform, classical segmentation, and probabilistic map coordinates."""

from __future__ import annotations

import numpy as np

from indoor_nav.mapping.alignment import compute_scale_from_reference
from indoor_nav.mapping.perspective import order_quad_corners, warp_perspective
from indoor_nav.mapping.probabilistic_map import ProbabilisticMap
from indoor_nav.mapping.segmentation import segment_floorplan


def test_perspective_warp_on_generated_quad() -> None:
    img = np.full((200, 240, 3), 255, dtype=np.uint8)
    img[50:150, 60:180] = 30
    corners = np.array([[180, 50], [60, 150], [60, 50], [180, 150]], dtype=np.float32)
    ordered = order_quad_corners(corners)
    assert np.allclose(ordered[0], [60, 50])
    assert np.allclose(ordered[2], [180, 150])

    rectified, h = warp_perspective(img, ordered, output_size=(120, 100))
    assert rectified.shape == (100, 120, 3)
    assert h.shape == (3, 3)
    assert np.mean(rectified) < 60.0


def test_segmentation_and_map_coordinate_roundtrip() -> None:
    img = np.full((120, 160), 250, dtype=np.uint8)
    img[20:30, 20:140] = 20  # thick dark wall
    img[80:90, 20:140] = 20
    seg = segment_floorplan(img, cfg={"min_wall_area_px": 20})

    sums = seg["p_free"] + seg["p_occ"] + seg["p_unknown"]
    assert np.allclose(sums, 1.0, atol=1e-5)
    assert seg["wall_mask"][25, 80]

    pmap = ProbabilisticMap(seg["p_free"], seg["p_occ"], seg["p_unknown"], resolution_m_per_px=0.1)
    world_pts = np.array([[3.25, 5.15], [10.05, 9.85]])
    r, c, ok = pmap.world_to_grid(world_pts)
    assert np.all(ok)
    back = pmap.grid_to_world(r, c)
    assert np.allclose(world_pts, back, atol=0.10)

    scale = compute_scale_from_reference((0.0, 0.0), (100.0, 0.0), 5.0)
    assert np.isclose(scale, 0.05)
