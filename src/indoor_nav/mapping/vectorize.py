"""Lightweight doorway/opening detection and topological skeleton graph extraction."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.ndimage import distance_transform_edt, label


def extract_door_candidates(
    wall_mask: np.ndarray,
    resolution_m_per_px: float = 0.05,
    min_gap_m: float = 0.65,
    max_gap_m: float = 1.85,
) -> list[dict[str, Any]]:
    """Detect probable horizontal/vertical doorway gaps between wall segments."""
    h, w = wall_mask.shape
    min_px = max(3, int(round(min_gap_m / resolution_m_per_px)))
    max_px = max(min_px + 2, int(round(max_gap_m / resolution_m_per_px)))
    doors: list[dict[str, Any]] = []

    # Scan horizontal slices for short non-wall gaps bounded by wall pixels on both sides.
    step = max(2, min_px // 3)
    for r in range(step, h - step, step):
        row = wall_mask[r]
        wall_idx = np.flatnonzero(row)
        for a, b in zip(wall_idx[:-1], wall_idx[1:]):
            gap = int(b - a - 1)
            if min_px <= gap <= max_px:
                c_mid = 0.5 * (a + b)
                doors.append({"row": r, "col": c_mid, "width_m": gap * resolution_m_per_px, "orientation": "horizontal", "confidence": 0.6})

    # Scan vertical slices
    for c in range(step, w - step, step):
        col = wall_mask[:, c]
        wall_idx = np.flatnonzero(col)
        for a, b in zip(wall_idx[:-1], wall_idx[1:]):
            gap = int(b - a - 1)
            if min_px <= gap <= max_px:
                r_mid = 0.5 * (a + b)
                doors.append({"row": r_mid, "col": c, "width_m": gap * resolution_m_per_px, "orientation": "vertical", "confidence": 0.6})

    return doors


def extract_topological_nodes(
    free_mask: np.ndarray,
    resolution_m_per_px: float = 0.05,
    grid_stride_m: float = 1.5,
) -> dict[str, Any]:
    """Extract a coarse traversable topological graph from the occupancy free mask."""
    stride_px = max(4, int(round(grid_stride_m / resolution_m_per_px)))
    dist = distance_transform_edt(free_mask) * resolution_m_per_px
    labeled, _ = label(free_mask)

    nodes: list[dict[str, Any]] = []
    node_lookup: dict[tuple[int, int], int] = {}
    h, w = free_mask.shape
    for r in range(stride_px // 2, h, stride_px):
        for c in range(stride_px // 2, w, stride_px):
            if free_mask[r, c]:
                nid = len(nodes)
                node_lookup[(r, c)] = nid
                nodes.append(
                    {
                        "id": nid,
                        "row": int(r),
                        "col": int(c),
                        "clearance_m": round(float(dist[r, c]), 3),
                        "region_id": int(labeled[r, c]),
                        "confidence": round(float(min(1.0, 0.5 + dist[r, c] / 2.0)), 3),
                    }
                )

    edges: list[dict[str, Any]] = []
    for (r, c), nid in node_lookup.items():
        for dr, dc in ((stride_px, 0), (0, stride_px)):
            nb = (r + dr, c + dc)
            if nb in node_lookup:
                nb_id = node_lookup[nb]
                if nodes[nid]["region_id"] == nodes[nb_id]["region_id"]:
                    edges.append(
                        {
                            "from": nid,
                            "to": nb_id,
                            "weight_m": round(float(stride_px * resolution_m_per_px), 3),
                            "confidence": 0.85,
                        }
                    )

    return {"nodes": nodes, "edges": edges}
