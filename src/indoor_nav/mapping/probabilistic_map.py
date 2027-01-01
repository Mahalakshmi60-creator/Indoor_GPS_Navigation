"""Probabilistic occupancy grid map with world-to-grid transforms and uncertainty layers."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class ProbabilisticMap:
    """2D probabilistic occupancy map storing free, occupied, and unknown probabilities.

    Row index 0 corresponds to the top of the source image; world ``+y`` points upward
    (north/up) so row indices are flipped cleanly during world<->grid conversion.
    """

    p_free: np.ndarray          # (H, W) float32 in [0, 1]
    p_occ: np.ndarray           # (H, W) float32 in [0, 1]
    p_unknown: np.ndarray       # (H, W) float32 in [0, 1]
    resolution_m_per_px: float = 0.05
    origin_x_m: float = 0.0
    origin_y_m: float = 0.0
    rotation_rad: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.p_free.shape != self.p_occ.shape or self.p_free.shape != self.p_unknown.shape:
            raise ValueError("p_free, p_occ, and p_unknown must share the same (H, W) shape.")
        total = np.maximum(self.p_free + self.p_occ + self.p_unknown, 1e-8)
        self.p_free = (self.p_free / total).astype(np.float32)
        self.p_occ = (self.p_occ / total).astype(np.float32)
        self.p_unknown = (self.p_unknown / total).astype(np.float32)

    @property
    def height(self) -> int:
        return int(self.p_free.shape[0])

    @property
    def width(self) -> int:
        return int(self.p_free.shape[1])

    @property
    def extent_m(self) -> tuple[float, float, float, float]:
        """Return (xmin, xmax, ymin, ymax) in metres for Matplotlib imshow(origin='lower')."""
        return (
            self.origin_x_m,
            self.origin_x_m + self.width * self.resolution_m_per_px,
            self.origin_y_m,
            self.origin_y_m + self.height * self.resolution_m_per_px,
        )

    def world_to_grid(self, xy: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Convert (N, 2) world coordinates in metres into (row, col, in_bounds_mask)."""
        pts = np.asarray(xy, dtype=float).reshape(-1, 2)
        dx = pts[:, 0] - self.origin_x_m
        dy = pts[:, 1] - self.origin_y_m
        c_rot, s_rot = np.cos(-self.rotation_rad), np.sin(-self.rotation_rad)
        lx = c_rot * dx - s_rot * dy
        ly = s_rot * dx + c_rot * dy

        col = np.floor(lx / self.resolution_m_per_px).astype(int)
        row_from_bottom = np.floor(ly / self.resolution_m_per_px).astype(int)
        row = (self.height - 1) - row_from_bottom
        in_bounds = (row >= 0) & (row < self.height) & (col >= 0) & (col < self.width)
        return row, col, in_bounds

    def grid_to_world(self, row: np.ndarray | int, col: np.ndarray | int) -> np.ndarray:
        """Convert grid (row, col) indices into world (x_m, y_m) cell centers."""
        r = np.asarray(row, dtype=float)
        c = np.asarray(col, dtype=float)
        lx = (c + 0.5) * self.resolution_m_per_px
        ly = ((self.height - 1) - r + 0.5) * self.resolution_m_per_px
        c_rot, s_rot = np.cos(self.rotation_rad), np.sin(self.rotation_rad)
        wx = self.origin_x_m + c_rot * lx - s_rot * ly
        wy = self.origin_y_m + s_rot * lx + c_rot * ly
        return np.stack([wx, wy], axis=-1)

    def query_world(self, xy: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Query (p_free, p_occ, p_unknown, in_bounds) at world coordinates (N, 2)."""
        row, col, in_bounds = self.world_to_grid(xy)
        n = len(row)
        pf = np.zeros(n, dtype=float)
        po = np.zeros(n, dtype=float)
        pu = np.ones(n, dtype=float)
        if np.any(in_bounds):
            ri = row[in_bounds]
            ci = col[in_bounds]
            pf[in_bounds] = self.p_free[ri, ci]
            po[in_bounds] = self.p_occ[ri, ci]
            pu[in_bounds] = self.p_unknown[ri, ci]
        return pf, po, pu, in_bounds

    def to_rgb(self) -> np.ndarray:
        """Render an RGB image (origin='lower' orientation) showing free/occupied/unknown."""
        # White = free, dark charcoal = wall, amber/gray = uncertain
        rgb = np.zeros((self.height, self.width, 3), dtype=np.float32)
        rgb[..., 0] = self.p_free * 0.96 + self.p_occ * 0.12 + self.p_unknown * 0.72
        rgb[..., 1] = self.p_free * 0.97 + self.p_occ * 0.14 + self.p_unknown * 0.68
        rgb[..., 2] = self.p_free * 0.98 + self.p_occ * 0.18 + self.p_unknown * 0.56
        # Flip vertically so row 0 (top of plan) appears at top when plotted with origin='lower'
        return np.clip(rgb[::-1], 0.0, 1.0)

    def apply_door_opening(self, row: int, col: int, radius_px: int = 8, traversable_prob: float = 0.88) -> None:
        """Mark a confirmed doorway region as traversable while preserving mild uncertainty."""
        r0, r1 = max(0, row - radius_px), min(self.height, row + radius_px + 1)
        c0, c1 = max(0, col - radius_px), min(self.width, col + radius_px + 1)
        self.p_free[r0:r1, c0:c1] = traversable_prob
        self.p_occ[r0:r1, c0:c1] = 0.04
        self.p_unknown[r0:r1, c0:c1] = 1.0 - traversable_prob - 0.04


def create_synthetic_corridor_map(
    width_m: float = 18.0,
    height_m: float = 14.0,
    resolution_m_per_px: float = 0.10,
    uncertain_wall_zone: bool = True,
) -> ProbabilisticMap:
    """Create a synthetic rectangular corridor occupancy map for software tests and demos."""
    w = int(round(width_m / resolution_m_per_px))
    h = int(round(height_m / resolution_m_per_px))

    p_free = np.full((h, w), 0.92, dtype=np.float32)
    p_occ = np.full((h, w), 0.03, dtype=np.float32)
    p_unk = np.full((h, w), 0.05, dtype=np.float32)

    def _draw_wall_world(x0: float, y0: float, x1: float, y1: float, occ: float = 0.92, unk: float = 0.05) -> None:
        c0 = max(0, int(round(x0 / resolution_m_per_px)))
        c1 = min(w, int(round(x1 / resolution_m_per_px)))
        r0 = max(0, h - int(round(y1 / resolution_m_per_px)))
        r1 = min(h, h - int(round(y0 / resolution_m_per_px)))
        p_occ[r0:r1, c0:c1] = occ
        p_unk[r0:r1, c0:c1] = unk
        p_free[r0:r1, c0:c1] = max(0.0, 1.0 - occ - unk)

    # Outer walls
    _draw_wall_world(0.0, 0.0, width_m, 0.4)
    _draw_wall_world(0.0, height_m - 0.4, width_m, height_m)
    _draw_wall_world(0.0, 0.0, 0.4, height_m)
    _draw_wall_world(width_m - 0.4, 0.0, width_m, height_m)

    # Central island creating a clear indoor rectangular corridor loop around [2..14] x [2..10]
    _draw_wall_world(4.0, 4.0, 12.0, 8.0, occ=0.90, unk=0.06)

    # Optional doorway notch in the central island & an uncertain wall patch
    if uncertain_wall_zone:
        _draw_wall_world(12.0, 5.2, 12.4, 6.8, occ=0.35, unk=0.50)

    pmap = ProbabilisticMap(
        p_free=p_free,
        p_occ=p_occ,
        p_unknown=p_unk,
        resolution_m_per_px=resolution_m_per_px,
        origin_x_m=0.0,
        origin_y_m=0.0,
        metadata={
            "is_synthetic_demo": True,
            "scale_calibrated": True,
            "description": "Synthetic corridor loop map for software validation only.",
        },
    )
    return pmap
