"""Uncertainty-aware probabilistic map constraint weighting for particle filtering."""

from __future__ import annotations

import numpy as np

from indoor_nav.mapping.probabilistic_map import ProbabilisticMap


class MapConstraintModel:
    """Computes softened log-likelihood weights from a probabilistic occupancy map.

    Key properties:
    - Confidently occupied wall cells receive a strong negative log-likelihood penalty.
    - Confidently free corridors and doors remain plausible (mild bonus or neutral).
    - Uncertain map cells soften penalties proportional to map confidence.
    - Out-of-bounds and unknown cells receive a controlled mild penalty rather than hard rejection.
    """

    def __init__(
        self,
        prob_map: ProbabilisticMap,
        wall_penalty_strength: float = 3.5,
        unknown_penalty_strength: float = 0.25,
        free_bonus_strength: float = 0.15,
        softening_confidence_floor: float = 0.15,
        check_line_of_sight: bool = True,
        los_samples_per_step: int = 8,
    ) -> None:
        self.prob_map = prob_map
        self.wall_penalty_strength = float(wall_penalty_strength)
        self.unknown_penalty_strength = float(unknown_penalty_strength)
        self.free_bonus_strength = float(free_bonus_strength)
        self.softening_confidence_floor = float(np.clip(softening_confidence_floor, 0.0, 1.0))
        self.check_line_of_sight = bool(check_line_of_sight)
        self.los_samples_per_step = max(2, int(los_samples_per_step))

    def score_positions(self, xy: np.ndarray) -> np.ndarray:
        """Return per-position log-likelihood adjustment for shape ``(N, 2)`` world coords."""
        pts = np.asarray(xy, dtype=float)
        p_free, p_occ, p_unk, in_bounds = self.prob_map.query_world(pts)

        # Confidence scales from 0 (fully uncertain/unknown) to 1 (fully certain).
        # Softening floor ensures even uncertain walls exert minimal non-zero influence
        # without ever causing hard particle extinction.
        map_conf = np.clip(1.0 - p_unk, self.softening_confidence_floor, 1.0)
        occ_term = -self.wall_penalty_strength * p_occ * map_conf
        unk_term = -self.unknown_penalty_strength * p_unk
        free_term = self.free_bonus_strength * p_free * (1.0 - p_unk)

        log_w = occ_term + unk_term + free_term
        # Out-of-bounds particles receive a mild boundary penalty (never -inf).
        oob_penalty = -(self.wall_penalty_strength * 0.5 + self.unknown_penalty_strength)
        log_w = np.where(in_bounds, log_w, oob_penalty)
        return log_w

    def score_transitions(self, prev_xy: np.ndarray, curr_xy: np.ndarray) -> np.ndarray:
        """Score particle transitions from ``prev_xy`` to ``curr_xy`` including wall crossings."""
        end_score = self.score_positions(curr_xy)
        if not self.check_line_of_sight:
            return end_score

        prev = np.asarray(prev_xy, dtype=float)
        curr = np.asarray(curr_xy, dtype=float)
        n = len(curr)
        if n == 0:
            return end_score

        # Sample intermediate points along each particle's motion segment.
        alphas = np.linspace(0.0, 1.0, self.los_samples_per_step)[1:-1]
        if len(alphas) == 0:
            return end_score

        worst_occ_penalty = np.zeros(n, dtype=float)
        for a in alphas:
            mid = (1.0 - a) * prev + a * curr
            _, p_occ, p_unk, in_bounds = self.prob_map.query_world(mid)
            map_conf = np.clip(1.0 - p_unk, self.softening_confidence_floor, 1.0)
            pen = np.where(in_bounds, self.wall_penalty_strength * p_occ * map_conf, 0.0)
            worst_occ_penalty = np.maximum(worst_occ_penalty, pen)

        return end_score - 0.85 * worst_occ_penalty
