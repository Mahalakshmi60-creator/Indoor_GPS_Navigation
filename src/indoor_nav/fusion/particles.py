"""Particle Filter supporting uncertainty-aware motion noise, sensor updates, and map constraints."""

from __future__ import annotations

from typing import Any

import numpy as np

from indoor_nav.fusion.map_constraints import MapConstraintModel
from indoor_nav.fusion.sensor_updates import angular_gaussian_log_likelihood, ensure_spd_2x2
from indoor_nav.sensors.orientation import wrap_angle


class NavigationParticleFilter:
    """2D+heading particle filter with degeneracy safeguards and optional map constraints."""

    def __init__(
        self,
        num_particles: int = 400,
        init_xy: tuple[float, float] = (0.0, 0.0),
        init_yaw_rad: float = 0.0,
        init_pos_std_m: float = 0.25,
        init_yaw_std_rad: float = 0.12,
        resample_ess_ratio: float = 0.5,
        roughening_pos_std_m: float = 0.02,
        roughening_yaw_std_rad: float = 0.005,
        seed: int = 42,
    ) -> None:
        if num_particles < 10:
            raise ValueError("num_particles must be >= 10.")
        self.num_particles = int(num_particles)
        self.resample_ess_ratio = float(resample_ess_ratio)
        self.roughening_pos_std_m = float(roughening_pos_std_m)
        self.roughening_yaw_std_rad = float(roughening_yaw_std_rad)
        self.rng = np.random.default_rng(seed)

        self.particles = np.zeros((self.num_particles, 3), dtype=float)
        self.particles[:, 0] = init_xy[0] + self.rng.normal(0.0, init_pos_std_m, size=self.num_particles)
        self.particles[:, 1] = init_xy[1] + self.rng.normal(0.0, init_pos_std_m, size=self.num_particles)
        self.particles[:, 2] = wrap_angle(init_yaw_rad + self.rng.normal(0.0, init_yaw_std_rad, size=self.num_particles))
        self.weights = np.full(self.num_particles, 1.0 / self.num_particles, dtype=float)
        self.prev_xy = self.particles[:, :2].copy()
        self.num_resamples = 0

    def effective_sample_size(self) -> float:
        denom = float(np.sum(self.weights ** 2))
        if denom <= 0 or not np.isfinite(denom):
            return 0.0
        return 1.0 / denom

    def normalize_weights_from_log(self, log_weights: np.ndarray) -> None:
        """Numerically stable log-sum-exp normalization with degeneracy fallback."""
        lw = np.where(np.isfinite(log_weights), log_weights, -50.0)
        lw -= float(np.max(lw))
        w = np.exp(np.clip(lw, -60.0, 0.0))
        total = float(np.sum(w))
        if total <= 1e-30 or not np.isfinite(total):
            self.weights = np.full(self.num_particles, 1.0 / self.num_particles, dtype=float)
        else:
            self.weights = w / total

    def predict_displacement(
        self,
        delta_xy: np.ndarray,
        delta_cov_2x2: np.ndarray | None = None,
        delta_yaw_rad: float = 0.0,
        motion_yaw_std_rad: float = 0.05,
        fallback_pos_std_m: float = 0.20,
    ) -> None:
        """Propagate particles using inertial displacement and covariance-aware noise."""
        self.prev_xy = self.particles[:, :2].copy()
        dxy = np.asarray(delta_xy, dtype=float)
        if not np.all(np.isfinite(dxy)):
            dxy = np.zeros(2, dtype=float)
        dyaw = float(delta_yaw_rad) if np.isfinite(delta_yaw_rad) else 0.0

        cov = (
            ensure_spd_2x2(delta_cov_2x2)
            if delta_cov_2x2 is not None
            else np.eye(2, dtype=float) * (max(fallback_pos_std_m, 1e-3) ** 2)
        )
        noise_xy = self.rng.multivariate_normal(mean=np.zeros(2), cov=cov, size=self.num_particles)
        noise_yaw = self.rng.normal(0.0, max(motion_yaw_std_rad, 1e-4), size=self.num_particles)

        self.particles[:, 0] += dxy[0] + noise_xy[:, 0]
        self.particles[:, 1] += dxy[1] + noise_xy[:, 1]
        self.particles[:, 2] = wrap_angle(self.particles[:, 2] + dyaw + noise_yaw)

    def update_heading(self, measured_yaw_rad: float, yaw_std_rad: float = 0.25) -> None:
        """Update particle weights using a magnetometer heading observation."""
        if not np.isfinite(measured_yaw_rad):
            return
        log_w = np.log(np.maximum(self.weights, 1e-30))
        log_w += angular_gaussian_log_likelihood(self.particles[:, 2], measured_yaw_rad, yaw_std_rad)
        self.normalize_weights_from_log(log_w)

    def update_map(self, map_constraint: MapConstraintModel) -> None:
        """Apply softened probabilistic floor-plan penalties to particle weights."""
        log_w = np.log(np.maximum(self.weights, 1e-30))
        log_w += map_constraint.score_transitions(self.prev_xy, self.particles[:, :2])
        self.normalize_weights_from_log(log_w)

    def resample_if_needed(self) -> bool:
        """Systematic resampling triggered only when ESS drops below threshold."""
        ess = self.effective_sample_size()
        if ess >= self.resample_ess_ratio * self.num_particles:
            return False

        n = self.num_particles
        positions = (self.rng.random() + np.arange(n)) / n
        cdf = np.cumsum(self.weights)
        cdf[-1] = 1.0
        idx = np.searchsorted(cdf, positions)
        idx = np.clip(idx, 0, n - 1)
        self.particles = self.particles[idx].copy()
        self.prev_xy = self.prev_xy[idx].copy()
        # Mild roughening preserves particle diversity after resampling
        self.particles[:, 0] += self.rng.normal(0.0, self.roughening_pos_std_m, size=n)
        self.particles[:, 1] += self.rng.normal(0.0, self.roughening_pos_std_m, size=n)
        self.particles[:, 2] = wrap_angle(
            self.particles[:, 2] + self.rng.normal(0.0, self.roughening_yaw_std_rad, size=n)
        )
        self.weights = np.full(n, 1.0 / n, dtype=float)
        self.num_resamples += 1
        return True

    def estimate(self) -> dict[str, Any]:
        """Return weighted mean pose, 2x2 position covariance, and diversity metrics."""
        w = self.weights
        x_mean = float(np.sum(w * self.particles[:, 0]))
        y_mean = float(np.sum(w * self.particles[:, 1]))
        sin_mean = float(np.sum(w * np.sin(self.particles[:, 2])))
        cos_mean = float(np.sum(w * np.cos(self.particles[:, 2])))
        yaw_mean = float(np.arctan2(sin_mean, cos_mean))

        dx = self.particles[:, 0] - x_mean
        dy = self.particles[:, 1] - y_mean
        cxx = float(np.sum(w * dx * dx))
        cxy = float(np.sum(w * dx * dy))
        cyy = float(np.sum(w * dy * dy))
        cov = ensure_spd_2x2(np.array([[cxx, cxy], [cxy, cyy]], dtype=float))

        ess = self.effective_sample_size()
        return {
            "x_m": x_mean,
            "y_m": y_mean,
            "yaw_rad": yaw_mean,
            "cov": cov,
            "ess": ess,
            "ess_ratio": ess / self.num_particles,
            "spread_m": float(np.sqrt(max(cxx + cyy, 0.0))),
        }
