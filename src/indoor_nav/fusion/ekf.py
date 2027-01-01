"""Extended Kalman Filter (EKF) baseline for inertial displacement + heading fusion."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from indoor_nav.fusion.sensor_updates import ensure_spd, ensure_spd_2x2
from indoor_nav.sensors.orientation import wrap_angle


@dataclass
class EKFState:
    """Filter state [x_m, y_m, yaw_rad] and 3x3 covariance matrix."""

    mean: np.ndarray  # (3,)
    cov: np.ndarray   # (3, 3)


class NavigationEKF:
    """Modular 2D+heading EKF supporting uncertainty-weighted or fixed-weight updates."""

    def __init__(
        self,
        init_xy: tuple[float, float] = (0.0, 0.0),
        init_yaw_rad: float = 0.0,
        init_pos_std_m: float = 0.25,
        init_yaw_std_rad: float = 0.10,
        min_eig_eps: float = 1e-6,
    ) -> None:
        self.min_eig_eps = float(min_eig_eps)
        self.state = EKFState(
            mean=np.array([init_xy[0], init_xy[1], float(wrap_angle(init_yaw_rad))], dtype=float),
            cov=np.diag([init_pos_std_m ** 2, init_pos_std_m ** 2, init_yaw_std_rad ** 2]),
        )

    def predict_displacement(
        self,
        delta_xy: np.ndarray,
        delta_cov_2x2: np.ndarray | None = None,
        delta_yaw_rad: float = 0.0,
        yaw_std_rad: float = 0.05,
        process_pos_std_m: float = 0.0,
    ) -> EKFState:
        """Propagate state with a 2D inertial displacement and heading change."""
        dxy = np.asarray(delta_xy, dtype=float)
        if not np.all(np.isfinite(dxy)):
            dxy = np.zeros(2, dtype=float)
        dyaw = float(delta_yaw_rad) if np.isfinite(delta_yaw_rad) else 0.0

        self.state.mean[0] += dxy[0]
        self.state.mean[1] += dxy[1]
        self.state.mean[2] = float(wrap_angle(self.state.mean[2] + dyaw))

        q_pos = (
            ensure_spd_2x2(delta_cov_2x2, self.min_eig_eps)
            if delta_cov_2x2 is not None
            else np.eye(2, dtype=float) * (max(process_pos_std_m, 1e-3) ** 2)
        )
        q = np.zeros((3, 3), dtype=float)
        q[:2, :2] = q_pos + np.eye(2, dtype=float) * (process_pos_std_m ** 2)
        q[2, 2] = max(yaw_std_rad, 1e-3) ** 2
        self.state.cov = ensure_spd(self.state.cov + q, self.min_eig_eps)
        return self.state

    def update_heading(self, measured_yaw_rad: float, yaw_std_rad: float = 0.22) -> EKFState:
        """Scalar heading measurement update using wrapped angle innovation."""
        if not np.isfinite(measured_yaw_rad):
            return self.state
        r = max(float(yaw_std_rad), 1e-3) ** 2
        h = np.array([[0.0, 0.0, 1.0]], dtype=float)
        innov = float(wrap_angle(measured_yaw_rad - self.state.mean[2]))
        s = float((h @ self.state.cov @ h.T)[0, 0] + r)
        k = (self.state.cov @ h.T) / max(s, self.min_eig_eps)
        self.state.mean = self.state.mean + (k[:, 0] * innov)
        self.state.mean[2] = float(wrap_angle(self.state.mean[2]))
        eye = np.eye(3, dtype=float)
        # Joseph-form update for numerical PSD stability
        i_kh = eye - k @ h
        self.state.cov = ensure_spd(
            i_kh @ self.state.cov @ i_kh.T + k * r @ k.T,
            self.min_eig_eps,
        )
        return self.state

    def update_position(self, measured_xy: np.ndarray, meas_cov_2x2: np.ndarray) -> EKFState:
        """2D position measurement update (e.g., from checkpoint/learned anchor)."""
        z = np.asarray(measured_xy, dtype=float)
        if not np.all(np.isfinite(z)):
            return self.state
        r = ensure_spd_2x2(meas_cov_2x2, self.min_eig_eps)
        h = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=float)
        innov = z - self.state.mean[:2]
        s = ensure_spd_2x2(h @ self.state.cov @ h.T + r, self.min_eig_eps)
        k = self.state.cov @ h.T @ np.linalg.inv(s)
        self.state.mean = self.state.mean + k @ innov
        self.state.mean[2] = float(wrap_angle(self.state.mean[2]))
        eye = np.eye(3, dtype=float)
        i_kh = eye - k @ h
        self.state.cov = ensure_spd(
            i_kh @ self.state.cov @ i_kh.T + k @ r @ k.T,
            self.min_eig_eps,
        )
        return self.state
