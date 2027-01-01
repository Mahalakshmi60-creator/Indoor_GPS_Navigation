"""Shared sensor-update likelihoods and quality gating helpers for EKF and particle filter."""

from __future__ import annotations

import numpy as np

from indoor_nav.sensors.orientation import wrap_angle


def ensure_spd_2x2(cov: np.ndarray, min_eig: float = 1e-6) -> np.ndarray:
    """Symmetrize and project a 2x2 matrix onto the symmetric positive-definite cone."""
    c = np.asarray(cov, dtype=float)
    if c.shape != (2, 2) or not np.all(np.isfinite(c)):
        return np.eye(2, dtype=float) * max(min_eig, 1e-3)
    sym = 0.5 * (c + c.T)
    vals, vecs = np.linalg.eigh(sym)
    vals = np.maximum(vals, min_eig)
    return vecs @ np.diag(vals) @ vecs.T


def ensure_spd(mat: np.ndarray, min_eig: float = 1e-6) -> np.ndarray:
    """Symmetrize and enforce positive definiteness for an NxN covariance matrix."""
    m = np.asarray(mat, dtype=float)
    if not np.all(np.isfinite(m)):
        return np.eye(m.shape[0], dtype=float) * max(min_eig, 1e-3)
    sym = 0.5 * (m + m.T)
    vals, vecs = np.linalg.eigh(sym)
    vals = np.maximum(vals, min_eig)
    return vecs @ np.diag(vals) @ vecs.T


def angular_gaussian_log_likelihood(
    predicted_yaw: np.ndarray,
    measured_yaw: float,
    yaw_std_rad: float,
) -> np.ndarray:
    """Return Gaussian log-likelihood for wrapped yaw residuals."""
    std = max(float(yaw_std_rad), 1e-3)
    diff = wrap_angle(predicted_yaw - measured_yaw)
    return -0.5 * ((diff / std) ** 2)


def is_magnetometer_update_valid(
    mag_vec: np.ndarray | None,
    mag_accuracy: float | None = None,
    min_norm_ut: float = 20.0,
    max_norm_ut: float = 80.0,
    min_accuracy: int = 2,
) -> bool:
    """Check whether a single magnetometer reading is trustworthy for heading correction."""
    if mag_vec is None or len(mag_vec) != 3 or not np.all(np.isfinite(mag_vec)):
        return False
    norm = float(np.linalg.norm(mag_vec))
    if norm < min_norm_ut or norm > max_norm_ut:
        return False
    if mag_accuracy is not None and np.isfinite(mag_accuracy) and mag_accuracy < min_accuracy:
        return False
    return True
