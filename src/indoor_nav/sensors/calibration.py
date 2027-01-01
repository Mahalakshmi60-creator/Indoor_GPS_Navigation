"""Magnetometer quality checks, hard-iron calibration, and barometer altitude utilities."""

from __future__ import annotations

import numpy as np


def estimate_hard_iron_bias(mag: np.ndarray) -> np.ndarray:
    """Estimate a simple midpoint hard-iron bias vector from finite magnetometer samples."""
    arr = np.asarray(mag, dtype=float)
    valid = np.all(np.isfinite(arr), axis=1)
    if not np.any(valid):
        return np.zeros(3, dtype=float)
    pts = arr[valid]
    return 0.5 * (np.percentile(pts, 99, axis=0) + np.percentile(pts, 1, axis=0))


def apply_hard_iron_calibration(mag: np.ndarray, bias: np.ndarray) -> np.ndarray:
    """Subtract hard-iron bias vector from magnetometer readings."""
    return np.asarray(mag, dtype=float) - np.asarray(bias, dtype=float).reshape(1, 3)


def check_magnetometer_quality(
    mag: np.ndarray,
    accuracy: np.ndarray | None = None,
    min_norm_ut: float = 20.0,
    max_norm_ut: float = 80.0,
    min_accuracy: int = 2,
) -> np.ndarray:
    """Return boolean mask of magnetometer samples passing field-strength and accuracy checks."""
    arr = np.asarray(mag, dtype=float)
    finite_mask = np.all(np.isfinite(arr), axis=1)
    norms = np.linalg.norm(np.where(finite_mask[:, None], arr, 0.0), axis=1)
    norm_mask = (norms >= min_norm_ut) & (norms <= max_norm_ut)
    mask = finite_mask & norm_mask

    if accuracy is not None:
        acc_arr = np.asarray(accuracy, dtype=float)
        acc_valid = (~np.isfinite(acc_arr)) | (acc_arr >= min_accuracy)
        mask &= acc_valid
    return mask


def pressure_to_altitude_m(
    pressure_hpa: np.ndarray | float,
    sea_level_pressure_hpa: float = 1013.25,
) -> np.ndarray:
    """Convert barometric pressure (hPa) to approximate altitude (m) using the hypsometric formula."""
    p = np.asarray(pressure_hpa, dtype=float)
    with np.errstate(invalid="ignore", divide="ignore"):
        alt = 44330.0 * (1.0 - np.power(np.clip(p / sea_level_pressure_hpa, 1e-6, None), 0.190294957))
    alt = np.where(np.isfinite(p) & (p > 0), alt, np.nan)
    return alt


def smooth_barometer_altitude(altitude_m: np.ndarray, window: int = 15) -> np.ndarray:
    """Apply NaN-aware moving-average smoothing to barometric altitude."""
    arr = np.asarray(altitude_m, dtype=float)
    if len(arr) == 0 or window <= 1:
        return arr.copy()
    half = window // 2
    out = np.full_like(arr, np.nan, dtype=float)
    for i in range(len(arr)):
        lo = max(0, i - half)
        hi = min(len(arr), i + half + 1)
        seg = arr[lo:hi]
        finite = seg[np.isfinite(seg)]
        if len(finite) > 0:
            out[i] = float(np.mean(finite))
    return out


def detect_floor_changes(
    altitude_m: np.ndarray,
    floor_height_m: float = 3.2,
    threshold_m: float = 2.2,
    hysteresis_m: float = 0.6,
    initial_floor: int = 0,
) -> np.ndarray:
    """Track discrete floor indices from relative smoothed barometric altitude."""
    arr = np.asarray(altitude_m, dtype=float)
    floors = np.full(len(arr), initial_floor, dtype=int)
    finite_idx = np.flatnonzero(np.isfinite(arr))
    if len(finite_idx) == 0:
        return floors

    ref_alt = float(arr[finite_idx[0]])
    current_floor = initial_floor
    for i in range(len(arr)):
        if np.isfinite(arr[i]):
            delta = float(arr[i] - ref_alt)
            if delta >= threshold_m:
                steps = max(1, int(round(delta / floor_height_m)))
                current_floor += steps
                ref_alt += steps * floor_height_m
            elif delta <= -threshold_m:
                steps = max(1, int(round(-delta / floor_height_m)))
                current_floor -= steps
                ref_alt -= steps * floor_height_m
            elif abs(delta) < hysteresis_m:
                ref_alt = 0.99 * ref_alt + 0.01 * float(arr[i])
        floors[i] = current_floor
    return floors
