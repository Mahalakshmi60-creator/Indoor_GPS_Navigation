"""Stride-length estimation models (fixed, Weinberg, Kim)."""

from __future__ import annotations

import numpy as np


def estimate_stride_length(
    accel_mag_dyn: np.ndarray,
    peak_idx: int,
    valley_idx: int,
    model: str = "weinberg",
    fixed_length_m: float = 0.70,
    weinberg_k: float = 0.46,
    kim_k: float = 0.40,
    min_stride_m: float = 0.30,
    max_stride_m: float = 1.35,
) -> float:
    """Estimate a single step's stride length in metres."""
    m = model.lower()
    if m == "fixed":
        return float(np.clip(fixed_length_m, min_stride_m, max_stride_m))

    lo = max(0, min(valley_idx, peak_idx))
    hi = min(len(accel_mag_dyn), max(valley_idx, peak_idx) + 1)
    seg = accel_mag_dyn[lo:hi]
    if len(seg) == 0 or not np.any(np.isfinite(seg)):
        return float(np.clip(fixed_length_m, min_stride_m, max_stride_m))

    a_max = float(np.nanmax(seg))
    a_min = float(np.nanmin(seg))
    swing = max(0.0, a_max - a_min)

    if m == "weinberg":
        stride = weinberg_k * (swing ** 0.25)
    elif m == "kim":
        mean_abs = float(np.nanmean(np.abs(seg)))
        stride = kim_k * (mean_abs ** (1.0 / 3.0))
    else:
        raise ValueError(f"Unknown stride model '{model}'. Choose from: fixed, weinberg, kim.")

    return float(np.clip(stride, min_stride_m, max_stride_m))
