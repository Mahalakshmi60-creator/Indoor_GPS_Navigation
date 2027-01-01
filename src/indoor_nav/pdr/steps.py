"""Step detection using filtered acceleration magnitude and adaptive peak thresholding."""

from __future__ import annotations

import numpy as np
from scipy.signal import find_peaks

from indoor_nav.data.preprocessing import butterworth_lowpass


def detect_steps(
    timestamps_s: np.ndarray,
    accel: np.ndarray,
    fs_hz: float = 50.0,
    lowpass_cutoff_hz: float = 3.0,
    filter_order: int = 3,
    min_peak_height_mps2: float = 0.85,
    min_peak_prominence_mps2: float = 0.45,
    min_step_interval_s: float = 0.30,
    max_step_interval_s: float = 1.60,
    adaptive_window_s: float = 2.0,
    adaptive_std_factor: float = 0.55,
    method: str = "adaptive_peak",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Detect walking steps from 3-axis acceleration readings.

    Returns:
        step_indices: Integer indices into ``timestamps_s`` for each detected step peak.
        accel_mag_dyn: Filtered dynamic acceleration magnitude (mean-removed, m/s^2).
        valley_indices: Indices of the preceding valley for each detected step (used by stride models).
    """
    ts = np.asarray(timestamps_s, dtype=float)
    acc = np.asarray(accel, dtype=float)
    if len(ts) < 5 or acc.shape[0] != len(ts):
        return np.array([], dtype=int), np.zeros(len(ts), dtype=float), np.array([], dtype=int)

    mag = np.linalg.norm(np.nan_to_num(acc, nan=0.0), axis=1)
    # Remove gravity baseline via global median (or local finite mean if short)
    finite = mag[np.isfinite(mag)]
    baseline = float(np.median(finite)) if len(finite) > 0 else 9.80665
    dyn = mag - baseline
    dyn_filt = butterworth_lowpass(dyn, fs_hz=fs_hz, cutoff_hz=lowpass_cutoff_hz, order=filter_order)
    dyn_filt = np.nan_to_num(dyn_filt, nan=0.0)

    min_distance = max(1, int(round(min_step_interval_s * fs_hz)))
    peaks, _ = find_peaks(
        dyn_filt,
        height=min_peak_height_mps2,
        prominence=min_peak_prominence_mps2,
        distance=min_distance,
    )

    if method == "adaptive_peak" and len(peaks) > 0:
        half_win = max(5, int(round(0.5 * adaptive_window_s * fs_hz)))
        kept: list[int] = []
        for idx in peaks:
            lo = max(0, idx - half_win)
            hi = min(len(dyn_filt), idx + half_win + 1)
            local_std = float(np.std(dyn_filt[lo:hi]))
            adaptive_thresh = max(min_peak_height_mps2, adaptive_std_factor * local_std)
            if dyn_filt[idx] >= adaptive_thresh:
                kept.append(int(idx))
        peaks = np.asarray(kept, dtype=int)

    # Filter out unrealistically long gaps? Keep peaks, but valley lookup is bounded by max_step_interval_s.
    max_lookback = max(min_distance, int(round(max_step_interval_s * fs_hz)))
    valleys = np.zeros(len(peaks), dtype=int)
    for k, pk in enumerate(peaks):
        lo = max(0, pk - max_lookback)
        if pk > lo:
            valleys[k] = lo + int(np.argmin(dyn_filt[lo:pk]))
        else:
            valleys[k] = pk

    return peaks.astype(int), dyn_filt, valleys
