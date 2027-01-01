"""Tests for step detection, stride estimation, heading, and PDR trajectory integration."""

from __future__ import annotations

import numpy as np

from indoor_nav.data.preprocessing import preprocess_canonical_session, synchronize_raw_to_canonical
from indoor_nav.data.synthetic import generate_synthetic_walk
from indoor_nav.pdr.estimator import run_pdr
from indoor_nav.pdr.steps import detect_steps
from indoor_nav.pdr.stride import estimate_stride_length


def test_step_detector_on_deterministic_sine() -> None:
    fs = 50.0
    t = np.arange(0.0, 10.0, 1.0 / fs)
    freq = 1.8  # 18 peaks in 10 seconds
    az = 9.80665 + 2.5 * np.sin(2.0 * np.pi * freq * t)
    accel = np.column_stack([np.zeros_like(t), np.zeros_like(t), az])
    peaks, dyn, valleys = detect_steps(t, accel, fs_hz=fs, method="adaptive_peak")
    assert 15 <= len(peaks) <= 20
    assert len(valleys) == len(peaks)
    assert len(dyn) == len(t)


def test_stride_models_bounded() -> None:
    dyn = np.array([-1.5, 0.0, 2.2])
    s_fixed = estimate_stride_length(dyn, 2, 0, model="fixed", fixed_length_m=0.72)
    s_weinberg = estimate_stride_length(dyn, 2, 0, model="weinberg")
    s_kim = estimate_stride_length(dyn, 2, 0, model="kim")
    assert np.isclose(s_fixed, 0.72)
    assert 0.30 <= s_weinberg <= 1.35
    assert 0.30 <= s_kim <= 1.35


def test_pdr_synthetic_route_and_barometer_floor_change() -> None:
    raw_df, gt_df, meta = generate_synthetic_walk(
        seed=42,
        include_barometer=True,
        floor_change_at_s=15.0,
        mag_disturbance_window_s=(6.0, 9.0),
    )
    proc_df = preprocess_canonical_session(synchronize_raw_to_canonical(raw_df, metadata=meta, target_rate_hz=50.0))
    steps_df, traj_df, diag = run_pdr(proc_df, initial_pose=(float(gt_df["x_m"].iloc[0]), float(gt_df["y_m"].iloc[0]), 0.0))
    assert diag["step_count"] > 20
    assert diag["total_distance_m"] > 10.0
    assert {"timestamp_s", "step_detected", "stride_length_m", "heading_rad", "delta_x_m", "delta_y_m", "x_m", "y_m"}.issubset(steps_df.columns)
    assert int(traj_df["floor_id"].max()) >= 1
    assert np.all(np.isfinite(traj_df[["x_m", "y_m"]].to_numpy(dtype=float)))
