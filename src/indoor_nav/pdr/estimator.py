"""End-to-end Pedestrian Dead Reckoning (PDR) trajectory estimator."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from indoor_nav.pdr.heading import estimate_heading_trajectory
from indoor_nav.pdr.steps import detect_steps
from indoor_nav.pdr.stride import estimate_stride_length
from indoor_nav.sensors.calibration import detect_floor_changes, pressure_to_altitude_m, smooth_barometer_altitude


def run_pdr(
    df: pd.DataFrame,
    cfg: dict[str, Any] | None = None,
    initial_pose: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Run conventional PDR on a canonical synchronized DataFrame.

    Returns:
        step_table: Per-step dataframe matching the specification output schema.
        sample_traj: Per-sample interpolated trajectory dataframe (including optional floor_id).
        diagnostics: Dictionary with step count, mean stride, mag acceptance ratio, etc.
    """
    cfg = cfg or {}
    pdr_cfg = cfg.get("pdr", {})
    fs_hz = float(pdr_cfg.get("target_rate_hz", cfg.get("data", {}).get("target_rate_hz", 50.0)))
    step_cfg = pdr_cfg.get("step_detection", {})
    stride_cfg = pdr_cfg.get("stride", {})
    head_cfg = pdr_cfg.get("heading", {})
    floor_cfg = pdr_cfg.get("floor", {})

    ts = df["timestamp_s"].to_numpy(dtype=float)
    accel = df[["ax", "ay", "az"]].to_numpy(dtype=float)
    gyro = df[["gx", "gy", "gz"]].to_numpy(dtype=float)
    mag = df[["mx", "my", "mz"]].to_numpy(dtype=float) if {"mx", "my", "mz"}.issubset(df.columns) else None
    mag_acc = df["mag_accuracy"].to_numpy(dtype=float) if "mag_accuracy" in df.columns else None

    peaks, dyn_mag, valleys = detect_steps(
        ts,
        accel,
        fs_hz=fs_hz,
        lowpass_cutoff_hz=float(step_cfg.get("lowpass_cutoff_hz", 3.0)),
        filter_order=int(step_cfg.get("filter_order", 3)),
        min_peak_height_mps2=float(step_cfg.get("min_peak_height_mps2", 0.85)),
        min_peak_prominence_mps2=float(step_cfg.get("min_peak_prominence_mps2", 0.45)),
        min_step_interval_s=float(step_cfg.get("min_step_interval_s", 0.30)),
        max_step_interval_s=float(step_cfg.get("max_step_interval_s", 1.60)),
        adaptive_window_s=float(step_cfg.get("adaptive_window_s", 2.0)),
        adaptive_std_factor=float(step_cfg.get("adaptive_std_factor", 0.55)),
        method=str(step_cfg.get("method", "adaptive_peak")),
    )

    heading, mag_used = estimate_heading_trajectory(
        ts,
        accel,
        gyro,
        mag=mag,
        mag_accuracy=mag_acc,
        initial_heading_rad=float(initial_pose[2]),
        use_magnetometer_correction=bool(head_cfg.get("use_magnetometer_correction", True)),
        mag_alpha=float(head_cfg.get("mag_alpha", 0.04)),
        gyro_bias_init_samples=int(head_cfg.get("gyro_bias_init_samples", 50)),
        mag_min_norm_ut=float(head_cfg.get("mag_min_norm_ut", 20.0)),
        mag_max_norm_ut=float(head_cfg.get("mag_max_norm_ut", 80.0)),
        mag_max_yaw_diff_rad=float(head_cfg.get("mag_max_yaw_diff_rad", 0.85)),
    )

    # Separate 1D floor tracking when barometer data is available
    if bool(floor_cfg.get("enabled", True)) and ("barometer_altitude_m" in df.columns or "pressure_hpa" in df.columns):
        if "baro_alt_smooth_m" in df.columns:
            alt_smooth = df["baro_alt_smooth_m"].to_numpy(dtype=float)
        elif "barometer_altitude_m" in df.columns:
            alt_smooth = smooth_barometer_altitude(df["barometer_altitude_m"].to_numpy(dtype=float))
        else:
            alt_smooth = smooth_barometer_altitude(pressure_to_altitude_m(df["pressure_hpa"].to_numpy(dtype=float)))
        floor_est = detect_floor_changes(
            alt_smooth,
            floor_height_m=float(floor_cfg.get("floor_height_m", 3.2)),
            threshold_m=float(floor_cfg.get("floor_change_threshold_m", 2.2)),
            hysteresis_m=float(floor_cfg.get("hysteresis_m", 0.6)),
            initial_floor=int(df["floor_id"].iloc[0]) if "floor_id" in df.columns and len(df) > 0 else 0,
        )
    else:
        floor_est = np.zeros(len(ts), dtype=int)

    x_cur, y_cur = float(initial_pose[0]), float(initial_pose[1])
    step_rows: list[dict[str, Any]] = []
    for k, pk in enumerate(peaks):
        stride_m = estimate_stride_length(
            dyn_mag,
            int(pk),
            int(valleys[k]),
            model=str(stride_cfg.get("model", "weinberg")),
            fixed_length_m=float(stride_cfg.get("fixed_length_m", 0.70)),
            weinberg_k=float(stride_cfg.get("weinberg_k", 0.46)),
            kim_k=float(stride_cfg.get("kim_k", 0.40)),
            min_stride_m=float(stride_cfg.get("min_stride_m", 0.30)),
            max_stride_m=float(stride_cfg.get("max_stride_m", 1.35)),
        )
        hdg = float(heading[pk])
        dx = stride_m * float(np.cos(hdg))
        dy = stride_m * float(np.sin(hdg))
        x_cur += dx
        y_cur += dy
        step_rows.append(
            {
                "timestamp_s": float(ts[pk]),
                "step_detected": True,
                "stride_length_m": stride_m,
                "heading_rad": hdg,
                "delta_x_m": dx,
                "delta_y_m": dy,
                "x_m": x_cur,
                "y_m": y_cur,
                "floor_id": int(floor_est[pk]),
            }
        )

    step_table = pd.DataFrame(
        step_rows,
        columns=[
            "timestamp_s",
            "step_detected",
            "stride_length_m",
            "heading_rad",
            "delta_x_m",
            "delta_y_m",
            "x_m",
            "y_m",
            "floor_id",
        ],
    )

    if len(step_table) > 0:
        t_knots = np.concatenate([[ts[0]], step_table["timestamp_s"].to_numpy(dtype=float)])
        x_knots = np.concatenate([[initial_pose[0]], step_table["x_m"].to_numpy(dtype=float)])
        y_knots = np.concatenate([[initial_pose[1]], step_table["y_m"].to_numpy(dtype=float)])
        x_traj = np.interp(ts, t_knots, x_knots)
        y_traj = np.interp(ts, t_knots, y_knots)
    else:
        x_traj = np.full(len(ts), float(initial_pose[0]), dtype=float)
        y_traj = np.full(len(ts), float(initial_pose[1]), dtype=float)

    sample_traj = pd.DataFrame(
        {
            "timestamp_s": ts,
            "x_m": x_traj,
            "y_m": y_traj,
            "heading_rad": heading,
            "floor_id": floor_est,
            "accel_mag_dyn": dyn_mag,
            "mag_used": mag_used,
        }
    )

    diagnostics = {
        "step_count": int(len(step_table)),
        "mean_stride_m": float(step_table["stride_length_m"].mean()) if len(step_table) > 0 else 0.0,
        "total_distance_m": float(step_table["stride_length_m"].sum()) if len(step_table) > 0 else 0.0,
        "mag_acceptance_ratio": float(np.mean(mag_used)) if len(mag_used) > 0 else 0.0,
        "num_floor_transitions": int(np.sum(np.diff(floor_est) != 0)) if len(floor_est) > 1 else 0,
    }
    return step_table, sample_traj, diagnostics
