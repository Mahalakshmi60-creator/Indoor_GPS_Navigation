"""Synchronization, resampling, filtering, gravity removal, and canonical preprocessing."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt

from indoor_nav.sensors.calibration import (
    check_magnetometer_quality,
    pressure_to_altitude_m,
    smooth_barometer_altitude,
)
from indoor_nav.sensors.features import add_derived_features
from indoor_nav.sensors.orientation import complementary_orientation, remove_gravity_from_accel


def _interp_channel(
    target_ts: np.ndarray,
    src_ts: np.ndarray,
    src_vals: np.ndarray,
    max_gap_s: float = 0.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Interpolate a single sensor channel onto target_ts and return (values, availability_mask)."""
    if len(src_ts) == 0:
        return np.full(len(target_ts), np.nan, dtype=float), np.zeros(len(target_ts), dtype=bool)

    order = np.argsort(src_ts, kind="mergesort")
    ts_sorted = src_ts[order]
    val_sorted = src_vals[order]

    # Deduplicate identical timestamps by taking the mean of finite values.
    uniq_ts, inv = np.unique(ts_sorted, return_inverse=True)
    if len(uniq_ts) != len(ts_sorted):
        agg = np.full(len(uniq_ts), np.nan, dtype=float)
        for idx in range(len(uniq_ts)):
            vals = val_sorted[inv == idx]
            finite = vals[np.isfinite(vals)]
            if len(finite) > 0:
                agg[idx] = float(np.mean(finite))
        ts_sorted = uniq_ts
        val_sorted = agg

    valid = np.isfinite(ts_sorted) & np.isfinite(val_sorted)
    ts_valid = ts_sorted[valid]
    val_valid = val_sorted[valid]
    if len(ts_valid) == 0:
        return np.full(len(target_ts), np.nan, dtype=float), np.zeros(len(target_ts), dtype=bool)
    if len(ts_valid) == 1:
        near = np.abs(target_ts - ts_valid[0]) <= max_gap_s
        out = np.where(near, val_valid[0], np.nan)
        return out, near

    interp_vals = np.interp(target_ts, ts_valid, val_valid, left=np.nan, right=np.nan)
    # Mark interior dropout gaps larger than max_gap_s as unavailable (NaN).
    pos = np.searchsorted(ts_valid, target_ts, side="left")
    available = np.isfinite(interp_vals)
    inside = (pos > 0) & (pos < len(ts_valid))
    gap = np.zeros(len(target_ts), dtype=float)
    gap[inside] = ts_valid[pos[inside]] - ts_valid[pos[inside] - 1]
    dropout = inside & (gap > max_gap_s)
    available &= ~dropout
    interp_vals = np.where(available, interp_vals, np.nan)
    return interp_vals, available


def butterworth_lowpass(
    signal: np.ndarray,
    fs_hz: float,
    cutoff_hz: float,
    order: int = 4,
) -> np.ndarray:
    """Zero-phase NaN-safe Butterworth low-pass filter."""
    arr = np.asarray(signal, dtype=float)
    nyquist = 0.5 * fs_hz
    if cutoff_hz <= 0 or cutoff_hz >= nyquist or len(arr) <= max(12, 3 * order + 1):
        return arr.copy()
    valid = np.isfinite(arr)
    if np.sum(valid) <= max(12, 3 * order + 1):
        return arr.copy()
    idx = np.arange(len(arr))
    filled = np.interp(idx, idx[valid], arr[valid]) if not np.all(valid) else arr
    b, a = butter(order, cutoff_hz / nyquist, btype="low")
    filtered = filtfilt(b, a, filled)
    return np.where(valid, filtered, np.nan)


def synchronize_raw_to_canonical(
    raw_df: pd.DataFrame,
    metadata: dict[str, Any] | None = None,
    target_rate_hz: float = 50.0,
    max_gap_s: float = 0.5,
) -> pd.DataFrame:
    """Convert raw event-level sensor rows into a synchronized canonical table.

    Raw data is never mutated in place. Missing hardware or dropout gaps are stored as NaN
    with explicit boolean availability masks.
    """
    metadata = metadata or {}
    df = raw_df.copy()
    df["sensor_type_norm"] = df["sensor_type"].astype(str).str.lower().str.strip()
    ts_ns = pd.to_numeric(df["timestamp_ns"], errors="coerce").to_numpy(dtype=float)
    valid_ts = ts_ns[np.isfinite(ts_ns)]
    if len(valid_ts) == 0:
        raise ValueError("No valid timestamp_ns values found in raw sensor data.")

    t0_ns = float(np.min(valid_ts))
    df["t_s"] = (ts_ns - t0_ns) * 1e-9
    t_end = float(np.max(df["t_s"].dropna()))
    dt = 1.0 / float(target_rate_hz)
    target_ts = np.arange(0.0, t_end + 1e-9, dt, dtype=float)

    def _sync_xyz(sensor_names: tuple[str, ...]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        sub = df[df["sensor_type_norm"].isin(sensor_names)]
        if len(sub) == 0:
            nan_arr = np.full(len(target_ts), np.nan, dtype=float)
            return nan_arr.copy(), nan_arr.copy(), nan_arr.copy(), np.zeros(len(target_ts), dtype=bool)
        sts = sub["t_s"].to_numpy(dtype=float)
        x, mx = _interp_channel(target_ts, sts, pd.to_numeric(sub["x"], errors="coerce").to_numpy(dtype=float), max_gap_s)
        y, my = _interp_channel(target_ts, sts, pd.to_numeric(sub["y"], errors="coerce").to_numpy(dtype=float), max_gap_s)
        z, mz = _interp_channel(target_ts, sts, pd.to_numeric(sub["z"], errors="coerce").to_numpy(dtype=float), max_gap_s)
        return x, y, z, (mx & my & mz)

    ax, ay, az, acc_ok = _sync_xyz(("accelerometer", "accel", "acc"))
    gx, gy, gz, gyro_ok = _sync_xyz(("gyroscope", "gyro"))
    mx, my, mz, mag_ok = _sync_xyz(("magnetometer", "mag"))

    mag_sub = df[df["sensor_type_norm"].isin(("magnetometer", "mag"))]
    if len(mag_sub) > 0 and "accuracy" in mag_sub.columns:
        mag_acc, _ = _interp_channel(
            target_ts,
            mag_sub["t_s"].to_numpy(dtype=float),
            pd.to_numeric(mag_sub["accuracy"], errors="coerce").to_numpy(dtype=float),
            max_gap_s,
        )
    else:
        mag_acc = np.full(len(target_ts), np.nan, dtype=float)

    baro_sub = df[df["sensor_type_norm"].isin(("barometer", "pressure"))]
    if len(baro_sub) > 0:
        p_col = "pressure_hpa" if "pressure_hpa" in baro_sub.columns else "x"
        pressure, baro_ok = _interp_channel(
            target_ts,
            baro_sub["t_s"].to_numpy(dtype=float),
            pd.to_numeric(baro_sub[p_col], errors="coerce").to_numpy(dtype=float),
            max_gap_s=2.0,
        )
        baro_alt = pressure_to_altitude_m(pressure)
    else:
        pressure = np.full(len(target_ts), np.nan, dtype=float)
        baro_alt = np.full(len(target_ts), np.nan, dtype=float)
        baro_ok = np.zeros(len(target_ts), dtype=bool)

    return pd.DataFrame(
        {
            "timestamp_s": target_ts,
            "ax": ax,
            "ay": ay,
            "az": az,
            "gx": gx,
            "gy": gy,
            "gz": gz,
            "mx": mx,
            "my": my,
            "mz": mz,
            "pressure_hpa": pressure,
            "barometer_altitude_m": baro_alt,
            "accel_available": acc_ok,
            "gyro_available": gyro_ok,
            "mag_available": mag_ok,
            "baro_available": baro_ok,
            "mag_accuracy": mag_acc,
            "session_id": str(metadata.get("session_id", "unknown")),
            "user_split_id": str(metadata.get("user_split_id", "user_0")),
            "placement": str(metadata.get("placement", "unknown")),
            "building_id": str(metadata.get("building_id", "unknown")),
            "floor_id": int(metadata.get("floor_id", 0)),
        }
    )


def preprocess_canonical_session(
    df: pd.DataFrame,
    cfg: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """Apply filtering, orientation estimation, gravity removal, and derived features."""
    cfg = cfg or {}
    data_cfg = cfg.get("data", {})
    fs_hz = float(data_cfg.get("target_rate_hz", 50.0))
    gravity = float(data_cfg.get("gravity_mps2", 9.80665))
    filter_cfg = data_cfg.get("filter", {})
    mag_cfg = data_cfg.get("magnetometer", {})
    baro_cfg = data_cfg.get("barometer", {})

    out = df.copy()
    ts = out["timestamp_s"].to_numpy(dtype=float)

    if bool(filter_cfg.get("enabled", True)):
        cutoff = float(filter_cfg.get("cutoff_hz", 15.0))
        order = int(filter_cfg.get("order", 4))
        for col in ("ax", "ay", "az", "gx", "gy", "gz"):
            if col in out.columns:
                out[col] = butterworth_lowpass(out[col].to_numpy(dtype=float), fs_hz, cutoff, order)

    accel = out[["ax", "ay", "az"]].to_numpy(dtype=float)
    gyro = out[["gx", "gy", "gz"]].to_numpy(dtype=float)
    has_mag = {"mx", "my", "mz"}.issubset(out.columns)
    mag = out[["mx", "my", "mz"]].to_numpy(dtype=float) if has_mag else None
    mag_acc = out["mag_accuracy"].to_numpy(dtype=float) if "mag_accuracy" in out.columns else None

    if mag is not None and bool(mag_cfg.get("enabled", True)):
        mag_valid = check_magnetometer_quality(
            mag,
            accuracy=mag_acc,
            min_norm_ut=float(mag_cfg.get("min_norm_ut", 20.0)),
            max_norm_ut=float(mag_cfg.get("max_norm_ut", 80.0)),
            min_accuracy=int(mag_cfg.get("min_accuracy", 2)),
        )
    else:
        mag_valid = np.zeros(len(out), dtype=bool)
    out["mag_quality_ok"] = mag_valid

    roll, pitch, yaw = complementary_orientation(
        ts,
        accel,
        gyro,
        mag=mag if bool(mag_cfg.get("enabled", True)) else None,
        mag_valid=mag_valid,
    )
    out["roll_rad"] = roll
    out["pitch_rad"] = pitch
    out["yaw_rad"] = yaw

    lin_acc = remove_gravity_from_accel(accel, roll, pitch, gravity_mps2=gravity)
    out["lin_ax"] = lin_acc[:, 0]
    out["lin_ay"] = lin_acc[:, 1]
    out["lin_az"] = lin_acc[:, 2]

    if "barometer_altitude_m" in out.columns and bool(baro_cfg.get("enabled", True)):
        out["baro_alt_smooth_m"] = smooth_barometer_altitude(
            out["barometer_altitude_m"].to_numpy(dtype=float),
            window=int(baro_cfg.get("smoothing_window", 15)),
        )
    elif "pressure_hpa" in out.columns and bool(baro_cfg.get("enabled", True)):
        alt = pressure_to_altitude_m(
            out["pressure_hpa"].to_numpy(dtype=float),
            sea_level_pressure_hpa=float(baro_cfg.get("sea_level_pressure_hpa", 1013.25)),
        )
        out["barometer_altitude_m"] = alt
        out["baro_alt_smooth_m"] = smooth_barometer_altitude(
            alt,
            window=int(baro_cfg.get("smoothing_window", 15)),
        )

    out = add_derived_features(out)
    return out
