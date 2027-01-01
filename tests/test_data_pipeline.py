"""Tests for data ingestion, validation, resampling, missing-channel masks, and splits."""

from __future__ import annotations

import numpy as np
import pandas as pd

from indoor_nav.data.preprocessing import preprocess_canonical_session, synchronize_raw_to_canonical
from indoor_nav.data.splits import split_sessions_by_group
from indoor_nav.data.synthetic import generate_synthetic_walk
from indoor_nav.data.validation import (
    check_split_leakage,
    validate_canonical_dataframe,
    validate_raw_dataframe,
)
from indoor_nav.data.windows import build_windows
from indoor_nav.sensors.orientation import wrap_angle


def test_wrap_angle_bounds() -> None:
    angles = np.array([-4 * np.pi, -np.pi - 0.1, 0.0, np.pi + 0.1, 3.5 * np.pi])
    wrapped = wrap_angle(angles)
    assert np.all(wrapped >= -np.pi - 1e-12)
    assert np.all(wrapped <= np.pi + 1e-12)
    assert np.isclose(wrap_angle(0.0), 0.0)


def test_sync_handles_duplicates_and_missing_barometer() -> None:
    raw_df, gt_df, meta = generate_synthetic_walk(include_barometer=False, seed=7)
    # Inject a duplicate accelerometer row
    dup_row = raw_df.iloc[[0]].copy()
    raw_with_dup = pd.concat([raw_df, dup_row], ignore_index=True)

    rep = validate_raw_dataframe(raw_with_dup, session_id=meta["session_id"])
    assert rep.passed
    assert rep.stats["duplicate_timestamps"] >= 1
    assert any("barometer" in w for w in rep.warnings)

    sync_df = synchronize_raw_to_canonical(raw_with_dup, metadata=meta, target_rate_hz=50.0)
    assert not sync_df["baro_available"].any()
    assert sync_df["pressure_hpa"].isna().all()
    assert sync_df["accel_available"].mean() > 0.95

    proc_df = preprocess_canonical_session(sync_df)
    crep = validate_canonical_dataframe(proc_df, gt_df=gt_df, session_id=meta["session_id"])
    assert crep.passed
    assert "lin_ax" in proc_df.columns
    assert "yaw_rad" in proc_df.columns


def test_sync_marks_dropout_gaps_unavailable() -> None:
    raw_df, _, meta = generate_synthetic_walk(include_barometer=False, seed=11)
    # Drop 2 seconds of magnetometer data
    t0 = raw_df["timestamp_ns"].min()
    drop_mask = (raw_df["sensor_type"] == "magnetometer") & (raw_df["timestamp_ns"] >= t0 + 3_000_000_000) & (raw_df["timestamp_ns"] <= t0 + 5_000_000_000)
    sync_df = synchronize_raw_to_canonical(raw_df.loc[~drop_mask], metadata=meta, target_rate_hz=50.0, max_gap_s=0.5)
    assert (~sync_df["mag_available"]).any()
    assert sync_df.loc[~sync_df["mag_available"], "mx"].isna().all()


def test_windowing_and_leakage_safe_splits() -> None:
    raw_df, gt_df, meta = generate_synthetic_walk(seed=3)
    proc_df = preprocess_canonical_session(synchronize_raw_to_canonical(raw_df, metadata=meta, target_rate_hz=50.0))
    wds = build_windows(proc_df, gt_df, ["lin_ax", "lin_ay", "lin_az", "gx", "gy", "gz"], fs_hz=50.0, window_duration_s=2.0, stride_s=0.5, horizon_s=1.0)
    assert wds.x.ndim == 3 and wds.x.shape[1:] == (100, 6)
    assert wds.y.shape == (len(wds.x), 2)
    assert np.all(np.isfinite(wds.y))

    sessions = [
        {"session_id": f"s{u}_{p}", "user_split_id": f"u{u}"}
        for u in range(5)
        for p in ("hand", "pocket")
    ]
    splits = split_sessions_by_group(sessions, group_key="user_split_id", seed=42)
    assert check_split_leakage(splits["train"], splits["val"], splits["test"]) == []
    assert len(splits["train"]) > 0 and len(splits["val"]) > 0 and len(splits["test"]) > 0


def test_oxiod_syn_adapter_headerless_units_and_resampling() -> None:
    from indoor_nav.data.loaders import adapt_oxiod_syn_dataframes

    n = 1000  # 10 s at 100 Hz
    imu = np.zeros((n, 16), dtype=float)
    imu[:, 0] = 1.50e11  # simulate Excel-rounded timestamps
    imu[:, 9] = -1.0     # gravity = -1 g along z (CoreMotion flat face-up)
    imu[:, 12] = 0.1     # +0.1 g linear acceleration along z
    imu[:, 13] = 40.0    # 40 uT magnetic field
    gt = np.zeros((n, 9), dtype=float)
    gt[:, 2] = np.linspace(0.0, 5.0, n)
    gt[:, 3] = np.linspace(0.0, 3.0, n)

    canon, gt_df = adapt_oxiod_syn_dataframes(
        pd.DataFrame(imu),
        pd.DataFrame(gt),
        session_id="oxiod_test",
        source_hz=100.0,
        target_rate_hz=50.0,
    )
    assert len(canon) == 500
    assert np.isclose(canon["az"].mean(), 1.1 * 9.80665, atol=1e-3)
    assert np.isclose(canon["lin_az"].mean(), 0.1 * 9.80665, atol=1e-3)
    assert not canon["baro_available"].any()
    assert canon["pressure_hpa"].isna().all()
    assert np.isclose(gt_df["x_m"].iloc[-1], 5.0, atol=0.05)
