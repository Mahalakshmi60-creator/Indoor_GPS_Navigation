"""Deterministic synthetic indoor-walk generator STRICTLY for software testing and demos.

All generated files are explicitly tagged ``is_synthetic_demo: true`` and
``ground_truth_source: synthetic_generator`` so they are never confused with real evidence.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def generate_synthetic_walk(
    session_id: str = "synth_01",
    user_split_id: str = "synth_user_1",
    placement: str = "hand",
    building_id: str = "synth_building",
    seed: int = 42,
    fs_hz: float = 50.0,
    step_freq_hz: float = 1.8,
    stride_length_m: float = 0.72,
    waypoints: list[tuple[float, float]] | None = None,
    include_barometer: bool = True,
    floor_change_at_s: float | None = None,
    mag_disturbance_window_s: tuple[float, float] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Generate a synthetic raw sensor session (event-level) + ground truth + metadata.

    Default route is an indoor rectangular corridor loop starting at (2, 2) m.
    """
    rng = np.random.default_rng(seed)
    if waypoints is None:
        waypoints = [(2.0, 2.0), (14.0, 2.0), (14.0, 10.0), (2.0, 10.0), (2.0, 2.0)]

    speed_mps = step_freq_hz * stride_length_m
    seg_vecs = [np.array(waypoints[i + 1]) - np.array(waypoints[i]) for i in range(len(waypoints) - 1)]
    seg_lens = [float(np.linalg.norm(v)) for v in seg_vecs]
    seg_durations = [L / speed_mps for L in seg_lens]
    total_duration = float(sum(seg_durations))

    dt = 1.0 / fs_hz
    t = np.arange(0.0, total_duration, dt, dtype=float)
    n = len(t)

    x_gt = np.zeros(n, dtype=float)
    y_gt = np.zeros(n, dtype=float)
    yaw_gt = np.zeros(n, dtype=float)
    floor_gt = np.zeros(n, dtype=int)

    cum_t = np.cumsum([0.0] + seg_durations)
    for i, ti in enumerate(t):
        seg_idx = min(len(seg_vecs) - 1, int(np.searchsorted(cum_t, ti, side="right") - 1))
        local_t = ti - cum_t[seg_idx]
        frac = np.clip(local_t / max(seg_durations[seg_idx], 1e-9), 0.0, 1.0)
        pos = np.array(waypoints[seg_idx]) + frac * seg_vecs[seg_idx]
        x_gt[i] = pos[0]
        y_gt[i] = pos[1]
        yaw_gt[i] = float(np.arctan2(seg_vecs[seg_idx][1], seg_vecs[seg_idx][0]))
        if floor_change_at_s is not None and ti >= floor_change_at_s:
            floor_gt[i] = 1

    # Unwrap yaw for smooth angular velocity
    yaw_unwrapped = np.unwrap(yaw_gt)
    gz = np.gradient(yaw_unwrapped, dt)
    # Add realistic gyro bias and noise
    gyro_bias = rng.normal(0.0, 0.008, size=3)
    gx = rng.normal(0.0, 0.015, size=n) + gyro_bias[0]
    gy = rng.normal(0.0, 0.015, size=n) + gyro_bias[1]
    gz_noisy = gz + rng.normal(0.0, 0.02, size=n) + gyro_bias[2]

    # Vertical walking oscillation creating crisp steps around g = 9.80665 m/s^2
    phase = 2.0 * np.pi * step_freq_hz * t
    step_amp = 2.6 if placement == "hand" else (3.1 if placement == "pocket" else 2.2)
    az = 9.80665 + step_amp * np.sin(phase) + 0.35 * np.sin(2.0 * phase) + rng.normal(0.0, 0.18, size=n)
    ax = 0.7 * np.cos(phase) + rng.normal(0.0, 0.18, size=n)
    ay = 0.5 * np.sin(phase / 2.0) + rng.normal(0.0, 0.15, size=n)

    # Magnetometer (45 uT horizontal field pointing North/+y in nav frame)
    b_norm = 45.0
    mx = b_norm * np.sin(yaw_gt) + rng.normal(0.0, 0.6, size=n)
    my = b_norm * np.cos(yaw_gt) + rng.normal(0.0, 0.6, size=n)
    mz = -22.0 + rng.normal(0.0, 0.6, size=n)
    mag_acc = np.full(n, 3, dtype=int)
    if mag_disturbance_window_s is not None:
        d0, d1 = mag_disturbance_window_s
        dist = (t >= d0) & (t <= d1)
        mx[dist] += 65.0
        my[dist] -= 40.0
        mag_acc[dist] = 1

    # Assemble raw event-level records (monotonic ns clock starting at 1e12)
    t_ns = (1_000_000_000_000 + np.round(t * 1e9)).astype(np.int64)
    chunks = [
        pd.DataFrame(
            {
                "timestamp_ns": t_ns,
                "sensor_type": "accelerometer",
                "x": ax,
                "y": ay,
                "z": az,
                "accuracy": 3,
                "device_id_alias": f"synth_{placement}",
                "session_id": session_id,
                "sampling_rate_estimate_hz": fs_hz,
            }
        ),
        pd.DataFrame(
            {
                "timestamp_ns": t_ns + 1_000,
                "sensor_type": "gyroscope",
                "x": gx,
                "y": gy,
                "z": gz_noisy,
                "accuracy": 3,
                "device_id_alias": f"synth_{placement}",
                "session_id": session_id,
                "sampling_rate_estimate_hz": fs_hz,
            }
        ),
        pd.DataFrame(
            {
                "timestamp_ns": t_ns + 2_000,
                "sensor_type": "magnetometer",
                "x": mx,
                "y": my,
                "z": mz,
                "accuracy": mag_acc,
                "device_id_alias": f"synth_{placement}",
                "session_id": session_id,
                "sampling_rate_estimate_hz": fs_hz,
            }
        ),
    ]

    if include_barometer:
        step_idx = np.arange(0, n, 5)  # 10 Hz barometer
        alt_true = floor_gt[step_idx].astype(float) * 3.2
        pressure = 1013.25 * np.power(1.0 - alt_true / 44330.0, 1.0 / 0.190294957)
        pressure += rng.normal(0.0, 0.03, size=len(step_idx))
        chunks.append(
            pd.DataFrame(
                {
                    "timestamp_ns": t_ns[step_idx] + 3_000,
                    "sensor_type": "barometer",
                    "x": pressure,
                    "y": np.nan,
                    "z": np.nan,
                    "accuracy": 3,
                    "device_id_alias": f"synth_{placement}",
                    "session_id": session_id,
                    "sampling_rate_estimate_hz": fs_hz / 5.0,
                }
            )
        )

    raw_df = pd.concat(chunks, ignore_index=True).sort_values("timestamp_ns").reset_index(drop=True)
    gt_df = pd.DataFrame(
        {
            "timestamp_s": t,
            "x_m": x_gt,
            "y_m": y_gt,
            "floor_id": floor_gt,
            "ground_truth_source": "synthetic_generator",
        }
    )
    metadata: dict[str, Any] = {
        "session_id": session_id,
        "user_split_id": user_split_id,
        "placement": placement,
        "building_id": building_id,
        "floor_id": 0,
        "device_id_alias": f"synth_{placement}",
        "target_rate_hz": fs_hz,
        "has_barometer": include_barometer,
        "is_synthetic_demo": True,
        "note": "SYNTHETIC SOFTWARE-TEST FIXTURE — NOT REAL EXPERIMENTAL DATA.",
    }
    return raw_df, gt_df, metadata


def write_synthetic_dataset(out_dir: str | Path, num_users: int = 4, seed: int = 42) -> list[Path]:
    """Write multiple synthetic sessions across users and placements for pipeline smoke tests."""
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    placements = ["hand", "pocket", "bag"]
    written: list[Path] = []
    idx = 0
    for u in range(num_users):
        for p_idx, placement in enumerate(placements[:2] if u % 2 == 1 else placements):
            sid = f"synth_u{u+1}_{placement}"
            sdir = root / sid
            sdir.mkdir(parents=True, exist_ok=True)
            scale = 1.0 + 0.08 * (u - 1)
            wps = [
                (2.0, 2.0),
                (2.0 + 12.0 * scale, 2.0),
                (2.0 + 12.0 * scale, 2.0 + 8.0 * scale),
                (2.0, 2.0 + 8.0 * scale),
                (2.0, 2.0),
            ]
            raw_df, gt_df, meta = generate_synthetic_walk(
                session_id=sid,
                user_split_id=f"synth_user_{u+1}",
                placement=placement,
                seed=seed + idx,
                waypoints=wps,
                stride_length_m=0.68 + 0.05 * u,
                step_freq_hz=1.7 + 0.08 * p_idx,
                include_barometer=(p_idx != 2),
                floor_change_at_s=18.0 if (u == 0 and p_idx == 0) else None,
                mag_disturbance_window_s=(8.0, 12.0) if (u == 0 and p_idx == 0) else None,
            )
            raw_df.to_csv(sdir / "sensors.csv", index=False)
            gt_df.to_csv(sdir / "ground_truth.csv", index=False)
            with (sdir / "metadata.json").open("w", encoding="utf-8") as fh:
                json.dump(meta, fh, indent=2)
            written.append(sdir)
            idx += 1
    return written
