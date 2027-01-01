"""Heading estimation using gyroscope integration with quality-gated magnetometer correction."""

from __future__ import annotations

import numpy as np

from indoor_nav.sensors.calibration import check_magnetometer_quality
from indoor_nav.sensors.orientation import (
    estimate_tilt_from_accel,
    tilt_compensated_heading,
    wrap_angle,
)


def estimate_heading_trajectory(
    timestamps_s: np.ndarray,
    accel: np.ndarray,
    gyro: np.ndarray,
    mag: np.ndarray | None = None,
    mag_accuracy: np.ndarray | None = None,
    initial_heading_rad: float = 0.0,
    use_magnetometer_correction: bool = True,
    mag_alpha: float = 0.04,
    gyro_bias_init_samples: int = 50,
    mag_min_norm_ut: float = 20.0,
    mag_max_norm_ut: float = 80.0,
    mag_max_yaw_diff_rad: float = 0.85,
) -> tuple[np.ndarray, np.ndarray]:
    """Estimate per-sample yaw heading (rad) and boolean mask of accepted mag corrections."""
    ts = np.asarray(timestamps_s, dtype=float)
    n = len(ts)
    heading = np.zeros(n, dtype=float)
    mag_used = np.zeros(n, dtype=bool)
    if n == 0:
        return heading, mag_used

    gz = np.nan_to_num(np.asarray(gyro[:, 2], dtype=float), nan=0.0)
    # Estimate gyro z bias only if the initial segment looks nearly stationary
    b_samples = min(n, max(0, gyro_bias_init_samples))
    gz_bias = 0.0
    if b_samples >= 10 and float(np.std(gz[:b_samples])) < 0.05:
        gz_bias = float(np.mean(gz[:b_samples]))

    mag_quality = (
        check_magnetometer_quality(
            mag,
            accuracy=mag_accuracy,
            min_norm_ut=mag_min_norm_ut,
            max_norm_ut=mag_max_norm_ut,
        )
        if (mag is not None and use_magnetometer_correction)
        else np.zeros(n, dtype=bool)
    )

    heading[0] = float(wrap_angle(initial_heading_rad))
    roll_all, pitch_all = estimate_tilt_from_accel(accel[:, 0], accel[:, 1], accel[:, 2])

    for i in range(1, n):
        dt = float(ts[i] - ts[i - 1])
        if dt <= 0 or dt > 0.5 or not np.isfinite(dt):
            dt = 0.0
        yaw_pred = float(wrap_angle(heading[i - 1] + (gz[i] - gz_bias) * dt))

        if mag is not None and mag_quality[i] and np.all(np.isfinite(mag[i])):
            yaw_mag = tilt_compensated_heading(mag[i], float(roll_all[i]), float(pitch_all[i]))
            diff = float(wrap_angle(yaw_mag - yaw_pred))
            if abs(diff) <= mag_max_yaw_diff_rad:
                heading[i] = float(wrap_angle(yaw_pred + mag_alpha * diff))
                mag_used[i] = True
                continue
        heading[i] = yaw_pred

    return heading, mag_used
