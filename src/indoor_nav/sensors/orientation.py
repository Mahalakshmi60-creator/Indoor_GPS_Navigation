"""Orientation estimation, angle wrapping, and device-to-navigation frame transforms.

Coordinate conventions (documented in docs/DATA_FORMAT.md):
- Navigation frame: local ENU-like 2D+up frame where +x is East/right, +y is North/up, +z is vertical up.
- Heading (yaw): radians, 0 along +x (East), positive counter-clockwise toward +y (North),
  wrapped to [-pi, pi].
- Quaternions: scalar-last [qx, qy, qz, qw] (matching Android Sensor.TYPE_ROTATION_VECTOR).
"""

from __future__ import annotations

import numpy as np


def wrap_angle(angle_rad: np.ndarray | float) -> np.ndarray | float:
    """Wrap angle(s) in radians into [-pi, pi]."""
    wrapped = (np.asarray(angle_rad, dtype=float) + np.pi) % (2.0 * np.pi) - np.pi
    if np.ndim(angle_rad) == 0:
        return float(wrapped)
    return wrapped


def quat_to_rotation_matrix(quat: np.ndarray) -> np.ndarray:
    """Convert scalar-last quaternion [qx, qy, qz, qw] to a 3x3 rotation matrix."""
    q = np.asarray(quat, dtype=float)
    norm = np.linalg.norm(q)
    if norm < 1e-12 or not np.isfinite(norm):
        return np.eye(3, dtype=float)
    qx, qy, qz, qw = q / norm
    return np.array(
        [
            [1.0 - 2.0 * (qy * qy + qz * qz), 2.0 * (qx * qy - qz * qw), 2.0 * (qx * qz + qy * qw)],
            [2.0 * (qx * qy + qz * qw), 1.0 - 2.0 * (qx * qx + qz * qz), 2.0 * (qy * qz - qx * qw)],
            [2.0 * (qx * qz - qy * qw), 2.0 * (qy * qz + qx * qw), 1.0 - 2.0 * (qx * qx + qy * qy)],
        ],
        dtype=float,
    )


def euler_to_rotation_matrix(roll_rad: float, pitch_rad: float, yaw_rad: float) -> np.ndarray:
    """Build ZYX rotation matrix mapping body frame vectors to navigation frame."""
    cr, sr = np.cos(roll_rad), np.sin(roll_rad)
    cp, sp = np.cos(pitch_rad), np.sin(pitch_rad)
    cy, sy = np.cos(yaw_rad), np.sin(yaw_rad)
    rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]])
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]])
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]])
    return rz @ ry @ rx


def estimate_tilt_from_accel(ax: np.ndarray, ay: np.ndarray, az: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Estimate roll and pitch (rad) from gravity-dominated acceleration."""
    ax = np.asarray(ax, dtype=float)
    ay = np.asarray(ay, dtype=float)
    az = np.asarray(az, dtype=float)
    roll = np.arctan2(ay, az)
    pitch = np.arctan2(-ax, np.sqrt(ay * ay + az * az) + 1e-12)
    return roll, pitch


def complementary_orientation(
    timestamps_s: np.ndarray,
    accel: np.ndarray,
    gyro: np.ndarray,
    mag: np.ndarray | None = None,
    mag_valid: np.ndarray | None = None,
    alpha_tilt: float = 0.98,
    alpha_mag: float = 0.04,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fallback complementary filter returning (roll, pitch, yaw) in radians.

    Args:
        timestamps_s: Monotonic timestamps in seconds, shape (N,).
        accel: Accelerometer readings [ax, ay, az] in m/s^2, shape (N, 3).
        gyro: Gyroscope readings [gx, gy, gz] in rad/s, shape (N, 3).
        mag: Optional magnetometer readings [mx, my, mz] in uT, shape (N, 3).
        mag_valid: Optional boolean mask of shape (N,) indicating acceptable magnetometer samples.
        alpha_tilt: High-pass gyro weight for roll/pitch complementary blend.
        alpha_mag: Correction weight toward tilt-compensated magnetometer yaw.
    """
    n = len(timestamps_s)
    roll = np.zeros(n, dtype=float)
    pitch = np.zeros(n, dtype=float)
    yaw = np.zeros(n, dtype=float)
    if n == 0:
        return roll, pitch, yaw

    r0, p0 = estimate_tilt_from_accel(accel[0, 0], accel[0, 1], accel[0, 2])
    roll[0] = float(r0)
    pitch[0] = float(p0)
    yaw[0] = 0.0
    if mag is not None and np.all(np.isfinite(mag[0])):
        if mag_valid is None or bool(mag_valid[0]):
            yaw[0] = tilt_compensated_heading(mag[0], roll[0], pitch[0])

    for i in range(1, n):
        dt = float(timestamps_s[i] - timestamps_s[i - 1])
        if dt <= 0 or dt > 0.5 or not np.isfinite(dt):
            dt = 0.0
        gx, gy, gz = gyro[i]
        if not np.all(np.isfinite([gx, gy, gz])):
            gx = gy = gz = 0.0

        r_pred = roll[i - 1] + gx * dt
        p_pred = pitch[i - 1] + gy * dt
        y_pred = float(wrap_angle(yaw[i - 1] + gz * dt))

        if np.all(np.isfinite(accel[i])):
            r_acc, p_acc = estimate_tilt_from_accel(accel[i, 0], accel[i, 1], accel[i, 2])
            roll[i] = float(wrap_angle(alpha_tilt * r_pred + (1.0 - alpha_tilt) * r_acc))
            pitch[i] = float(wrap_angle(alpha_tilt * p_pred + (1.0 - alpha_tilt) * p_acc))
        else:
            roll[i] = float(wrap_angle(r_pred))
            pitch[i] = float(wrap_angle(p_pred))

        use_mag = (
            mag is not None
            and np.all(np.isfinite(mag[i]))
            and (mag_valid is None or bool(mag_valid[i]))
        )
        if use_mag and mag is not None:
            y_mag = tilt_compensated_heading(mag[i], roll[i], pitch[i])
            diff = float(wrap_angle(y_mag - y_pred))
            yaw[i] = float(wrap_angle(y_pred + alpha_mag * diff))
        else:
            yaw[i] = y_pred

    return roll, pitch, yaw


def tilt_compensated_heading(mag_vec: np.ndarray, roll_rad: float, pitch_rad: float) -> float:
    """Compute yaw heading in radians from a 3-axis magnetometer vector and tilt angles.

    Returns angle in [-pi, pi] using the local ENU convention (0 = +x East, +pi/2 = +y North).
    """
    mx, my, mz = float(mag_vec[0]), float(mag_vec[1]), float(mag_vec[2])
    cr, sr = np.cos(roll_rad), np.sin(roll_rad)
    cp, sp = np.cos(pitch_rad), np.sin(pitch_rad)

    mx_h = mx * cp + mz * sp
    my_h = mx * sr * sp + my * cr - mz * sr * cp
    # Standard magnetic north azimuth converted to ENU counter-clockwise yaw
    azimuth = np.arctan2(-mx_h, my_h)
    return float(wrap_angle(np.pi / 2.0 - azimuth))


def rotate_vectors_to_nav(
    vectors: np.ndarray,
    roll_rad: np.ndarray,
    pitch_rad: np.ndarray,
    yaw_rad: np.ndarray,
) -> np.ndarray:
    """Rotate (N, 3) body-frame vectors into the navigation frame."""
    vecs = np.asarray(vectors, dtype=float)
    out = np.full_like(vecs, np.nan, dtype=float)
    for i in range(len(vecs)):
        if np.all(np.isfinite(vecs[i])) and np.isfinite(roll_rad[i]) and np.isfinite(pitch_rad[i]) and np.isfinite(yaw_rad[i]):
            rot = euler_to_rotation_matrix(float(roll_rad[i]), float(pitch_rad[i]), float(yaw_rad[i]))
            out[i] = rot @ vecs[i]
    return out


def remove_gravity_from_accel(
    accel_body: np.ndarray,
    roll_rad: np.ndarray,
    pitch_rad: np.ndarray,
    gravity_mps2: float = 9.80665,
) -> np.ndarray:
    """Subtract the expected gravity vector in the body frame to estimate linear acceleration."""
    g_body = np.stack(
        [
            -gravity_mps2 * np.sin(pitch_rad),
            gravity_mps2 * np.sin(roll_rad) * np.cos(pitch_rad),
            gravity_mps2 * np.cos(roll_rad) * np.cos(pitch_rad),
        ],
        axis=1,
    )
    return np.asarray(accel_body, dtype=float) - g_body
