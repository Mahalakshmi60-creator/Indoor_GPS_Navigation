# Data Format & Coordinate Conventions

## Coordinate Frame & Units (Internal SI)
- **Local Navigation Frame:** 2D+up frame (`+x` East/right, `+y` North/up, `+z` vertical up).
- **Heading / Yaw:** Radians, `0` along `+x`, positive counter-clockwise toward `+y`, wrapped to `[-pi, pi]`.
- **Acceleration:** `m/s²`
- **Angular Velocity:** `rad/s`
- **Magnetic Field:** `µT` (microtesla)
- **Pressure / Altitude:** `hPa` / `m` (hypsometric conversion in `indoor_nav.sensors.calibration`)
- **Timestamps:** Raw Android logs store monotonic `timestamp_ns`; processed tables store relative `timestamp_s`.

## Raw Event Schema (`sensors.csv` / `sensors.jsonl`)
`timestamp_ns, sensor_type, x, y, z, accuracy, device_id_alias, session_id, sampling_rate_estimate_hz`

## Canonical Processed Schema
`timestamp_s, ax, ay, az, gx, gy, gz, mx, my, mz, pressure_hpa, barometer_altitude_m, accel_available, gyro_available, mag_available, baro_available, mag_accuracy, session_id, user_split_id, placement, building_id, floor_id`

Missing hardware or dropout gaps are stored as `NaN` with explicit boolean `*_available` masks (never silently replaced with zeros).

## Ground Truth Schema (`ground_truth.csv`)
`timestamp_s, x_m, y_m, floor_id, ground_truth_source`
