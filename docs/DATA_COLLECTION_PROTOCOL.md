# Data Collection Protocol (Campus Study)

1. **Participants:** Recruit at least 5 walkers where feasible with informed consent. Do not record names, contact information, audio, or photographs of people.
2. **Devices:** Collect on at least 2 Android phone models where feasible; assign anonymous aliases (e.g., `device_a`, `device_b`).
3. **Placements:** Capture controlled labels: `hand`, `pocket`, and `bag`.
4. **Routes:** Walk repeated corridor loops and multi-floor stair transitions (when barometer is available).
5. **Ground Truth:** Mark floor checkpoints at measured distances (tape/laser rangefinder) and log timestamps or interpolate known constant-speed segments as documented approximations.
6. **Metadata Required:** `session_id`, `user_split_id`, `device_id_alias`, `placement`, `building_id`, `floor_id`, `sampling_rate_estimate_hz`, and notes.
7. **Splitting Rule:** Always split train/val/test by `user_split_id` or `session_id` (never randomly by overlapping sliding windows).
