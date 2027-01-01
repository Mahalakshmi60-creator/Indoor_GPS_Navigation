"""Dataset loaders and adapters for raw Android logger CSV/JSONL, OxIOD, RoNIN, and RIDI.

No public datasets are redistributed or scraped. Place official dataset files under
``data/raw/<dataset_name>/`` and invoke the corresponding adapter.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from indoor_nav.utils.logging import get_logger

logger = get_logger(__name__)

RAW_REQUIRED_COLUMNS = ["timestamp_ns", "sensor_type", "x", "y", "z"]
CANONICAL_COLUMNS = [
    "timestamp_s",
    "ax",
    "ay",
    "az",
    "gx",
    "gy",
    "gz",
    "mx",
    "my",
    "mz",
    "pressure_hpa",
    "barometer_altitude_m",
    "accel_available",
    "gyro_available",
    "mag_available",
    "baro_available",
    "mag_accuracy",
    "session_id",
    "user_split_id",
    "placement",
    "building_id",
    "floor_id",
]

GROUND_TRUTH_COLUMNS = ["timestamp_s", "x_m", "y_m", "floor_id", "ground_truth_source"]

DATASET_INSTRUCTIONS: dict[str, str] = {
    "oxiod": (
        "OxIOD (Oxford Inertial Odometry Dataset): Obtain from the official Oxford "
        "Department of Computer Science project page (subject to its license), then "
        "place CSV files under data/raw/oxiod/."
    ),
    "ronin": (
        "RoNIN (Robust Neural Inertial Navigation): Request/download from the official "
        "RoNIN project page (Simon Fraser University) and place extracted session "
        "folders (data.hdf5 / info.json) under data/raw/ronin/."
    ),
    "ridi": (
        "RIDI (Robust IMU Double Integration): Obtain from the official project page "
        "and place CSV files under data/raw/ridi/."
    ),
    "android": (
        "Android Sensor Logger: Record a session using the included android-app/ project, "
        "export the session folder (sensors.csv + metadata.json), and place it under "
        "data/raw/android/<session_id>/."
    ),
}


def format_missing_dataset_message(dataset: str, root: str | Path) -> str:
    """Return an actionable message when a dataset directory is missing or empty."""
    note = DATASET_INSTRUCTIONS.get(
        dataset.lower(),
        f"Place raw files for '{dataset}' under {root}.",
    )
    return (
        f"No data found for dataset '{dataset}' at '{Path(root)}'.\n"
        f"{note}\n"
        "For software verification without real data, run: "
        "python -m indoor_nav.cli generate-synthetic --out data/raw/synthetic"
    )


def load_raw_android_session(session_dir: str | Path) -> tuple[pd.DataFrame, dict[str, Any], pd.DataFrame | None]:
    """Load an Android logger session (``sensors.csv`` or ``sensors.jsonl`` + optional ``metadata.json``)."""
    sdir = Path(session_dir)
    if not sdir.exists():
        raise FileNotFoundError(format_missing_dataset_message("android", sdir))

    meta_path = sdir / "metadata.json"
    metadata: dict[str, Any] = {}
    if meta_path.exists():
        with meta_path.open("r", encoding="utf-8") as fh:
            metadata = json.load(fh)

    csv_path = sdir / "sensors.csv"
    jsonl_path = sdir / "sensors.jsonl"
    if csv_path.exists():
        raw_df = pd.read_csv(csv_path)
    elif jsonl_path.exists():
        records = []
        with jsonl_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    records.append(json.loads(line))
        raw_df = pd.DataFrame(records)
    else:
        raise FileNotFoundError(
            f"Expected sensors.csv or sensors.jsonl in {sdir}. "
            + format_missing_dataset_message("android", sdir)
        )

    gt_path = sdir / "ground_truth.csv"
    gt_df = pd.read_csv(gt_path) if gt_path.exists() else None
    return raw_df, metadata, gt_df


def load_canonical_session(path: str | Path) -> pd.DataFrame:
    """Load a canonical synchronized CSV session table."""
    csv_path = Path(path)
    if not csv_path.exists():
        raise FileNotFoundError(f"Canonical session file not found: {csv_path}")
    return pd.read_csv(csv_path)


def discover_sessions(raw_dir: str | Path) -> list[dict[str, Any]]:
    """Discover supported sessions inside ``data/raw/`` without failing on missing datasets."""
    root = Path(raw_dir)
    if not root.exists():
        logger.warning("Raw data directory does not exist: %s", root)
        return []

    sessions: list[dict[str, Any]] = []
    for meta_file in sorted(root.rglob("sensors.csv")):
        sdir = meta_file.parent
        sessions.append({"adapter": "android", "path": sdir, "session_id": sdir.name})
    for meta_file in sorted(root.rglob("sensors.jsonl")):
        sdir = meta_file.parent
        if not (sdir / "sensors.csv").exists():
            sessions.append({"adapter": "android", "path": sdir, "session_id": sdir.name})
    for csv_file in sorted(root.rglob("canonical_*.csv")):
        sessions.append({"adapter": "canonical", "path": csv_file, "session_id": csv_file.stem})

    for ds_name in ("oxiod", "ronin", "ridi"):
        ds_dir = root / ds_name
        if ds_dir.exists():
            files = sorted(
                p for p in ds_dir.rglob("*") if p.suffix.lower() in {".csv", ".txt", ".hdf5", ".h5"}
            )
            for f in files:
                sessions.append({"adapter": ds_name, "path": f, "session_id": f.stem})
    return sessions


def adapt_oxiod_csv(path: str | Path, session_id: str | None = None, placement: str = "hand") -> tuple[pd.DataFrame, pd.DataFrame | None]:
    """Adapt an OxIOD IMU/vicon CSV file into canonical format + optional ground truth."""
    fpath = Path(path)
    if not fpath.exists():
        raise FileNotFoundError(format_missing_dataset_message("oxiod", fpath.parent))
    df = pd.read_csv(fpath)
    sid = session_id or fpath.stem

    col_map = {c.lower().strip(): c for c in df.columns}

    def _get(candidates: list[str]) -> np.ndarray:
        for cand in candidates:
            if cand in col_map:
                return pd.to_numeric(df[col_map[cand]], errors="coerce").to_numpy(dtype=float)
        return np.full(len(df), np.nan, dtype=float)

    t_s = _get(["time", "timestamp_s", "timestamp", "t"])
    if np.all(np.isnan(t_s)):
        t_s = np.arange(len(df), dtype=float) * 0.01
    elif np.nanmax(t_s) > 1e6:
        t_s = (t_s - t_s[0]) * 1e-9
    else:
        t_s = t_s - np.nanmin(t_s)

    ax = _get(["user_acc_x", "ax", "acc_x"])
    ay = _get(["user_acc_y", "ay", "acc_y"])
    az = _get(["user_acc_z", "az", "acc_z"])
    gx = _get(["gyro_x", "gx", "gyroscope_x"])
    gy = _get(["gyro_y", "gy", "gyroscope_y"])
    gz = _get(["gyro_z", "gz", "gyroscope_z"])
    mx = _get(["mag_x", "mx", "magnetometer_x"])
    my = _get(["mag_y", "my", "magnetometer_y"])
    mz = _get(["mag_z", "mz", "magnetometer_z"])

    canonical = pd.DataFrame(
        {
            "timestamp_s": t_s,
            "ax": ax,
            "ay": ay,
            "az": az,
            "gx": gx,
            "gy": gy,
            "gz": gz,
            "mx": mx,
            "my": my,
            "mz": mz,
            "pressure_hpa": np.nan,
            "barometer_altitude_m": np.nan,
            "accel_available": np.isfinite(ax) & np.isfinite(ay) & np.isfinite(az),
            "gyro_available": np.isfinite(gx) & np.isfinite(gy) & np.isfinite(gz),
            "mag_available": np.isfinite(mx) & np.isfinite(my) & np.isfinite(mz),
            "baro_available": False,
            "mag_accuracy": np.nan,
            "session_id": sid,
            "user_split_id": f"oxiod_{sid.split('_')[0]}",
            "placement": placement,
            "building_id": "oxiod",
            "floor_id": 0,
        }
    )

    gt_x = _get(["pos_x", "x_m", "tx", "x"])
    gt_y = _get(["pos_y", "y_m", "ty", "y"])
    gt_df = None
    if np.any(np.isfinite(gt_x)) and np.any(np.isfinite(gt_y)):
        gt_df = pd.DataFrame(
            {
                "timestamp_s": t_s,
                "x_m": gt_x,
                "y_m": gt_y,
                "floor_id": 0,
                "ground_truth_source": "oxiod_adapter",
            }
        )
    return canonical, gt_df


def adapt_ronin_session(session_dir: str | Path) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    """Adapt a RoNIN session folder (``data.hdf5`` + ``info.json``) when ``h5py`` is installed."""
    sdir = Path(session_dir)
    h5_path = sdir / "data.hdf5"
    if not h5_path.exists():
        raise FileNotFoundError(format_missing_dataset_message("ronin", sdir))
    try:
        import h5py  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "Reading RoNIN HDF5 files requires 'h5py'. Install it with: pip install h5py"
        ) from exc

    info: dict[str, Any] = {}
    info_path = sdir / "info.json"
    if info_path.exists():
        with info_path.open("r", encoding="utf-8") as fh:
            info = json.load(fh)

    with h5py.File(h5_path, "r") as f:
        ts = np.asarray(f["synced/time"], dtype=float)
        ts = ts - ts[0]
        acc = np.asarray(f["synced/acce"], dtype=float)
        gyro = np.asarray(f["synced/gyro"], dtype=float)
        mag = np.asarray(f["synced/magnet"], dtype=float) if "synced/magnet" in f else np.full_like(acc, np.nan)
        pos = np.asarray(f["pose/tango_pos"], dtype=float) if "pose/tango_pos" in f else None

    sid = sdir.name
    canonical = pd.DataFrame(
        {
            "timestamp_s": ts,
            "ax": acc[:, 0],
            "ay": acc[:, 1],
            "az": acc[:, 2],
            "gx": gyro[:, 0],
            "gy": gyro[:, 1],
            "gz": gyro[:, 2],
            "mx": mag[:, 0],
            "my": mag[:, 1],
            "mz": mag[:, 2],
            "pressure_hpa": np.nan,
            "barometer_altitude_m": np.nan,
            "accel_available": np.all(np.isfinite(acc), axis=1),
            "gyro_available": np.all(np.isfinite(gyro), axis=1),
            "mag_available": np.all(np.isfinite(mag), axis=1),
            "baro_available": False,
            "mag_accuracy": np.nan,
            "session_id": sid,
            "user_split_id": str(info.get("device", f"ronin_{sid}")),
            "placement": str(info.get("placement", "unknown")),
            "building_id": "ronin",
            "floor_id": 0,
        }
    )
    gt_df = None
    if pos is not None and pos.shape[0] == len(ts):
        gt_df = pd.DataFrame(
            {
                "timestamp_s": ts,
                "x_m": pos[:, 0],
                "y_m": pos[:, 1],
                "floor_id": 0,
                "ground_truth_source": "ronin_tango",
            }
        )
    return canonical, gt_df


def adapt_ridi_csv(path: str | Path, session_id: str | None = None) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    """Adapt a RIDI CSV file into canonical format + optional ground truth."""
    fpath = Path(path)
    if not fpath.exists():
        raise FileNotFoundError(format_missing_dataset_message("ridi", fpath.parent))
    canonical, gt_df = adapt_oxiod_csv(fpath, session_id=session_id or fpath.stem, placement="unknown")
    canonical["building_id"] = "ridi"
    if gt_df is not None:
        gt_df["ground_truth_source"] = "ridi_adapter"
    return canonical, gt_df


def adapt_oxiod_syn_dataframes(
    imu_df: pd.DataFrame,
    gt_raw_df: pd.DataFrame,
    session_id: str,
    user_split_id: str = "oxiod_user_1",
    placement: str = "handheld",
    device_id_alias: str = "oxiod_iphone7p",
    building_id: str = "oxiod_vicon",
    floor_id: int = 0,
    source_hz: float = 100.0,
    target_rate_hz: float = 50.0,
    gt_source: str = "oxiod_vicon",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Adapt headerless OxIOD 2.0 ``syn/imu*.csv`` (16 cols) + ``vi*/tango*.csv`` (9 cols).

    OxIOD 2.0 ``syn/imu*.csv`` columns (100 Hz, iOS CoreMotion convention):
        0: timestamp (note: Excel-rounded to 1.50E+11 in several official Vicon subsets)
        1..3: attitude (roll, pitch, yaw in rad)
        4..6: rotation rate / gyro (rad/s)
        7..9: gravity vector (g; points downward in CoreMotion)
        10..12: user linear acceleration (g)
        13..15: magnetic field (uT)

    OxIOD ``syn/vi*.csv`` / ``tango*.csv`` columns:
        0: timestamp, 1: frame_id/timestamp, 2..4: position (x, y, z in m), 5..8: quaternion.
    """
    if imu_df.shape[1] < 16 or gt_raw_df.shape[1] < 5:
        raise ValueError(
            f"Unexpected OxIOD shapes for {session_id}: imu={imu_df.shape}, gt={gt_raw_df.shape}"
        )

    gravity_mps2 = 9.80665
    imu = imu_df.apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    gt_arr = gt_raw_df.apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)

    # Check whether col 0 timestamps are strictly monotonic and unrounded; otherwise use source_hz.
    t_col = imu[:, 0]
    if (
        len(t_col) > 2
        and np.all(np.isfinite(t_col))
        and float(t_col[-1] - t_col[0]) > 1.0
        and np.all(np.diff(t_col) >= 0)
        and np.mean(np.diff(t_col) > 0) > 0.90
    ):
        t_imu = t_col - t_col[0]
        # Avoid tiny duplicate timestamps from rounding
        if np.any(np.diff(t_imu) <= 0):
            t_imu = np.arange(len(imu), dtype=float) / float(source_hz)
    else:
        t_imu = np.arange(len(imu), dtype=float) / float(source_hz)

    duration_s = float(t_imu[-1])
    if duration_s <= 0.5:
        raise ValueError(f"OxIOD session {session_id} duration too short: {duration_s:.3f}s")

    # Map GT onto same relative duration (exact 1:1 when lengths match).
    if len(gt_arr) == len(imu):
        t_gt_src = t_imu
    else:
        t_gt_src = np.linspace(0.0, duration_s, len(gt_arr))

    # Build uniform target grid at target_rate_hz (default 50 Hz)
    dt = 1.0 / float(target_rate_hz)
    t_target = np.arange(0.0, duration_s + 1e-9, dt, dtype=float)

    def _interp_cols(src_t: np.ndarray, mat: np.ndarray) -> np.ndarray:
        out = np.empty((len(t_target), mat.shape[1]), dtype=float)
        for j in range(mat.shape[1]):
            col = mat[:, j]
            valid = np.isfinite(src_t) & np.isfinite(col)
            if np.sum(valid) < 2:
                out[:, j] = np.nan
            else:
                out[:, j] = np.interp(t_target, src_t[valid], col[valid])
        return out

    # Convert units to SI and match Android proper-acceleration sign (flat face-up -> az ~ +9.81 m/s^2).
    att = imu[:, 1:4]
    gyro = imu[:, 4:7]
    grav_g = imu[:, 7:10]
    lin_acc_g = imu[:, 10:13]
    mag = imu[:, 13:16]

    proper_acc = (lin_acc_g - grav_g) * gravity_mps2
    lin_acc = lin_acc_g * gravity_mps2

    proper_acc_t = _interp_cols(t_imu, proper_acc)
    lin_acc_t = _interp_cols(t_imu, lin_acc)
    gyro_t = _interp_cols(t_imu, gyro)
    mag_t = _interp_cols(t_imu, mag)
    att_t = _interp_cols(t_imu, att)
    gt_xy_t = _interp_cols(t_gt_src, gt_arr[:, 2:4])

    # Wrap yaw to [-pi, pi]
    yaw_rad = (att_t[:, 2] + np.pi) % (2.0 * np.pi) - np.pi

    canonical = pd.DataFrame(
        {
            "timestamp_s": t_target,
            "ax": proper_acc_t[:, 0],
            "ay": proper_acc_t[:, 1],
            "az": proper_acc_t[:, 2],
            "gx": gyro_t[:, 0],
            "gy": gyro_t[:, 1],
            "gz": gyro_t[:, 2],
            "mx": mag_t[:, 0],
            "my": mag_t[:, 1],
            "mz": mag_t[:, 2],
            "pressure_hpa": np.nan,
            "barometer_altitude_m": np.nan,
            "accel_available": np.all(np.isfinite(proper_acc_t), axis=1),
            "gyro_available": np.all(np.isfinite(gyro_t), axis=1),
            "mag_available": np.all(np.isfinite(mag_t), axis=1),
            "baro_available": False,
            "mag_accuracy": np.nan,
            "roll_rad": att_t[:, 0],
            "pitch_rad": att_t[:, 1],
            "yaw_rad": yaw_rad,
            "lin_ax": lin_acc_t[:, 0],
            "lin_ay": lin_acc_t[:, 1],
            "lin_az": lin_acc_t[:, 2],
            "accel_norm": np.linalg.norm(proper_acc_t, axis=1),
            "lin_accel_norm": np.linalg.norm(lin_acc_t, axis=1),
            "gyro_norm": np.linalg.norm(gyro_t, axis=1),
            "yaw_sin": np.sin(yaw_rad),
            "yaw_cos": np.cos(yaw_rad),
            "session_id": session_id,
            "user_split_id": user_split_id,
            "placement": placement,
            "building_id": building_id,
            "floor_id": int(floor_id),
        }
    )

    gt_df = pd.DataFrame(
        {
            "timestamp_s": t_target,
            "x_m": gt_xy_t[:, 0],
            "y_m": gt_xy_t[:, 1],
            "floor_id": int(floor_id),
            "ground_truth_source": gt_source,
        }
    )
    return canonical, gt_df
