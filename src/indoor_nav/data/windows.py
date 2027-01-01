"""Sliding-window construction for sequence inertial displacement models."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class WindowDataset:
    """Array container for windowed IMU sequences and 2D displacement targets."""

    x: np.ndarray            # (N, window_len, num_features)
    y: np.ndarray            # (N, 2) local displacement [dx_m, dy_m]
    timestamps_s: np.ndarray # (N,) end timestamp of each input window
    session_ids: list[str]
    feature_names: list[str]
    horizon_s: float


def build_windows(
    df: pd.DataFrame,
    gt_df: pd.DataFrame | None,
    feature_names: list[str],
    fs_hz: float = 50.0,
    window_duration_s: float = 2.0,
    stride_s: float = 0.5,
    horizon_s: float = 1.0,
) -> WindowDataset:
    """Build sliding IMU windows paired with ground-truth 2D displacement over ``horizon_s``.

    When ``gt_df`` is None, target array ``y`` is filled with NaN (inference mode).
    """
    window_len = max(2, int(round(window_duration_s * fs_hz)))
    stride_len = max(1, int(round(stride_s * fs_hz)))
    horizon_len = max(1, int(round(horizon_s * fs_hz)))

    missing = [f for f in feature_names if f not in df.columns]
    if missing:
        raise ValueError(f"Missing required feature columns for windowing: {missing}")

    ts = df["timestamp_s"].to_numpy(dtype=float)
    feats = df[feature_names].to_numpy(dtype=float)
    feats = np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0)
    sid = str(df["session_id"].iloc[0]) if "session_id" in df.columns and len(df) > 0 else "unknown"

    gt_x = gt_y = None
    if gt_df is not None and len(gt_df) >= 2:
        gt_ts = gt_df["timestamp_s"].to_numpy(dtype=float)
        order = np.argsort(gt_ts)
        gt_x = np.interp(ts, gt_ts[order], gt_df["x_m"].to_numpy(dtype=float)[order], left=np.nan, right=np.nan)
        gt_y = np.interp(ts, gt_ts[order], gt_df["y_m"].to_numpy(dtype=float)[order], left=np.nan, right=np.nan)

    xs: list[np.ndarray] = []
    ys: list[np.ndarray] = []
    t_ends: list[float] = []
    sids: list[str] = []

    max_start = len(df) - window_len - (horizon_len if gt_x is not None else 0)
    for start in range(0, max(0, max_start + 1), stride_len):
        end = start + window_len
        if gt_x is not None and gt_y is not None:
            t_idx0 = end - 1
            t_idx1 = t_idx0 + horizon_len
            if not (np.isfinite(gt_x[t_idx0]) and np.isfinite(gt_x[t_idx1]) and np.isfinite(gt_y[t_idx0]) and np.isfinite(gt_y[t_idx1])):
                continue
            target = np.array([gt_x[t_idx1] - gt_x[t_idx0], gt_y[t_idx1] - gt_y[t_idx0]], dtype=float)
        else:
            target = np.array([np.nan, np.nan], dtype=float)

        xs.append(feats[start:end])
        ys.append(target)
        t_ends.append(float(ts[end - 1]))
        sids.append(sid)

    if not xs:
        return WindowDataset(
            x=np.zeros((0, window_len, len(feature_names)), dtype=np.float32),
            y=np.zeros((0, 2), dtype=np.float32),
            timestamps_s=np.zeros((0,), dtype=float),
            session_ids=[],
            feature_names=list(feature_names),
            horizon_s=horizon_s,
        )

    return WindowDataset(
        x=np.stack(xs, axis=0).astype(np.float32),
        y=np.stack(ys, axis=0).astype(np.float32),
        timestamps_s=np.asarray(t_ends, dtype=float),
        session_ids=sids,
        feature_names=list(feature_names),
        horizon_s=horizon_s,
    )


def concat_window_datasets(datasets: list[WindowDataset]) -> WindowDataset:
    """Concatenate compatible WindowDataset objects."""
    non_empty = [d for d in datasets if len(d.x) > 0]
    if not non_empty:
        if not datasets:
            raise ValueError("Cannot concatenate an empty list of WindowDataset objects.")
        ref = datasets[0]
        return WindowDataset(
            x=ref.x[:0],
            y=ref.y[:0],
            timestamps_s=ref.timestamps_s[:0],
            session_ids=[],
            feature_names=list(ref.feature_names),
            horizon_s=ref.horizon_s,
        )
    return WindowDataset(
        x=np.concatenate([d.x for d in non_empty], axis=0),
        y=np.concatenate([d.y for d in non_empty], axis=0),
        timestamps_s=np.concatenate([d.timestamps_s for d in non_empty], axis=0),
        session_ids=[s for d in non_empty for s in d.session_ids],
        feature_names=list(non_empty[0].feature_names),
        horizon_s=non_empty[0].horizon_s,
    )
