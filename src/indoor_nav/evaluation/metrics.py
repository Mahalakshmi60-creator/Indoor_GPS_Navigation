"""Standard indoor localization metrics: ATE, RTE, final position error, and PDR errors."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from indoor_nav.evaluation.alignment import align_trajectory


def compute_ate(est_xy: np.ndarray, gt_xy: np.ndarray) -> dict[str, float]:
    """Compute Absolute Trajectory Error (m) statistics on aligned (N, 2) trajectories."""
    errs = np.linalg.norm(np.asarray(est_xy, dtype=float) - np.asarray(gt_xy, dtype=float), axis=1)
    finite = errs[np.isfinite(errs)]
    if len(finite) == 0:
        return {"rmse_m": float("nan"), "mean_m": float("nan"), "median_m": float("nan"), "max_m": float("nan")}
    return {
        "rmse_m": float(np.sqrt(np.mean(finite ** 2))),
        "mean_m": float(np.mean(finite)),
        "median_m": float(np.median(finite)),
        "max_m": float(np.max(finite)),
    }


def compute_rte(
    timestamps_s: np.ndarray,
    est_xy: np.ndarray,
    gt_xy: np.ndarray,
    window_s: float = 10.0,
) -> float:
    """Compute Relative Trajectory Error RMSE (m) over sliding intervals of length ``window_s``."""
    ts = np.asarray(timestamps_s, dtype=float)
    est = np.asarray(est_xy, dtype=float)
    gt = np.asarray(gt_xy, dtype=float)
    if len(ts) < 2 or float(ts[-1] - ts[0]) < window_s:
        return float("nan")

    sq_errs: list[float] = []
    j = 0
    for i in range(len(ts)):
        target_t = ts[i] + window_s
        while j < len(ts) and ts[j] < target_t:
            j += 1
        if j >= len(ts):
            break
        d_est = est[j] - est[i]
        d_gt = gt[j] - gt[i]
        diff = d_est - d_gt
        if np.all(np.isfinite(diff)):
            sq_errs.append(float(np.dot(diff, diff)))
    if not sq_errs:
        return float("nan")
    return float(np.sqrt(np.mean(sq_errs)))


def evaluate_trajectory(
    est_df: pd.DataFrame,
    gt_df: pd.DataFrame | None,
    align_mode: str = "origin_yaw",
    rte_windows_s: list[float] | None = None,
) -> dict[str, Any]:
    """Evaluate estimated trajectory against ground truth. Never invents metrics without GT."""
    rte_windows_s = rte_windows_s or [5.0, 10.0, 20.0]
    if gt_df is None or len(gt_df) < 2 or len(est_df) < 2:
        return {
            "ground_truth_available": False,
            "align_mode": align_mode,
            "ate": None,
            "rte_m": None,
            "final_position_error_m": None,
            "note": "Ground truth unavailable; metrics intentionally omitted.",
        }

    gt_ts = gt_df["timestamp_s"].to_numpy(dtype=float)
    order = np.argsort(gt_ts)
    gt_ts = gt_ts[order]
    gt_x_raw = gt_df["x_m"].to_numpy(dtype=float)[order]
    gt_y_raw = gt_df["y_m"].to_numpy(dtype=float)[order]

    est_ts = est_df["timestamp_s"].to_numpy(dtype=float)
    est_x = est_df["x_m"].to_numpy(dtype=float)
    est_y = est_df["y_m"].to_numpy(dtype=float)

    mask = (est_ts >= gt_ts[0]) & (est_ts <= gt_ts[-1]) & np.isfinite(est_x) & np.isfinite(est_y)
    if np.sum(mask) < 2:
        return {
            "ground_truth_available": False,
            "align_mode": align_mode,
            "ate": None,
            "rte_m": None,
            "final_position_error_m": None,
            "note": "Insufficient overlapping timestamps between estimate and ground truth.",
        }

    ts = est_ts[mask]
    est_xy = np.column_stack([est_x[mask], est_y[mask]])
    gt_xy = np.column_stack([np.interp(ts, gt_ts, gt_x_raw), np.interp(ts, gt_ts, gt_y_raw)])

    aligned_est, transform = align_trajectory(est_xy, gt_xy, mode=align_mode)
    ate = compute_ate(aligned_est, gt_xy)
    rte = {f"{int(w)}s": compute_rte(ts, aligned_est, gt_xy, window_s=float(w)) for w in rte_windows_s}
    final_err = float(np.linalg.norm(aligned_est[-1] - gt_xy[-1]))
    gt_len = float(np.sum(np.linalg.norm(np.diff(gt_xy, axis=0), axis=1)))
    est_len = float(np.sum(np.linalg.norm(np.diff(aligned_est, axis=0), axis=1)))

    return {
        "ground_truth_available": True,
        "align_mode": align_mode,
        "alignment_transform": transform,
        "num_samples": int(len(ts)),
        "path_length_gt_m": gt_len,
        "path_length_est_m": est_len,
        "ate": ate,
        "rte_m": rte,
        "final_position_error_m": final_err,
        "drift_percent": float(100.0 * final_err / gt_len) if gt_len > 1e-6 else float("nan"),
    }


def aggregate_metrics(session_metrics: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate mean ± std across sessions that have valid ground truth."""
    valid = [m for m in session_metrics if m.get("ground_truth_available")]
    if not valid:
        return {"num_sessions": 0, "note": "No sessions with valid ground truth."}

    def _stats(vals: list[float]) -> dict[str, float]:
        arr = np.asarray(vals, dtype=float)
        arr = arr[np.isfinite(arr)]
        if len(arr) == 0:
            return {"mean": float("nan"), "std": float("nan")}
        return {"mean": float(np.mean(arr)), "std": float(np.std(arr))}

    ate_rmse = [m["ate"]["rmse_m"] for m in valid]
    final_err = [m["final_position_error_m"] for m in valid]
    rte_keys = sorted({k for m in valid for k in (m.get("rte_m") or {}).keys()})
    rte_agg = {k: _stats([m["rte_m"].get(k, float("nan")) for m in valid]) for k in rte_keys}

    return {
        "num_sessions": len(valid),
        "ate_rmse_m": _stats(ate_rmse),
        "final_position_error_m": _stats(final_err),
        "rte_m": rte_agg,
    }
