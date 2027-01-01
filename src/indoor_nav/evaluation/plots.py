"""Publication-quality diagnostic and evaluation plots using Matplotlib (Agg backend)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Ellipse


def _draw_cov_ellipse(
    ax: plt.Axes,
    mean_xy: tuple[float, float],
    cov_2x2: np.ndarray,
    n_std: float = 2.0,
    **kwargs: Any,
) -> None:
    vals, vecs = np.linalg.eigh(cov_2x2)
    vals = np.maximum(vals, 1e-9)
    order = vals.argsort()[::-1]
    vals, vecs = vals[order], vecs[:, order]
    angle = float(np.degrees(np.arctan2(vecs[1, 0], vecs[0, 0])))
    width, height = 2.0 * n_std * np.sqrt(vals)
    ell = Ellipse(xy=mean_xy, width=width, height=height, angle=angle, **kwargs)
    ax.add_patch(ell)


def plot_trajectories(
    trajectories: dict[str, np.ndarray],
    out_path: str | Path,
    title: str = "Indoor Trajectory Comparison",
    gt_xy: np.ndarray | None = None,
    uncertainty_cov: np.ndarray | None = None,
    uncertainty_label: str | None = None,
    uncertainty_stride: int = 50,
    occupancy_rgb: np.ndarray | None = None,
    extent_m: tuple[float, float, float, float] | None = None,
) -> Path:
    """Save a 2D trajectory overlay with optional ground truth, uncertainty ellipses, and map."""
    fig, ax = plt.subplots(figsize=(8, 6.5))
    if occupancy_rgb is not None and extent_m is not None:
        ax.imshow(occupancy_rgb, extent=extent_m, origin="lower", alpha=0.85, zorder=0)

    if gt_xy is not None and len(gt_xy) > 0:
        ax.plot(gt_xy[:, 0], gt_xy[:, 1], "k--", linewidth=2.0, label="Ground truth", zorder=3)
        ax.scatter(gt_xy[0, 0], gt_xy[0, 1], c="green", s=60, marker="o", label="Start", zorder=5)

    colors = plt.cm.tab10(np.linspace(0, 1, max(1, len(trajectories))))
    for (name, xy), col in zip(trajectories.items(), colors):
        if len(xy) == 0:
            continue
        ax.plot(xy[:, 0], xy[:, 1], linewidth=1.8, color=col, label=name, zorder=4)
        if uncertainty_cov is not None and name == uncertainty_label:
            for idx in range(0, min(len(xy), len(uncertainty_cov)), max(1, uncertainty_stride)):
                _draw_cov_ellipse(
                    ax,
                    (float(xy[idx, 0]), float(xy[idx, 1])),
                    uncertainty_cov[idx],
                    n_std=1.5,
                    edgecolor=col,
                    facecolor=col,
                    alpha=0.14,
                    linewidth=0.8,
                    zorder=2,
                )

    ax.set_xlabel("X position (m)")
    ax.set_ylabel("Y position (m)")
    ax.set_title(title)
    ax.set_aspect("equal", adjustable="datalim")
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_pdr_diagnostics(
    timestamps_s: np.ndarray,
    accel_mag_dyn: np.ndarray,
    step_times_s: np.ndarray,
    heading_rad: np.ndarray,
    out_path: str | Path,
    title: str = "PDR Diagnostics",
) -> Path:
    """Plot dynamic acceleration with detected step markers and heading over time."""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 5.5), sharex=True)
    ax1.plot(timestamps_s, accel_mag_dyn, label="Filtered |a| - g", linewidth=1.0)
    if len(step_times_s) > 0:
        step_vals = np.interp(step_times_s, timestamps_s, accel_mag_dyn)
        ax1.scatter(step_times_s, step_vals, c="crimson", s=24, label=f"Detected steps ({len(step_times_s)})", zorder=4)
    ax1.set_ylabel("Accel (m/s²)")
    ax1.set_title(title)
    ax1.grid(True, linestyle=":", alpha=0.5)
    ax1.legend(loc="upper right", fontsize=8)

    ax2.plot(timestamps_s, np.degrees(heading_rad), color="tab:orange", linewidth=1.2, label="Heading (deg)")
    ax2.set_xlabel("Time (s)")
    ax2.set_ylabel("Heading (deg)")
    ax2.grid(True, linestyle=":", alpha=0.5)
    ax2.legend(loc="upper right", fontsize=8)

    fig.tight_layout()
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_calibration_reliability(
    calibration_summary: dict[str, Any],
    out_path: str | Path,
    title: str = "Uncertainty Calibration Reliability",
) -> Path:
    """Plot predicted RMS uncertainty vs empirical RMSE and nominal interval coverage."""
    bins = calibration_summary.get("bins", [])
    coverage = calibration_summary.get("coverage", {})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.5, 4.2))

    if bins:
        pred = [b["pred_rmv"] for b in bins]
        emp = [b["emp_rmse"] for b in bins]
        hi = max(max(pred), max(emp), 1e-3) * 1.1
        ax1.plot([0, hi], [0, hi], "k--", linewidth=1.2, label="Ideal calibration")
        ax1.plot(pred, emp, "o-", color="tab:blue", label="Empirical bins")
        ax1.set_xlabel("Predicted RMS uncertainty (m)")
        ax1.set_ylabel("Empirical RMSE (m)")
        ax1.set_title(f"{title}\nENCE={calibration_summary.get('ence', float('nan')):.3f}")
        ax1.grid(True, linestyle=":", alpha=0.5)
        ax1.legend(fontsize=8)
    else:
        ax1.text(0.5, 0.5, "No bins available", ha="center", va="center")

    if coverage:
        labels = list(coverage.keys())
        nom = [float(k.rstrip("%")) / 100.0 for k in labels]
        obs = [coverage[k] for k in labels]
        x = np.arange(len(labels))
        ax2.bar(x - 0.17, nom, width=0.34, label="Nominal", color="lightgray", edgecolor="k")
        ax2.bar(x + 0.17, obs, width=0.34, label="Observed", color="tab:green")
        ax2.set_xticks(x)
        ax2.set_xticklabels(labels)
        ax2.set_ylim(0, 1.05)
        ax2.set_ylabel("Coverage fraction")
        ax2.set_title("2D Confidence Ellipse Coverage")
        ax2.grid(True, axis="y", linestyle=":", alpha=0.5)
        ax2.legend(fontsize=8)

    fig.tight_layout()
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path
