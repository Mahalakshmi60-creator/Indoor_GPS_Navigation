"""Tests for trajectory alignment, ATE, RTE, calibration, and CLI help."""

from __future__ import annotations

import os
import subprocess
import sys

import numpy as np
import pandas as pd

from indoor_nav.evaluation.alignment import align_trajectory
from indoor_nav.evaluation.calibration import compute_calibration_summary
from indoor_nav.evaluation.metrics import compute_ate, compute_rte, evaluate_trajectory


def test_ate_rte_and_alignment_on_known_trajectory() -> None:
    t = np.linspace(0.0, 20.0, 201)
    gt = np.column_stack([t * 0.5, np.zeros_like(t)])
    # Rotate by 90 deg and translate by (5, -3)
    est = np.column_stack([5.0 + np.zeros_like(t), -3.0 + t * 0.5])

    aligned, _ = align_trajectory(est, gt, mode="origin_yaw")
    ate = compute_ate(aligned, gt)
    assert ate["rmse_m"] < 1e-6

    rte = compute_rte(t, aligned, gt, window_s=5.0)
    assert rte < 1e-6

    est_df = pd.DataFrame({"timestamp_s": t, "x_m": est[:, 0], "y_m": est[:, 1]})
    gt_df = pd.DataFrame({"timestamp_s": t, "x_m": gt[:, 0], "y_m": gt[:, 1]})
    res = evaluate_trajectory(est_df, gt_df, align_mode="se2", rte_windows_s=[5.0, 10.0])
    assert res["ground_truth_available"]
    assert res["ate"]["rmse_m"] < 1e-6

    # Missing ground truth must omit metrics rather than fabricating them
    no_gt = evaluate_trajectory(est_df, None)
    assert not no_gt["ground_truth_available"]
    assert no_gt["ate"] is None


def test_calibration_summary_well_calibrated_gaussian() -> None:
    rng = np.random.default_rng(123)
    n = 500
    std = 0.4
    mu = np.zeros((n, 2))
    y = rng.normal(0.0, std, size=(n, 2))
    cov = np.tile(np.eye(2) * (std ** 2), (n, 1, 1))
    summary = compute_calibration_summary(y, mu, cov, num_bins=5)
    assert np.isfinite(summary["nll"])
    assert 0.85 <= summary["coverage"]["95%"] <= 0.99


def test_cli_help_runs() -> None:
    env = os.environ.copy()
    env["PYTHONPATH"] = "src"
    proc = subprocess.run(
        [sys.executable, "-m", "indoor_nav.cli", "--help"],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert proc.returncode == 0
    assert "validate-data" in proc.stdout
    assert "run-pdr" in proc.stdout
    assert "run-fusion" in proc.stdout
