"""Uncertainty calibration metrics: Gaussian NLL, ENCE, coverage, and reliability curves."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.stats import chi2


def gaussian_nll_2d(
    y_true: np.ndarray,
    mean: np.ndarray,
    cov: np.ndarray,
    eps: float = 1e-6,
) -> float:
    """Compute mean 2D multivariate Gaussian negative log-likelihood."""
    yt = np.asarray(y_true, dtype=float)
    mu = np.asarray(mean, dtype=float)
    c = np.asarray(cov, dtype=float)
    n = len(yt)
    if n == 0:
        return float("nan")
    nlls = []
    for i in range(n):
        diff = yt[i] - mu[i]
        ci = c[i] + eps * np.eye(2)
        det = float(np.linalg.det(ci))
        if det <= 0 or not np.isfinite(det):
            continue
        inv_c = np.linalg.inv(ci)
        quad = float(diff.T @ inv_c @ diff)
        nlls.append(0.5 * (quad + np.log(det) + 2.0 * np.log(2.0 * np.pi)))
    return float(np.mean(nlls)) if nlls else float("nan")


def compute_calibration_summary(
    y_true: np.ndarray,
    mean: np.ndarray,
    cov: np.ndarray,
    num_bins: int = 10,
    nominal_coverages: list[float] | None = None,
) -> dict[str, Any]:
    """Compute calibration diagnostics comparing predicted uncertainty against empirical error."""
    nominal_coverages = nominal_coverages or [0.50, 0.80, 0.90, 0.95]
    yt = np.asarray(y_true, dtype=float)
    mu = np.asarray(mean, dtype=float)
    c = np.asarray(cov, dtype=float)
    n = len(yt)
    if n == 0:
        return {"nll": float("nan"), "ence": float("nan"), "coverage": {}, "bins": []}

    err = yt - mu
    sq_err = np.sum(err ** 2, axis=1)
    pred_var_total = np.maximum(c[:, 0, 0] + c[:, 1, 1], 1e-8)
    pred_std_total = np.sqrt(pred_var_total)

    # Mahalanobis squared distances (follow chi-squared with df=2 when perfectly calibrated)
    maha_sq = np.zeros(n, dtype=float)
    for i in range(n):
        ci = c[i] + 1e-6 * np.eye(2)
        inv_c = np.linalg.inv(ci)
        maha_sq[i] = float(err[i].T @ inv_c @ err[i])

    coverage: dict[str, float] = {}
    for level in nominal_coverages:
        thresh = float(chi2.ppf(level, df=2))
        coverage[f"{int(round(level * 100))}%"] = float(np.mean(maha_sq <= thresh))

    # Quantile-binned reliability table + ENCE (Expected Normalized Calibration Error)
    order = np.argsort(pred_std_total)
    splits = np.array_split(order, max(1, min(num_bins, n)))
    bins: list[dict[str, float]] = []
    ence_terms: list[float] = []
    for idx_bin in splits:
        if len(idx_bin) == 0:
            continue
        rmv = float(np.sqrt(np.mean(pred_var_total[idx_bin])))
        rmse = float(np.sqrt(np.mean(sq_err[idx_bin])))
        bins.append({"count": int(len(idx_bin)), "pred_rmv": rmv, "emp_rmse": rmse})
        ence_terms.append(abs(rmv - rmse) / max(rmv, 1e-6))

    # Sparsification: correlation between predicted std and actual Euclidean error
    abs_err = np.sqrt(sq_err)
    corr = float(np.corrcoef(pred_std_total, abs_err)[0, 1]) if n > 2 and np.std(pred_std_total) > 1e-8 else float("nan")

    return {
        "num_samples": int(n),
        "nll": gaussian_nll_2d(yt, mu, c),
        "ence": float(np.mean(ence_terms)) if ence_terms else float("nan"),
        "mean_mahalanobis_sq": float(np.mean(maha_sq)),
        "std_error_correlation": corr,
        "coverage": coverage,
        "bins": bins,
    }
