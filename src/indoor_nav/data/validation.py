"""Data quality checks for raw sensor logs, canonical tables, and splits."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd


@dataclass
class ValidationReport:
    """Structured summary of data quality checks."""

    session_id: str
    passed: bool
    num_rows: int
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    stats: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "passed": self.passed,
            "num_rows": self.num_rows,
            "errors": self.errors,
            "warnings": self.warnings,
            "stats": self.stats,
        }


def validate_raw_dataframe(df: pd.DataFrame, session_id: str = "unknown") -> ValidationReport:
    """Validate a raw event-level sensor table with ``timestamp_ns`` and ``sensor_type``."""
    errors: list[str] = []
    warnings: list[str] = []
    stats: dict[str, Any] = {}

    required = {"timestamp_ns", "sensor_type", "x", "y", "z"}
    missing = sorted(required - set(df.columns))
    if missing:
        errors.append(f"Missing required raw columns: {missing}")
        return ValidationReport(session_id, False, len(df), errors, warnings, stats)

    if len(df) == 0:
        errors.append("Raw sensor table is empty.")
        return ValidationReport(session_id, False, 0, errors, warnings, stats)

    ts = pd.to_numeric(df["timestamp_ns"], errors="coerce")
    bad_ts = int(ts.isna().sum())
    if bad_ts > 0:
        errors.append(f"Found {bad_ts} malformed/missing timestamp_ns entries.")

    sensor_counts = df["sensor_type"].astype(str).str.lower().value_counts().to_dict()
    stats["sensor_counts"] = sensor_counts

    for stype in ("accelerometer", "gyroscope", "magnetometer", "barometer"):
        if stype not in sensor_counts:
            if stype in ("accelerometer", "gyroscope"):
                errors.append(f"Required sensor missing: {stype}")
            else:
                warnings.append(f"Optional sensor missing: {stype}")

    dup_count = 0
    non_mono_count = 0
    rates: dict[str, float] = {}
    for stype, grp in df.groupby(df["sensor_type"].astype(str).str.lower()):
        sts = pd.to_numeric(grp["timestamp_ns"], errors="coerce").dropna().to_numpy(dtype=np.int64)
        if len(sts) > 1:
            diffs = np.diff(sts)
            dup_count += int(len(sts) - len(np.unique(sts)))
            non_mono_count += int(np.sum(diffs < 0))
            pos_diffs = diffs[diffs > 0]
            if len(pos_diffs) > 0:
                median_dt_s = float(np.median(pos_diffs)) * 1e-9
                rates[stype] = round(1.0 / median_dt_s, 2) if median_dt_s > 0 else 0.0
                if np.max(pos_diffs) * 1e-9 > 0.5:
                    warnings.append(
                        f"Sensor '{stype}' has dropout gap of {float(np.max(pos_diffs))*1e-9:.3f} s."
                    )

    stats["estimated_rates_hz"] = rates
    stats["duplicate_timestamps"] = dup_count
    stats["non_monotonic_timestamps"] = non_mono_count
    if dup_count > 0:
        warnings.append(f"Detected {dup_count} duplicate per-sensor timestamps.")
    if non_mono_count > 0:
        warnings.append(f"Detected {non_mono_count} non-monotonic per-sensor timestamps.")

    # Impossible physical value checks
    acc_grp = df[df["sensor_type"].astype(str).str.lower() == "accelerometer"]
    if len(acc_grp) > 0:
        xyz = acc_grp[["x", "y", "z"]].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
        norms = np.linalg.norm(np.nan_to_num(xyz, nan=0.0), axis=1)
        extreme = int(np.sum(norms > 150.0))
        if extreme > 0:
            warnings.append(f"Accelerometer has {extreme} extreme outliers (|a| > 150 m/s^2).")

    passed = len(errors) == 0
    return ValidationReport(session_id, passed, len(df), errors, warnings, stats)


def validate_canonical_dataframe(
    df: pd.DataFrame,
    gt_df: pd.DataFrame | None = None,
    session_id: str = "unknown",
) -> ValidationReport:
    """Validate a canonical synchronized table and optional ground-truth alignment."""
    errors: list[str] = []
    warnings: list[str] = []
    stats: dict[str, Any] = {}

    required = {"timestamp_s", "ax", "ay", "az", "gx", "gy", "gz"}
    missing = sorted(required - set(df.columns))
    if missing:
        errors.append(f"Missing required canonical columns: {missing}")
        return ValidationReport(session_id, False, len(df), errors, warnings, stats)

    ts = pd.to_numeric(df["timestamp_s"], errors="coerce").to_numpy(dtype=float)
    if len(ts) < 2:
        errors.append("Canonical session has fewer than 2 rows.")
        return ValidationReport(session_id, False, len(df), errors, warnings, stats)

    if np.any(~np.isfinite(ts)):
        errors.append("Non-finite timestamp_s values detected.")
    else:
        diffs = np.diff(ts)
        dups = int(np.sum(diffs == 0))
        non_mono = int(np.sum(diffs < 0))
        if dups > 0:
            errors.append(f"Canonical timestamps contain {dups} duplicates.")
        if non_mono > 0:
            errors.append(f"Canonical timestamps contain {non_mono} non-monotonic steps.")
        pos = diffs[diffs > 0]
        if len(pos) > 0:
            stats["median_dt_s"] = float(np.median(pos))
            stats["estimated_rate_hz"] = round(1.0 / float(np.median(pos)), 2)
            stats["max_gap_s"] = float(np.max(pos))
            if float(np.std(pos) / np.median(pos)) > 0.25:
                warnings.append("Irregular sampling intervals detected (CV > 0.25).")
        stats["duration_s"] = float(ts[-1] - ts[0])

    # Missingness report
    missing_fracs: dict[str, float] = {}
    for col in ("ax", "ay", "az", "gx", "gy", "gz", "mx", "my", "mz", "pressure_hpa"):
        if col in df.columns:
            missing_fracs[col] = round(float(df[col].isna().mean()), 4)
    stats["missing_fraction"] = missing_fracs

    if gt_df is not None:
        gt_req = {"timestamp_s", "x_m", "y_m"}
        gt_missing = sorted(gt_req - set(gt_df.columns))
        if gt_missing:
            errors.append(f"Ground truth missing columns: {gt_missing}")
        elif len(gt_df) > 0:
            gt_ts = pd.to_numeric(gt_df["timestamp_s"], errors="coerce").to_numpy(dtype=float)
            overlap_start = max(float(np.nanmin(ts)), float(np.nanmin(gt_ts)))
            overlap_end = min(float(np.nanmax(ts)), float(np.nanmax(gt_ts)))
            if overlap_end <= overlap_start:
                errors.append("Ground truth timestamps do not overlap with IMU timestamps.")
            else:
                stats["gt_overlap_s"] = round(overlap_end - overlap_start, 3)

    return ValidationReport(session_id, len(errors) == 0, len(df), errors, warnings, stats)


def check_split_leakage(
    train_ids: list[str],
    val_ids: list[str],
    test_ids: list[str],
) -> list[str]:
    """Return list of leakage violations between train, validation, and test group IDs."""
    violations: list[str] = []
    t_set, v_set, te_set = set(train_ids), set(val_ids), set(test_ids)
    if t_set & v_set:
        violations.append(f"Train/Val leakage on IDs: {sorted(t_set & v_set)}")
    if t_set & te_set:
        violations.append(f"Train/Test leakage on IDs: {sorted(t_set & te_set)}")
    if v_set & te_set:
        violations.append(f"Val/Test leakage on IDs: {sorted(v_set & te_set)}")
    return violations
