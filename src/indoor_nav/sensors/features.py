"""Derived inertial feature computation and training-only normalization."""

from __future__ import annotations

import numpy as np
import pandas as pd


class FeatureScaler:
    """Z-score scaler fitted strictly on training data to avoid leakage."""

    def __init__(self, mean: np.ndarray | None = None, std: np.ndarray | None = None) -> None:
        self.mean = mean
        self.std = std

    def fit(self, values: np.ndarray) -> "FeatureScaler":
        arr = np.asarray(values, dtype=float)
        flat = arr.reshape(-1, arr.shape[-1])
        self.mean = np.nanmean(flat, axis=0)
        std = np.nanstd(flat, axis=0)
        self.std = np.where((std < 1e-6) | (~np.isfinite(std)), 1.0, std)
        self.mean = np.where(np.isfinite(self.mean), self.mean, 0.0)
        return self

    def transform(self, values: np.ndarray) -> np.ndarray:
        if self.mean is None or self.std is None:
            raise RuntimeError("FeatureScaler must be fitted before calling transform().")
        arr = np.asarray(values, dtype=float)
        filled = np.where(np.isfinite(arr), arr, self.mean)
        return (filled - self.mean) / self.std

    def fit_transform(self, values: np.ndarray) -> np.ndarray:
        return self.fit(values).transform(values)

    def to_dict(self) -> dict[str, list[float]]:
        if self.mean is None or self.std is None:
            return {"mean": [], "std": []}
        return {"mean": self.mean.tolist(), "std": self.std.tolist()}

    @classmethod
    def from_dict(cls, data: dict[str, list[float]]) -> "FeatureScaler":
        return cls(
            mean=np.asarray(data["mean"], dtype=float),
            std=np.asarray(data["std"], dtype=float),
        )


def add_derived_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add acceleration magnitude, gyro magnitude, and sin/cos yaw encoding."""
    out = df.copy()
    if {"ax", "ay", "az"}.issubset(out.columns):
        out["accel_norm"] = np.sqrt(out["ax"] ** 2 + out["ay"] ** 2 + out["az"] ** 2)
    if {"lin_ax", "lin_ay", "lin_az"}.issubset(out.columns):
        out["lin_accel_norm"] = np.sqrt(out["lin_ax"] ** 2 + out["lin_ay"] ** 2 + out["lin_az"] ** 2)
    if {"gx", "gy", "gz"}.issubset(out.columns):
        out["gyro_norm"] = np.sqrt(out["gx"] ** 2 + out["gy"] ** 2 + out["gz"] ** 2)
    if "yaw_rad" in out.columns:
        out["yaw_sin"] = np.sin(out["yaw_rad"])
        out["yaw_cos"] = np.cos(out["yaw_rad"])
    return out
