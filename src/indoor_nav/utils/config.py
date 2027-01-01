"""Configuration loading, inheritance, and validation helpers."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = deepcopy(base)
    for key, value in override.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(value, dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = deepcopy(value)
    return merged


def load_config(path: str | Path) -> dict[str, Any]:
    """Load a YAML configuration file, resolving optional ``extends`` inheritance."""
    cfg_path = Path(path)
    if not cfg_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {cfg_path}")

    with cfg_path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}

    if not isinstance(raw, dict):
        raise ValueError(f"Expected YAML mapping in {cfg_path}, got {type(raw).__name__}")

    extends = raw.pop("extends", None)
    if extends:
        parent_path = Path(extends)
        if not parent_path.is_absolute():
            parent_path = cfg_path.parent / parent_path
        base_cfg = load_config(parent_path)
        cfg = _deep_merge(base_cfg, raw)
    else:
        cfg = raw

    validate_config(cfg)
    return cfg


def validate_config(cfg: dict[str, Any]) -> None:
    """Validate key configuration invariants and raise ValueError on invalid settings."""
    data_cfg = cfg.get("data", {})
    if "target_rate_hz" in data_cfg and float(data_cfg["target_rate_hz"]) <= 0:
        raise ValueError("data.target_rate_hz must be positive.")

    window_cfg = data_cfg.get("windowing", {})
    if "window_duration_s" in window_cfg and float(window_cfg["window_duration_s"]) <= 0:
        raise ValueError("data.windowing.window_duration_s must be positive.")
    if "stride_s" in window_cfg and float(window_cfg["stride_s"]) <= 0:
        raise ValueError("data.windowing.stride_s must be positive.")

    splits_cfg = data_cfg.get("splits", {})
    if {"train_ratio", "val_ratio", "test_ratio"}.issubset(splits_cfg.keys()):
        total = (
            float(splits_cfg["train_ratio"])
            + float(splits_cfg["val_ratio"])
            + float(splits_cfg["test_ratio"])
        )
        if abs(total - 1.0) > 1e-4:
            raise ValueError(f"Split ratios must sum to 1.0, got {total:.4f}.")

    fusion_cfg = cfg.get("fusion", {})
    if "particle" in fusion_cfg:
        n_particles = int(fusion_cfg["particle"].get("num_particles", 1))
        if n_particles < 10:
            raise ValueError("fusion.particle.num_particles must be >= 10.")

    training_cfg = cfg.get("training", {})
    if "learning_rate" in training_cfg and float(training_cfg["learning_rate"]) <= 0:
        raise ValueError("training.learning_rate must be positive.")
    if "batch_size" in training_cfg and int(training_cfg["batch_size"]) <= 0:
        raise ValueError("training.batch_size must be positive.")


def save_config(cfg: dict[str, Any], path: str | Path) -> Path:
    """Persist a resolved configuration dictionary as YAML."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        yaml.safe_dump(cfg, fh, sort_keys=False)
    return out_path
