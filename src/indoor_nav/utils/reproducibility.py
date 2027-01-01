"""Reproducibility, environment metadata, and experiment directory helpers."""

from __future__ import annotations

import json
import os
import platform
import random
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np


def set_global_seed(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch (if installed) RNGs for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


def get_git_commit(cwd: str | Path | None = None) -> str | None:
    """Return the current git commit hash if available, otherwise None."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(cwd) if cwd else None,
            capture_output=True,
            text=True,
            check=False,
            timeout=5,
        )
        if result.returncode == 0:
            commit = result.stdout.strip()
            return commit if commit else None
    except (OSError, subprocess.SubprocessError):
        pass
    return None


def get_environment_info() -> dict[str, Any]:
    """Collect runtime environment versions for experiment logs."""
    info: dict[str, Any] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
    }
    for pkg in ("numpy", "scipy", "pandas", "torch", "cv2", "sklearn", "matplotlib", "yaml"):
        try:
            mod = __import__(pkg)
            info[pkg] = getattr(mod, "__version__", "installed")
        except ImportError:
            info[pkg] = "not_installed"
    return info


def create_run_dir(runs_dir: str | Path, prefix: str = "run") -> tuple[str, Path]:
    """Create a unique timestamped experiment directory and return (run_id, path)."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    short_rand = f"{random.randint(0, 0xFFFF):04x}"
    run_id = f"{prefix}_{stamp}_{short_rand}"
    run_path = Path(runs_dir) / run_id
    (run_path / "plots").mkdir(parents=True, exist_ok=True)
    return run_id, run_path


def write_json(data: dict[str, Any], path: str | Path) -> Path:
    """Write a JSON document with deterministic indentation."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2, default=str)
    return out
