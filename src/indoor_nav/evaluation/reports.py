"""Markdown experiment report generator preserving integrity and synthetic/real labels."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def generate_run_report(run_dir: str | Path, out_path: str | Path | None = None) -> Path:
    """Create a reproducible Markdown summary report from a saved experiment run directory."""
    rdir = Path(run_dir)
    if not rdir.exists():
        raise FileNotFoundError(f"Run directory not found: {rdir}")

    meta_path = rdir / "run_metadata.json"
    metrics_path = rdir / "metrics.json"
    meta: dict[str, Any] = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    metrics: dict[str, Any] = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else {}

    is_synth = bool(meta.get("is_synthetic_demo", False))
    banner = (
        "> **WARNING — SYNTHETIC SMOKE TEST:** Generated from synthetic software-test data. "
        "Do NOT cite these numbers as real experimental accuracy.\n"
        if is_synth
        else "> **Data source:** Real/user-supplied session data.\n"
    )

    lines = [
        f"# Experiment Report — `{meta.get('run_id', rdir.name)}`",
        "",
        banner,
        "## Run Metadata",
        f"- **Timestamp (UTC):** {meta.get('timestamp_utc', 'unknown')}",
        f"- **Git commit:** `{meta.get('git_commit') or 'unavailable'}`",
        f"- **Random seed:** `{meta.get('random_seed', 'unknown')}`",
        f"- **Model / Method:** `{meta.get('model_name', 'unknown')}`",
        f"- **Dataset label:** `{meta.get('dataset_name', 'unknown')}`",
        "",
        "## Metrics Summary",
        "",
    ]

    if not metrics:
        lines.append("_No metrics.json recorded for this run._")
    else:
        lines.append("```json")
        lines.append(json.dumps(metrics, indent=2))
        lines.append("```")

    plots = sorted((rdir / "plots").glob("*.png")) if (rdir / "plots").exists() else []
    if plots:
        lines.extend(["", "## Generated Plots", ""])
        for p in plots:
            lines.append(f"- `{p.name}`")

    lines.extend(
        [
            "",
            "## Integrity Notes",
            "- Metrics are reported only when ground truth with overlapping timestamps exists.",
            "- Results from synthetic fixtures are strictly for software verification.",
        ]
    )

    target = Path(out_path) if out_path else (rdir / "report.md")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return target
