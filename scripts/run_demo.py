"""End-to-end SYNTHETIC smoke demo (software validation only — not real research results)."""

from __future__ import annotations

from indoor_nav.cli import main


def run_synthetic_demo() -> int:
    print("=== SYNTHETIC SOFTWARE SMOKE DEMO (NOT REAL EXPERIMENTAL DATA) ===")
    rc = main(["generate-synthetic", "--out", "data/raw/synthetic", "--num-users", "4", "--seed", "42"])
    if rc != 0:
        return rc
    rc = main(["validate-data", "--input", "data/raw/synthetic"])
    if rc != 0:
        return rc
    rc = main(["preprocess", "--config", "configs/default.yaml", "--input", "data/raw/synthetic"])
    if rc != 0:
        return rc
    rc = main(["run-pdr", "--config", "configs/pdr.yaml"])
    if rc != 0:
        return rc
    rc = main(["process-floorplan", "--synthetic", "--name", "synth_corridor"])
    if rc != 0:
        return rc
    rc = main(["run-fusion", "--config", "configs/map_fusion.yaml", "--filter", "particle", "--no-map"])
    if rc != 0:
        return rc
    rc = main(
        [
            "run-fusion",
            "--config",
            "configs/map_fusion.yaml",
            "--filter",
            "particle",
            "--map",
            "data/floorplans/processed/synth_corridor.npz",
        ]
    )
    return rc


if __name__ == "__main__":
    raise SystemExit(run_synthetic_demo())
