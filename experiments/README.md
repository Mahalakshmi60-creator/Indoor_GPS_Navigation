# Experiments Directory

Every CLI execution creates a unique timestamped directory under `experiments/runs/<run_id>/` containing:
- `config_resolved.yaml`
- `run_metadata.json` (timestamp, git commit if available, seed, environment versions, synthetic flag, session splits)
- `metrics.json`
- `training_history.csv` (for neural training runs)
- `plots/` (trajectory overlays, PDR diagnostics, calibration plots)
- `report.md`

Synthetic smoke-test runs are explicitly flagged with `is_synthetic_demo: true`. Never mix synthetic metrics with real experimental tables.
