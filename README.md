# Uncertainty-Aware Smartphone Inertial Navigation with Floor-Plan-Constrained Sensor Fusion

A complete, runnable research prototype for GPS-denied smartphone indoor navigation combining:
1. **Android sensor logging & live PDR demo** (`android-app/`, Kotlin + Jetpack Compose).
2. **Data ingestion, validation, preprocessing, and leakage-safe group splits** (`src/indoor_nav/data/`, `src/indoor_nav/sensors/`).
3. **Conventional Pedestrian Dead Reckoning (PDR) baseline** (`src/indoor_nav/pdr/`).
4. **Learned inertial displacement baselines** — deterministic **LSTM**, causal dilated **TCN**, and **uncertainty-aware** mean + covariance models trained with 2D Gaussian NLL loss (`src/indoor_nav/models/`).
5. **Sensor fusion** — Extended Kalman Filter (EKF) and Particle Filter with quality-gated magnetometer updates and optional barometer floor tracking (`src/indoor_nav/fusion/`).
6. **Photographed floor-plan to probabilistic map pipeline** — perspective rectification, classical segmentation, doorway/topological extraction, scale calibration, and uncertainty-softened map-constrained particle filtering (`src/indoor_nav/mapping/`).
7. **Evaluation, calibration diagnostics, plotting, and reproducible experiment reports** (`src/indoor_nav/evaluation/`).

> **Research Integrity Notice:** No experimental results, public dataset contents, or paper citations are fabricated. Any synthetic sessions produced by `generate-synthetic` or `scripts/run_demo.py` are strictly for **software verification and demos**, clearly tagged `is_synthetic_demo: true`, and must not be reported as real-world navigation accuracy.

---

## Quick Start

### Windows PowerShell
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -e .
```

### Linux / macOS
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

### Run Automated Tests
```bash
pytest
```

---

## CLI Commands (Exact Matches to `src/indoor_nav/cli.py`)

```bash
# Inspect CLI options
python -m indoor_nav.cli --help

# Print instructions for OxIOD, RoNIN, RIDI, and Android logger data
python -m indoor_nav.cli dataset-info

# Generate synthetic software-test fixtures (NOT real experimental data)
python -m indoor_nav.cli generate-synthetic --out data/raw/synthetic --num-users 4 --seed 42

# Validate raw or canonical datasets
python -m indoor_nav.cli validate-data --input data/raw/synthetic

# Synchronize and preprocess raw Android sessions (default 50 Hz)
python -m indoor_nav.cli preprocess --config configs/default.yaml --input data/raw/synthetic

# Run conventional PDR baseline
python -m indoor_nav.cli run-pdr --config configs/pdr.yaml

# Train deterministic & uncertainty-aware models (requires PyTorch)
python -m indoor_nav.cli train --model lstm --config configs/lstm.yaml
python -m indoor_nav.cli train --model tcn --config configs/tcn.yaml
python -m indoor_nav.cli train --model uncertainty --config configs/uncertainty_model.yaml

# Evaluate baseline on processed sessions
python -m indoor_nav.cli evaluate --config configs/pdr.yaml

# Process a floor-plan photograph (or export synthetic corridor demo map)
python -m indoor_nav.cli process-floorplan --input data/floorplans/input/plan.jpg --name campus_f1
python -m indoor_nav.cli process-floorplan --synthetic --name synth_corridor

# Run sensor fusion (with or without probabilistic floor-plan constraints)
python -m indoor_nav.cli run-fusion --config configs/map_fusion.yaml --filter particle --no-map
python -m indoor_nav.cli run-fusion --config configs/map_fusion.yaml --filter particle --map data/floorplans/processed/synth_corridor.npz

# Generate Markdown report for an existing run
python -m indoor_nav.cli report --run-id <run_id>

# Run full synthetic software smoke demo (PDR + synthetic map + PF w/ & w/o map)
python scripts/run_demo.py
```

---

## Documentation Index

- [System Architecture](docs/SYSTEM_ARCHITECTURE.md)
- [Data Collection Protocol](docs/DATA_COLLECTION_PROTOCOL.md)
- [Data Format & Coordinate Conventions](docs/DATA_FORMAT.md)
- [Model Design & Loss Functions](docs/MODEL_DESIGN.md)
- [Floor-Plan Processing Pipeline](docs/FLOORPLAN_PIPELINE.md)
- [Experiments & Ablation Guide](docs/EXPERIMENTS.md)
- [Privacy & Safety](docs/PRIVACY_AND_SAFETY.md)
- [Troubleshooting](docs/TROUBLESHOOTING.md)
- [Android App Guide](android-app/README.md)
- [Google Colab Training Notebook](notebooks/train_and_evaluate_colab.ipynb)

## Research Questions Preserved

- **RQ1:** Does an uncertainty-aware inertial model reduce drift compared with plain PDR and deterministic LSTM/TCN models?
- **RQ2:** Does uncertainty-weighted fusion outperform fixed-weight fusion across different phone placements and users?
- **RQ3:** How much does map-constrained correction from a photographed floor plan improve accuracy, and how does map error affect it?
