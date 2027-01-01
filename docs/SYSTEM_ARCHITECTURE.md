# System Architecture

```mermaid
flowchart LR
    A["Android App (Kotlin/Compose)<br/>Accel, Gyro, Mag, Baro"] -->|"CSV/JSONL + metadata.json"| B["Data Pipeline<br/>Validate & Sync (50 Hz)"]
    B --> C["PDR Baseline<br/>Steps, Stride, Heading"]
    B --> D["Learned Models (PyTorch)<br/>LSTM, TCN, Uncertainty-Aware"]
    D --> E["Sensor Fusion<br/>EKF / Particle Filter"]
    C --> E
    F["Floor-Plan Photo"] --> G["Perspective & Segmentation<br/>Scale/Align & Review"]
    G --> H["Probabilistic Map<br/>p_free, p_occ, p_unknown"]
    H --> E
    E --> I["Evaluation & Calibration<br/>ATE, RTE, NLL, ENCE, Plots"]
```

## Key Design Decisions
- **No external infrastructure required:** Uses only smartphone sensors (accelerometer, gyroscope, optional magnetometer, optional barometer).
- **Graceful degradation:** Missing barometer, magnetometer dropouts, missing checkpoints, or missing floor plans never crash the pipeline.
- **Modular filters:** EKF (`NavigationEKF`) and Particle Filter (`NavigationParticleFilter`) share SPD covariance projection and magnetometer quality gating.
- **Uncertainty-softened map constraints:** `MapConstraintModel` softens wall penalties proportional to `1 - p_unknown` with a configurable confidence floor to prevent particle collapse from imperfect floor-plan parsing.
