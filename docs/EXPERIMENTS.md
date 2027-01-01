# Experiments & Ablation Matrix

| ID | Method | Magnetometer | Barometer | Map Constraints | Research Question |
|---|---|---|---|---|---|
| E1 | PDR baseline | Quality-gated | Floor only | No | RQ1 |
| E2 | Deterministic LSTM | N/A | N/A | No | RQ1 |
| E3 | Deterministic TCN | N/A | N/A | No | RQ1 |
| E4 | Uncertainty-aware TCN/LSTM | N/A | N/A | No | RQ1 |
| E5 | Fixed-weight EKF/PF | Yes | Yes | No | RQ2 |
| E6 | Uncertainty-weighted EKF/PF | Yes | Yes | No | RQ2 |
| E7 | Uncertainty-weighted PF | No | Yes | No | RQ2 ablation |
| E8 | Uncertainty-weighted PF | Yes | No | No | RQ2 ablation |
| E9 | Map-constrained PF | Yes | Yes | Yes (softened) | RQ3 |

All runs must share the same held-out `user_split_id` / `session_id` splits, alignment mode (`origin_yaw` or `se2`), and RTE window lengths (`5s`, `10s`, `20s`).
