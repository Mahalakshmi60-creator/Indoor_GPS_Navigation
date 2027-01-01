# Model Design

## Deterministic Baselines (Phase 1)
- **InertialLSTM** (`src/indoor_nav/models/lstm.py`): Multi-layer LSTM over `(B, T, F)` IMU windows with LayerNorm + GELU MLP head predicting 2D displacement `(dx_m, dy_m)`.
- **InertialTCN** (`src/indoor_nav/models/tcn.py`): Strictly causal dilated 1D residual convolutions (`CausalChomp1d`, dilation `2^i`) with configurable channel sizes, kernel size, and dropout.

## Uncertainty-Aware Model (Phase 2)
- **UncertaintyInertialModel** (`src/indoor_nav/models/uncertainty.py`): Dual-head architecture over either TCN or LSTM encoder predicting:
  - Mean 2D displacement `(mean_dx, mean_dy)`
  - Strictly positive variances `var = softplus(clamp(raw, -10, max_log_var)) + min_variance`
  - Optional full covariance via bounded correlation `rho = 0.95 * tanh(raw_rho)` ensuring positive-definite 2×2 covariance matrices.
- **Loss** (`src/indoor_nav/models/losses.py`): Analytic 2D multivariate Gaussian Negative Log-Likelihood (`GaussianNLL2DLoss`) with optional MSE warmup epochs (`warmup_mse_epochs`).
- **Calibration** (`src/indoor_nav/evaluation/calibration.py`): Evaluates Gaussian NLL, Expected Normalized Calibration Error (ENCE), Mahalanobis chi-squared interval coverage (50/80/90/95%), and std-vs-error correlation.
