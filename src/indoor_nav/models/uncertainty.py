"""Uncertainty-aware inertial displacement model predicting mean and 2D covariance."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from indoor_nav.models.lstm import InertialLSTM
from indoor_nav.models.tcn import InertialTCN


class UncertaintyInertialModel(nn.Module):
    """Predicts 2D displacement mean and positive-definite covariance matrix.

    Supports ``diagonal`` covariance (var_x, var_y) or ``full`` covariance via a
    bounded correlation parameter ``rho = tanh(raw_rho) * 0.95`` so the resulting
    2x2 matrix is strictly symmetric positive-definite.
    """

    def __init__(
        self,
        backbone: str = "tcn",
        input_dim: int = 6,
        hidden_size: int = 64,
        num_layers: int = 2,
        num_channels: list[int] | tuple[int, ...] = (32, 32, 64, 64),
        kernel_size: int = 3,
        dropout: float = 0.15,
        covariance_mode: str = "full",
        min_variance: float = 1e-4,
        max_log_var: float = 6.0,
    ) -> None:
        super().__init__()
        self.backbone_type = backbone.lower()
        self.covariance_mode = covariance_mode.lower()
        self.min_variance = float(min_variance)
        self.max_log_var = float(max_log_var)

        if self.backbone_type in ("tcn", "uncertainty_tcn"):
            self.encoder = InertialTCN(
                input_dim=input_dim,
                num_channels=num_channels,
                kernel_size=kernel_size,
                dropout=dropout,
                output_dim=2,
            )
            feat_dim = list(num_channels)[-1]
        elif self.backbone_type in ("lstm", "uncertainty_lstm"):
            self.encoder = InertialLSTM(
                input_dim=input_dim,
                hidden_size=hidden_size,
                num_layers=num_layers,
                dropout=dropout,
                output_dim=2,
            )
            feat_dim = hidden_size
        else:
            raise ValueError(f"Unsupported backbone '{backbone}'. Choose 'tcn' or 'lstm'.")

        cov_params = 3 if self.covariance_mode == "full" else 2
        self.mean_head = nn.Sequential(
            nn.LayerNorm(feat_dim),
            nn.Linear(feat_dim, feat_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(feat_dim // 2, 2),
        )
        self.cov_head = nn.Sequential(
            nn.LayerNorm(feat_dim),
            nn.Linear(feat_dim, feat_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(feat_dim // 2, cov_params),
        )

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        h = self.encoder.encode(x)
        mean = self.mean_head(h)
        raw = self.cov_head(h)

        # Positive variance bounded for numerical stability
        log_var_x = torch.clamp(raw[:, 0], min=-10.0, max=self.max_log_var)
        log_var_y = torch.clamp(raw[:, 1], min=-10.0, max=self.max_log_var)
        var_x = F.softplus(log_var_x) + self.min_variance
        var_y = F.softplus(log_var_y) + self.min_variance

        if self.covariance_mode == "full":
            rho = 0.95 * torch.tanh(raw[:, 2])
            cov_xy = rho * torch.sqrt(var_x * var_y)
        else:
            rho = torch.zeros_like(var_x)
            cov_xy = torch.zeros_like(var_x)

        row0 = torch.stack([var_x, cov_xy], dim=-1)
        row1 = torch.stack([cov_xy, var_y], dim=-1)
        cov = torch.stack([row0, row1], dim=-2)  # (B, 2, 2)

        return {
            "mean": mean,
            "var": torch.stack([var_x, var_y], dim=-1),
            "log_var": torch.stack([torch.log(var_x), torch.log(var_y)], dim=-1),
            "rho": rho,
            "cov": cov,
        }
