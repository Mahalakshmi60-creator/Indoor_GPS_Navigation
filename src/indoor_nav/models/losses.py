"""Loss functions for deterministic and uncertainty-aware inertial models."""

from __future__ import annotations

import math

import torch
import torch.nn as nn


class GaussianNLL2DLoss(nn.Module):
    """Numerically stable 2D multivariate Gaussian negative log-likelihood loss."""

    def __init__(self, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.const = math.log(2.0 * math.pi)

    def forward(
        self,
        pred_mean: torch.Tensor,
        pred_cov: torch.Tensor,
        target: torch.Tensor,
    ) -> torch.Tensor:
        diff = target - pred_mean  # (B, 2)
        eye = torch.eye(2, device=pred_cov.device, dtype=pred_cov.dtype).unsqueeze(0)
        cov = pred_cov + self.eps * eye

        # Analytic 2x2 determinant & inverse for maximum stability
        a = cov[:, 0, 0]
        b = cov[:, 0, 1]
        d = cov[:, 1, 1]
        det = torch.clamp(a * d - b * b, min=self.eps)

        dx = diff[:, 0]
        dy = diff[:, 1]
        quad = (d * dx * dx - 2.0 * b * dx * dy + a * dy * dy) / det
        nll = 0.5 * (quad + torch.log(det) + 2.0 * self.const)
        return torch.mean(nll)
