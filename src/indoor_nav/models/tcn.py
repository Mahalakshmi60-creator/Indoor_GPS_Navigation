"""Causal dilated Temporal Convolutional Network (TCN) inertial displacement baseline."""

from __future__ import annotations

import torch
import torch.nn as nn


class CausalChomp1d(nn.Module):
    """Trim right-side padding so temporal convolutions remain strictly causal."""

    def __init__(self, chomp_size: int) -> None:
        super().__init__()
        self.chomp_size = chomp_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.chomp_size == 0:
            return x
        return x[:, :, :-self.chomp_size].contiguous()


class TemporalBlock(nn.Module):
    """Residual dilated causal convolution block."""

    def __init__(
        self,
        n_inputs: int,
        n_outputs: int,
        kernel_size: int,
        dilation: int,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        padding = (kernel_size - 1) * dilation
        self.net = nn.Sequential(
            nn.Conv1d(n_inputs, n_outputs, kernel_size, padding=padding, dilation=dilation),
            CausalChomp1d(padding),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(n_outputs, n_outputs, kernel_size, padding=padding, dilation=dilation),
            CausalChomp1d(padding),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.downsample = nn.Conv1d(n_inputs, n_outputs, 1) if n_inputs != n_outputs else None
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.net(x)
        res = x if self.downsample is None else self.downsample(x)
        return self.act(out + res)


class InertialTCN(nn.Module):
    """Causal dilated TCN mapping IMU window (B, T, F) to 2D displacement (B, 2)."""

    def __init__(
        self,
        input_dim: int,
        num_channels: list[int] | tuple[int, ...] = (32, 32, 64, 64),
        kernel_size: int = 3,
        dropout: float = 0.15,
        output_dim: int = 2,
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.num_channels = list(num_channels)
        self.kernel_size = kernel_size

        layers = []
        for i, out_ch in enumerate(self.num_channels):
            in_ch = input_dim if i == 0 else self.num_channels[i - 1]
            dilation = 2 ** i
            layers.append(TemporalBlock(in_ch, out_ch, kernel_size, dilation=dilation, dropout=dropout))
        self.network = nn.Sequential(*layers)

        last_dim = self.num_channels[-1]
        self.head = nn.Sequential(
            nn.LayerNorm(last_dim),
            nn.Linear(last_dim, last_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(last_dim // 2, output_dim),
        )

    @property
    def receptive_field(self) -> int:
        rf = 1
        for i in range(len(self.num_channels)):
            rf += 2 * (self.kernel_size - 1) * (2 ** i)
        return rf

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, F) -> (B, F, T)
        z = self.network(x.transpose(1, 2))
        return z[:, :, -1]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.encode(x))
