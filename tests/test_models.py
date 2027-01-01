"""Tests for LSTM, TCN, and uncertainty-aware neural models and Gaussian NLL loss."""

from __future__ import annotations

import pytest

try:
    import torch
except (ImportError, OSError) as exc:
    pytest.skip(f"PyTorch unavailable in this environment: {exc}", allow_module_level=True)

from indoor_nav.models.losses import GaussianNLL2DLoss
from indoor_nav.models.lstm import InertialLSTM
from indoor_nav.models.tcn import InertialTCN
from indoor_nav.models.uncertainty import UncertaintyInertialModel


def test_lstm_and_tcn_forward_shapes() -> None:
    x = torch.randn(4, 100, 6)
    lstm = InertialLSTM(input_dim=6, hidden_size=32, num_layers=2)
    tcn = InertialTCN(input_dim=6, num_channels=[16, 16, 32], kernel_size=3)
    assert lstm(x).shape == (4, 2)
    assert tcn(x).shape == (4, 2)
    assert tcn.receptive_field > 1


def test_uncertainty_model_positive_cov_and_finite_nll() -> None:
    x = torch.randn(6, 50, 6)
    y = torch.randn(6, 2)
    model = UncertaintyInertialModel(backbone="tcn", input_dim=6, num_channels=[16, 16], covariance_mode="full")
    out = model(x)
    assert out["mean"].shape == (6, 2)
    assert out["cov"].shape == (6, 2, 2)
    assert torch.all(out["var"] > 0)

    eigs = torch.linalg.eigvalsh(out["cov"])
    assert torch.all(eigs > 0)

    loss_fn = GaussianNLL2DLoss()
    loss = loss_fn(out["mean"], out["cov"], y)
    assert torch.isfinite(loss)
