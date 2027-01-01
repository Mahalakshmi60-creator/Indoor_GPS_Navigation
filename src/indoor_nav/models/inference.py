"""Training, checkpoint serialization, and inference utilities for inertial models."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from indoor_nav.data.windows import WindowDataset
from indoor_nav.models.losses import GaussianNLL2DLoss
from indoor_nav.models.lstm import InertialLSTM
from indoor_nav.models.tcn import InertialTCN
from indoor_nav.models.uncertainty import UncertaintyInertialModel
from indoor_nav.sensors.features import FeatureScaler
from indoor_nav.utils.logging import get_logger
from indoor_nav.utils.reproducibility import set_global_seed

logger = get_logger(__name__)


def build_model(model_cfg: dict[str, Any], input_dim: int) -> nn.Module:
    """Instantiate an inertial model from config."""
    mtype = str(model_cfg.get("type", "tcn")).lower()
    if mtype == "lstm":
        return InertialLSTM(
            input_dim=input_dim,
            hidden_size=int(model_cfg.get("hidden_size", 64)),
            num_layers=int(model_cfg.get("num_layers", 2)),
            dropout=float(model_cfg.get("dropout", 0.15)),
            output_dim=int(model_cfg.get("output_dim", 2)),
            bidirectional=bool(model_cfg.get("bidirectional", False)),
        )
    if mtype == "tcn":
        return InertialTCN(
            input_dim=input_dim,
            num_channels=list(model_cfg.get("num_channels", [32, 32, 64, 64])),
            kernel_size=int(model_cfg.get("kernel_size", 3)),
            dropout=float(model_cfg.get("dropout", 0.15)),
            output_dim=int(model_cfg.get("output_dim", 2)),
        )
    if mtype in ("uncertainty_tcn", "uncertainty_lstm", "uncertainty"):
        backbone = "lstm" if "lstm" in mtype else "tcn"
        return UncertaintyInertialModel(
            backbone=backbone,
            input_dim=input_dim,
            hidden_size=int(model_cfg.get("hidden_size", 64)),
            num_layers=int(model_cfg.get("num_layers", 2)),
            num_channels=list(model_cfg.get("num_channels", [32, 32, 64, 64])),
            kernel_size=int(model_cfg.get("kernel_size", 3)),
            dropout=float(model_cfg.get("dropout", 0.15)),
            covariance_mode=str(model_cfg.get("covariance_mode", "full")),
            min_variance=float(model_cfg.get("min_variance", 1e-4)),
            max_log_var=float(model_cfg.get("max_log_var", 6.0)),
        )
    raise ValueError(f"Unknown model type '{mtype}'.")


def train_model(
    train_ds: WindowDataset,
    val_ds: WindowDataset | None,
    cfg: dict[str, Any],
    checkpoint_path: str | Path,
    history_csv_path: str | Path | None = None,
) -> dict[str, Any]:
    """Train a deterministic or uncertainty-aware inertial model with training-only scaling."""
    seed = int(cfg.get("project", {}).get("seed", 42))
    set_global_seed(seed)
    device_name = str(cfg.get("project", {}).get("device", "cpu"))
    device = torch.device(device_name if (device_name != "cuda" or torch.cuda.is_available()) else "cpu")

    if len(train_ds.x) == 0:
        raise ValueError("Training WindowDataset is empty; cannot train model.")

    model_cfg = cfg.get("model", {})
    train_cfg = cfg.get("training", {})
    scaler = FeatureScaler().fit(train_ds.x)

    x_train = torch.tensor(scaler.transform(train_ds.x), dtype=torch.float32)
    y_train = torch.tensor(train_ds.y, dtype=torch.float32)
    train_loader = DataLoader(
        TensorDataset(x_train, y_train),
        batch_size=int(train_cfg.get("batch_size", 32)),
        shuffle=True,
    )

    val_loader = None
    if val_ds is not None and len(val_ds.x) > 0:
        x_val = torch.tensor(scaler.transform(val_ds.x), dtype=torch.float32)
        y_val = torch.tensor(val_ds.y, dtype=torch.float32)
        val_loader = DataLoader(
            TensorDataset(x_val, y_val),
            batch_size=int(train_cfg.get("batch_size", 32)),
            shuffle=False,
        )

    model = build_model(model_cfg, input_dim=train_ds.x.shape[-1]).to(device)
    is_uncertainty = isinstance(model, UncertaintyInertialModel)
    nll_loss_fn = GaussianNLL2DLoss()
    mse_loss_fn = nn.MSELoss()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(train_cfg.get("learning_rate", 1e-3)),
        weight_decay=float(train_cfg.get("weight_decay", 1e-4)),
    )
    epochs = int(train_cfg.get("epochs", 20))
    warmup_epochs = int(train_cfg.get("warmup_mse_epochs", 0)) if is_uncertainty else 0
    grad_clip = float(train_cfg.get("grad_clip_norm", 1.0))
    patience = int(train_cfg.get("early_stopping_patience", 7))

    best_val_loss = float("inf")
    best_state = None
    epochs_no_improve = 0
    history: list[dict[str, float]] = []

    for epoch in range(1, epochs + 1):
        model.train()
        tr_losses = []
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            if is_uncertainty:
                out = model(xb)
                loss = mse_loss_fn(out["mean"], yb) if epoch <= warmup_epochs else nll_loss_fn(out["mean"], out["cov"], yb)
            else:
                pred = model(xb)
                loss = mse_loss_fn(pred, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
            tr_losses.append(float(loss.item()))

        train_loss = float(np.mean(tr_losses)) if tr_losses else float("nan")
        val_loss = train_loss
        if val_loader is not None:
            model.eval()
            v_losses = []
            with torch.no_grad():
                for xb, yb in val_loader:
                    xb, yb = xb.to(device), yb.to(device)
                    if is_uncertainty:
                        out = model(xb)
                        lval = mse_loss_fn(out["mean"], yb) if epoch <= warmup_epochs else nll_loss_fn(out["mean"], out["cov"], yb)
                    else:
                        lval = mse_loss_fn(model(xb), yb)
                    v_losses.append(float(lval.item()))
            val_loss = float(np.mean(v_losses)) if v_losses else train_loss

        loss_type = "mse" if (not is_uncertainty or epoch <= warmup_epochs) else "nll"
        history.append({"epoch": epoch, "loss_type": loss_type, "train_loss": train_loss, "val_loss": val_loss})
        logger.info("Epoch %02d/%02d [%s] | train_loss=%.4f | val_loss=%.4f", epoch, epochs, loss_type, train_loss, val_loss)

        # Reset checkpoint tracking when transitioning from MSE warmup to Gaussian NLL
        # so an untrained-covariance warmup epoch can never beat an NLL-trained epoch.
        if is_uncertainty and warmup_epochs > 0 and epoch == warmup_epochs + 1:
            best_val_loss = float("inf")
            best_state = None
            epochs_no_improve = 0

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epoch > warmup_epochs and epochs_no_improve >= patience:
                logger.info("Early stopping triggered at epoch %d.", epoch)
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    ckpt_path = Path(checkpoint_path)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_state_dict": model.state_dict(),
        "model_cfg": model_cfg,
        "input_dim": int(train_ds.x.shape[-1]),
        "feature_names": list(train_ds.feature_names),
        "horizon_s": float(train_ds.horizon_s),
        "scaler": scaler.to_dict(),
        "seed": seed,
        "is_uncertainty": is_uncertainty,
        "best_val_loss": best_val_loss,
    }
    torch.save(payload, ckpt_path)

    if history_csv_path is not None:
        hpath = Path(history_csv_path)
        hpath.parent.mkdir(parents=True, exist_ok=True)
        with hpath.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=["epoch", "loss_type", "train_loss", "val_loss"])
            writer.writeheader()
            writer.writerows(history)

    return {
        "checkpoint_path": str(ckpt_path),
        "best_val_loss": best_val_loss,
        "epochs_run": len(history),
        "is_uncertainty": is_uncertainty,
        "history": history,
    }


def load_checkpoint(checkpoint_path: str | Path, device: str = "cpu") -> tuple[nn.Module, FeatureScaler, dict[str, Any]]:
    """Load a saved model checkpoint, scaler, and metadata."""
    ckpt = Path(checkpoint_path)
    if not ckpt.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {ckpt}. Train a model first with: "
            "python -m indoor_nav.cli train --model tcn --config configs/tcn.yaml"
        )
    payload = torch.load(ckpt, map_location=device, weights_only=False)
    model = build_model(payload["model_cfg"], input_dim=int(payload["input_dim"])).to(device)
    model.load_state_dict(payload["model_state_dict"])
    model.eval()
    scaler = FeatureScaler.from_dict(payload["scaler"])
    return model, scaler, payload


def predict_windows(
    model: nn.Module,
    scaler: FeatureScaler,
    x_windows: np.ndarray,
    device: str = "cpu",
    batch_size: int = 128,
) -> dict[str, np.ndarray]:
    """Run batched inference returning displacement mean and optional 2x2 covariance."""
    model.eval()
    x_scaled = scaler.transform(x_windows)
    means: list[np.ndarray] = []
    covs: list[np.ndarray] = []
    is_unc = isinstance(model, UncertaintyInertialModel)

    with torch.no_grad():
        for i in range(0, len(x_scaled), batch_size):
            xb = torch.tensor(x_scaled[i : i + batch_size], dtype=torch.float32, device=device)
            if is_unc:
                out = model(xb)
                means.append(out["mean"].cpu().numpy())
                covs.append(out["cov"].cpu().numpy())
            else:
                means.append(model(xb).cpu().numpy())

    result: dict[str, np.ndarray] = {
        "mean": np.concatenate(means, axis=0) if means else np.zeros((0, 2), dtype=float),
    }
    if is_unc:
        result["cov"] = np.concatenate(covs, axis=0) if covs else np.zeros((0, 2, 2), dtype=float)
    return result


def integrate_window_displacements(
    timestamps_s: np.ndarray,
    displacements_xy: np.ndarray,
    horizon_s: float,
    initial_xy: tuple[float, float] = (0.0, 0.0),
) -> tuple[np.ndarray, np.ndarray]:
    """Integrate overlapping window displacement predictions into a 2D trajectory."""
    ts = np.asarray(timestamps_s, dtype=float)
    dxy = np.asarray(displacements_xy, dtype=float)
    if len(ts) == 0:
        return np.zeros((0,), dtype=float), np.zeros((0, 2), dtype=float)

    pos = np.zeros((len(ts), 2), dtype=float)
    pos[0] = np.array(initial_xy, dtype=float)
    for i in range(1, len(ts)):
        dt = float(ts[i] - ts[i - 1])
        scale = np.clip(dt / max(horizon_s, 1e-6), 0.0, 3.0)
        pos[i] = pos[i - 1] + scale * dxy[i - 1]
    return ts, pos
