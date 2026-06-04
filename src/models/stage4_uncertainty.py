from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch
from torch import nn
from torch.nn import functional as F

Layout = Literal["channels_first", "channels_last"]


def _same_pad_1d(kernel_size: int, dilation: int = 1) -> int:
    # For stride=1: output length preserved with padding = dilation*(k-1)/2 for odd k.
    if kernel_size % 2 != 1:
        raise ValueError("kernel_size must be odd for same-padding without asymmetric pad.")
    return int(dilation * (kernel_size - 1) // 2)


def _to_channels_first(x: torch.Tensor, layout: Layout) -> torch.Tensor:
    if x.ndim != 3:
        raise ValueError(f"Stage4 expects rank-3 tensor [B,*,*], got {tuple(x.shape)}")
    if layout == "channels_first":
        return x
    # channels_last: [B, T, C] -> [B, C, T]
    return x.transpose(1, 2).contiguous()


def _from_channels_first(x_cf: torch.Tensor, layout: Layout) -> torch.Tensor:
    if layout == "channels_first":
        return x_cf
    # [B, C, T] -> [B, T, C]
    return x_cf.transpose(1, 2).contiguous()


class Stage4ScoutCNN(nn.Module):
    """Lightweight 1D CNN scout network for MC-dropout uncertainty.

    Constraints:
    - No pooling / no downsampling
    - Preserves temporal resolution
    - Uses nn.Dropout (not Dropout1d)
    """

    def __init__(
        self,
        in_channels: int = 12,
        hidden_channels: int = 48,
        kernel_size: int = 9,
        dropout_p: float = 0.15,
    ) -> None:
        super().__init__()
        pad = _same_pad_1d(kernel_size)
        self.conv1 = nn.Conv1d(in_channels, hidden_channels, kernel_size, padding=pad)
        self.drop1 = nn.Dropout(p=dropout_p)
        self.conv2 = nn.Conv1d(hidden_channels, hidden_channels, kernel_size, padding=pad)
        self.drop2 = nn.Dropout(p=dropout_p)
        self.conv3 = nn.Conv1d(hidden_channels, hidden_channels, kernel_size, padding=pad)
        self.drop3 = nn.Dropout(p=dropout_p)
        self.proj = nn.Conv1d(hidden_channels, in_channels, kernel_size=1, padding=0)

    def forward(self, x_cf: torch.Tensor) -> torch.Tensor:
        # x_cf: [B, C, T]
        x = F.relu(self.conv1(x_cf))
        x = self.drop1(x)
        x = F.relu(self.conv2(x))
        x = self.drop2(x)
        x = F.relu(self.conv3(x))
        x = self.drop3(x)
        return self.proj(x)


@dataclass(frozen=True)
class Stage4MCOutputs:
    """Stage 4 contract requested by user."""

    uncertainty_map: torch.Tensor  # [B, C, T] or [B, T, C]
    rough_prediction: torch.Tensor  # mean prediction, same layout


class Stage4MCUncertaintyEstimator(nn.Module):
    """Monte Carlo Dropout epistemic uncertainty estimator.

    Input/output layout is configurable:
    - channels_first: [B, C, T] (requested: [B, 12, 5000])
    - channels_last:  [B, T, C] (current runtime_graph layout)
    """

    def __init__(
        self,
        *,
        n_leads: int = 12,
        hidden_channels: int = 48,
        kernel_size: int = 9,
        dropout_p: float = 0.15,
        eps: float = 1e-8,
    ) -> None:
        super().__init__()
        self.n_leads = int(n_leads)
        self.eps = float(eps)
        self.backbone = Stage4ScoutCNN(
            in_channels=self.n_leads,
            hidden_channels=int(hidden_channels),
            kernel_size=int(kernel_size),
            dropout_p=float(dropout_p),
        )

    @staticmethod
    def _enable_dropout_only(m: nn.Module) -> None:
        # Keep module in eval, but force dropout stochasticity.
        m.eval()
        for mod in m.modules():
            if isinstance(mod, nn.Dropout):
                mod.train()

    def forward(
        self,
        x: torch.Tensor,
        *,
        num_passes: int = 5,
        layout: Layout = "channels_first",
        normalize: Literal["instance_mean", "none"] = "instance_mean",
    ) -> Stage4MCOutputs:
        if x.dtype != torch.float32:
            x = x.to(dtype=torch.float32)

        x_cf = _to_channels_first(x, layout)
        if x_cf.shape[1] != self.n_leads:
            raise ValueError(f"Stage4 expects {self.n_leads} leads on channel dim; got shape={tuple(x_cf.shape)}")

        # MC dropout: dropout stochastic, conv deterministic
        self._enable_dropout_only(self)
        preds = []
        for _ in range(int(num_passes)):
            preds.append(self.backbone(x_cf))
        stacked = torch.stack(preds, dim=0)  # [S, B, C, T]
        mean_cf = torch.mean(stacked, dim=0)
        var_cf = torch.var(stacked, dim=0, unbiased=False)

        if normalize == "instance_mean":
            # Per-sample normalization: divide by mean variance magnitude (no batch coupling).
            denom = torch.mean(var_cf, dim=(1, 2), keepdim=True) + self.eps
            var_cf = var_cf / denom
            # bounded continuous map [0, 1): 1 - exp(-x)
            var_cf = 1.0 - torch.exp(-torch.clamp(var_cf, min=0.0))

        uncertainty = _from_channels_first(var_cf, layout)
        rough = _from_channels_first(mean_cf, layout)
        return Stage4MCOutputs(uncertainty_map=uncertainty, rough_prediction=rough)

