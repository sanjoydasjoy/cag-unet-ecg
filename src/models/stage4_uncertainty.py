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


DEFAULT_SCOUT_DILATIONS: tuple[int, int, int] = (1, 16, 64)


def receptive_field(kernel_size: int, dilations: tuple[int, ...]) -> int:
    """Receptive field (samples) of stacked stride-1 convolutions."""
    return 1 + sum((int(kernel_size) - 1) * int(d) for d in dilations)


class Stage4ScoutCNN(nn.Module):
    """Lightweight 1D CNN scout network for MC-dropout uncertainty and the reliability head.

    Constraints:
    - No pooling / no downsampling; preserves temporal resolution
    - Dilated convolutions: default dilations (1, 16, 64) with kernel 9 give a receptive field of
      649 samples (1.3 s at 500 Hz), long enough to see baseline drift and lead-off episodes. The
      thesis version used dilation 1 everywhere (25 samples = 50 ms), which a controlled toy test
      showed is too short for slow artifacts (drift detection AUROC 0.75 vs 0.94).
    - Uses nn.Dropout (not Dropout1d)
    """

    def __init__(
        self,
        in_channels: int = 12,
        hidden_channels: int = 48,
        kernel_size: int = 9,
        dropout_p: float = 0.15,
        dilations: tuple[int, int, int] = DEFAULT_SCOUT_DILATIONS,
    ) -> None:
        super().__init__()
        if len(dilations) != 3:
            raise ValueError(f"Stage4ScoutCNN expects 3 dilations; got {dilations}")
        d1, d2, d3 = (int(d) for d in dilations)
        self.dilations = (d1, d2, d3)
        self.conv1 = nn.Conv1d(in_channels, hidden_channels, kernel_size, padding=_same_pad_1d(kernel_size, d1), dilation=d1)
        self.drop1 = nn.Dropout(p=dropout_p)
        self.conv2 = nn.Conv1d(hidden_channels, hidden_channels, kernel_size, padding=_same_pad_1d(kernel_size, d2), dilation=d2)
        self.drop2 = nn.Dropout(p=dropout_p)
        self.conv3 = nn.Conv1d(hidden_channels, hidden_channels, kernel_size, padding=_same_pad_1d(kernel_size, d3), dilation=d3)
        self.drop3 = nn.Dropout(p=dropout_p)
        self.proj = nn.Conv1d(hidden_channels, in_channels, kernel_size=1, padding=0)

    def forward(self, x_cf: torch.Tensor, return_features: bool = False):
        # x_cf: [B, C, T]; features: [B, hidden, T] after the last dropout
        x = F.relu(self.conv1(x_cf))
        x = self.drop1(x)
        x = F.relu(self.conv2(x))
        x = self.drop2(x)
        x = F.relu(self.conv3(x))
        x = self.drop3(x)
        out = self.proj(x)
        return (out, x) if return_features else out


@dataclass(frozen=True)
class Stage4MCOutputs:
    """Stage 4 contract requested by user."""

    uncertainty_map: torch.Tensor  # [B, C, T] or [B, T, C]
    rough_prediction: torch.Tensor  # mean prediction, same layout
    reliability_lead_logits: torch.Tensor | None = None  # [B, 12, T] or [B, T, 12]; mean over MC passes
    reliability_electrode_logits: torch.Tensor | None = None  # [B, 10, T] or [B, T, 10]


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
        reliability_head: bool = False,
        n_electrodes: int = 10,
        dilations: tuple[int, int, int] = DEFAULT_SCOUT_DILATIONS,
    ) -> None:
        super().__init__()
        self.n_leads = int(n_leads)
        self.eps = float(eps)
        self.backbone = Stage4ScoutCNN(
            in_channels=self.n_leads,
            hidden_channels=int(hidden_channels),
            kernel_size=int(kernel_size),
            dropout_p=float(dropout_p),
            dilations=tuple(dilations),
        )
        # Supervised reliability heads (time-resolved lead- and electrode-level corruption severity logits).
        self.rel_lead: nn.Conv1d | None = None
        self.rel_electrode: nn.Conv1d | None = None
        if reliability_head:
            self.rel_lead = nn.Conv1d(int(hidden_channels), self.n_leads, kernel_size=1)
            self.rel_electrode = nn.Conv1d(int(hidden_channels), int(n_electrodes), kernel_size=1)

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
        lead_logits = []
        electrode_logits = []
        for _ in range(int(num_passes)):
            if self.rel_lead is None:
                preds.append(self.backbone(x_cf))
            else:
                pred, feats = self.backbone(x_cf, return_features=True)
                preds.append(pred)
                lead_logits.append(self.rel_lead(feats))
                electrode_logits.append(self.rel_electrode(feats))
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
        rel_lead = rel_electrode = None
        if lead_logits:
            rel_lead = _from_channels_first(torch.stack(lead_logits, dim=0).mean(dim=0), layout)
            rel_electrode = _from_channels_first(torch.stack(electrode_logits, dim=0).mean(dim=0), layout)
        return Stage4MCOutputs(
            uncertainty_map=uncertainty,
            rough_prediction=rough,
            reliability_lead_logits=rel_lead,
            reliability_electrode_logits=rel_electrode,
        )

