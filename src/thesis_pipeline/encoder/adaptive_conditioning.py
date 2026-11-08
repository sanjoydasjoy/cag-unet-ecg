"""Stage 5 encoder: CNN + Transformer, conditioned on Stage 4 (uncertainty U, reliability R).

Variants (identical everywhere except how Stage 4 information enters):
  m0  ECG only. No conditioning modules are built.
  m1  Input concatenation: [ECG, U (, R)] with Stage 4 detached.
  m2  Learned conditioning: gated residual of the conditioning map added to the input, and residual temporal
      FiLM on the convolutional features (gamma = 1 + delta, beta; zero-initialised so training starts at identity).

Backbones:
  v1  thesis backbone: conv stem at full resolution, Transformer over all T samples (no positional encoding).
  v2  conv stem, 4x strided downsampling, sinusoidal positional encoding, Transformer over T/4 tokens,
      nearest-neighbour upsampling with a full-resolution skip connection (U-Net-style). Attention cost is 16x lower.
  u1  convolutional U-Net trunk (the same 4-level design and widths as the U-Net control baseline,
      sota_baselines.unet12), no Transformer; the M2 FiLM acts on the bottleneck features (8x downsampled, receptive
      field over several beats) and the full-resolution decoder output is projected to d_model for the Stage 6 head.
      Isolates the artifact-aware parts (Stage 4 reliability, conditioning, reliability-weighted completion) on the
      strongest plain baseline.

Changes vs the thesis implementation: modules a variant does not use are no
longer built (they inflated M0/M1 parameter counts by 52K); the fixed, non-learned input FiLM (which amplified the
leads with higher uncertainty) is removed; the temporal FiLM is residual instead of multiplying features by a
near-zero random gamma at initialisation.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Literal, cast

import torch
from torch import nn

if TYPE_CHECKING:  # annotation only: a runtime import would create the cycle pipeline -> encoder -> pipeline
    from thesis_pipeline.pipeline.tensor_contracts import Stage5Inputs

Variant = Literal["m0", "m1", "m2"]
Backbone = Literal["v1", "v2", "u1"]
DOWNSAMPLE = 4
UNET_WIDTHS: tuple[int, ...] = (16, 32, 64, 128)  # = sota_baselines.unet12.DEFAULT_WIDTHS (u1 backbone)


def sinusoidal_positions(length: int, d_model: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """(length, d_model) fixed sinusoidal positional encoding (Vaswani et al., 2017)."""
    position = torch.arange(length, device=device, dtype=torch.float32)[:, None]
    div = torch.exp(torch.arange(0, d_model, 2, device=device, dtype=torch.float32) * (-math.log(10000.0) / d_model))
    pe = torch.zeros(length, d_model, device=device, dtype=torch.float32)
    pe[:, 0::2] = torch.sin(position * div)
    pe[:, 1::2] = torch.cos(position * div[: pe[:, 1::2].shape[1]])
    return pe.to(dtype)


class _ResidualFiLM(nn.Module):
    """Temporal FiLM: features * (1 + delta_gamma) + beta, computed from the conditioning map; identity at init."""

    def __init__(self, cond_channels: int, d_model: int, stride: int = 1) -> None:
        super().__init__()
        self.stride = int(stride)
        self.net = nn.Sequential(
            nn.Conv1d(cond_channels, 64, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv1d(64, 2 * d_model, kernel_size=3, padding=1),
        )
        nn.init.zeros_(self.net[2].weight)
        nn.init.zeros_(self.net[2].bias)

    def forward(self, feats_bct: torch.Tensor, cond_btc: torch.Tensor) -> torch.Tensor:
        cond = cond_btc
        if self.stride > 1:  # deterministic average pooling by reshape (T is padded to a multiple of stride)
            b, t, c = cond.shape
            cond = cond.reshape(b, t // self.stride, self.stride, c).mean(dim=2)
        delta_gamma, beta = torch.chunk(self.net(cond.transpose(1, 2)), chunks=2, dim=1)
        if delta_gamma.shape != feats_bct.shape:
            raise ValueError(f"FiLM shape mismatch: film={tuple(delta_gamma.shape)} feats={tuple(feats_bct.shape)}")
        return feats_bct * (1.0 + delta_gamma) + beta


class FailureAwareEncoderTorch(nn.Module):
    """Stage 5 torch-native encoder (see module docstring)."""

    def __init__(
        self,
        n_leads: int = 12,
        d_model: int = 128,
        nhead: int = 8,
        num_layers: int = 2,
        conv_kernel: int = 7,
        dropout: float = 0.1,
        model_variant: Variant = "m2",
        reliability_conditioning: bool = False,
        backbone: Backbone = "v1",
    ) -> None:
        super().__init__()
        variant = str(model_variant).lower()
        if variant not in {"m0", "m1", "m2"}:
            raise ValueError(f"Unsupported model_variant: {model_variant}")
        if backbone not in ("v1", "v2", "u1"):
            raise ValueError(f"Unsupported backbone: {backbone}")
        if int(d_model) % int(nhead) != 0:
            raise ValueError(f"d_model={d_model} must be divisible by nhead={nhead}")
        self.n_leads = int(n_leads)
        self.d_model = int(d_model)
        self.model_variant = cast(Variant, variant)
        self.backbone = cast(Backbone, backbone)
        self.reliability_conditioning = bool(reliability_conditioning)
        self.film_enabled = True  # set False by the conditioning ablation "FiLM off"
        self.cond_channels = self.n_leads * (2 if self.reliability_conditioning else 1)
        self.encoder_input_channels = (
            self.n_leads + self.cond_channels if self.model_variant == "m1" else self.n_leads
        )

        if self.model_variant == "m2":
            # Gated residual of the conditioning map, added to the input ECG (learned, per lead).
            self.m2_cond_proj = nn.Sequential(nn.Linear(self.cond_channels, self.n_leads), nn.Tanh())
            self.m2_cond_norm = nn.LayerNorm(self.n_leads)
            self.m2_cond_gate = nn.Sequential(nn.Linear(self.cond_channels, self.n_leads), nn.Sigmoid())
            if backbone == "u1":
                film_channels, film_stride = UNET_WIDTHS[-1], 2 ** (len(UNET_WIDTHS) - 1)
            else:
                film_channels, film_stride = self.d_model, (DOWNSAMPLE if backbone == "v2" else 1)
            self.m2_film = _ResidualFiLM(self.cond_channels, film_channels, stride=film_stride)

        if self.backbone == "u1":
            self._build_u1()
            return
        pad = conv_kernel // 2
        if self.backbone == "v1":
            self.temporal_conv = nn.Sequential(
                nn.Conv1d(self.encoder_input_channels, self.d_model, kernel_size=conv_kernel, padding=pad),
                nn.GELU(),
                nn.Conv1d(self.d_model, self.d_model, kernel_size=3, padding=1),
                nn.GELU(),
            )
        else:
            half = self.d_model // 2
            self.stem = nn.Sequential(
                nn.Conv1d(self.encoder_input_channels, half, kernel_size=conv_kernel, padding=pad),
                nn.GELU(),
            )
            self.down = nn.Sequential(
                nn.Conv1d(half, self.d_model, kernel_size=5, stride=2, padding=2),
                nn.GELU(),
                nn.Conv1d(self.d_model, self.d_model, kernel_size=5, stride=2, padding=2),
                nn.GELU(),
            )
            self.up = nn.Sequential(nn.Conv1d(self.d_model, self.d_model, kernel_size=5, padding=2), nn.GELU())
            self.skip = nn.Conv1d(half, self.d_model, kernel_size=1)
            self.fuse = nn.Sequential(nn.Conv1d(self.d_model, self.d_model, kernel_size=3, padding=1), nn.GELU())

        layer = nn.TransformerEncoderLayer(
            d_model=self.d_model,
            nhead=nhead,
            dim_feedforward=self.d_model * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(self.d_model)

    def _build_u1(self, kernel: int = 9) -> None:
        from sota_baselines.unet12.model import _block  # same blocks as the U-Net control baseline

        w = UNET_WIDTHS
        self.u_factor = 2 ** (len(w) - 1)
        self.u_enc, self.u_down = nn.ModuleList(), nn.ModuleList()
        c_prev = self.encoder_input_channels
        for i, c in enumerate(w):
            self.u_enc.append(_block(c_prev, c, kernel))
            if i < len(w) - 1:
                self.u_down.append(nn.Conv1d(c, c, kernel_size=4, stride=2, padding=1))
            c_prev = c
        self.u_up, self.u_dec = nn.ModuleList(), nn.ModuleList()
        for i in range(len(w) - 1, 0, -1):
            self.u_up.append(nn.Conv1d(w[i], w[i - 1], kernel_size=5, padding=2))
            self.u_dec.append(_block(2 * w[i - 1], w[i - 1], kernel))
        self.u_proj = nn.Sequential(nn.Conv1d(w[0], self.d_model, kernel_size=1), nn.GELU())
        self.norm = nn.LayerNorm(self.d_model)

    def _encode_u1(self, xb: torch.Tensor, cond: torch.Tensor | None) -> torch.Tensor:
        t0 = xb.shape[1]
        pad = (-t0) % self.u_factor
        if pad:  # replicate-pad time to a multiple of 2**levels (exact down/up path); cropped at the end
            xb = torch.cat([xb, xb[:, -1:, :].expand(-1, pad, -1)], dim=1)
            if cond is not None:
                cond = torch.cat([cond, cond[:, -1:, :].expand(-1, pad, -1)], dim=1)
        h = xb.transpose(1, 2)
        skips = []
        for i, block in enumerate(self.u_enc):
            h = block(h)
            if i < len(self.u_down):
                skips.append(h)
                h = self.u_down[i](h)
        h = self._apply_film(h.transpose(1, 2), cond).transpose(1, 2)  # bottleneck (B, 128, T/8)
        for up, dec in zip(self.u_up, self.u_dec):
            h = up(h.repeat_interleave(2, dim=2))
            h = dec(torch.cat([h, skips.pop()], dim=1))
        return self.norm(self.u_proj(h).transpose(1, 2)[:, :t0, :])

    # -- conditioning map ------------------------------------------------------------------------
    def _conditioning(self, stage5_inputs: Stage5Inputs, batch: bool) -> torch.Tensor:
        u = stage5_inputs.uncertainty_outputs.uncertainty_maps
        if not isinstance(u, torch.Tensor):
            raise TypeError("FailureAwareEncoderTorch requires torch tensor contracts.")
        parts = [u]
        if self.reliability_conditioning:
            r = stage5_inputs.uncertainty_outputs.reliability_lead
            if not isinstance(r, torch.Tensor):
                raise ValueError("reliability_conditioning=True requires Stage 4 reliability_lead (enable the reliability head).")
            parts.append(r)
        cond = torch.cat(parts, dim=-1)
        return cond.unsqueeze(0) if (batch and cond.ndim == 2) else cond

    def _apply_film(self, feats_btd: torch.Tensor, cond: torch.Tensor | None) -> torch.Tensor:
        if self.model_variant != "m2" or not self.film_enabled or cond is None:
            return feats_btd
        return self.m2_film(feats_btd.transpose(1, 2), cond).transpose(1, 2)

    # -- forward -------------------------------------------------------------------------------
    def encode(self, stage5_inputs: Stage5Inputs) -> tuple[Stage5Inputs, torch.Tensor]:
        x = stage5_inputs.ecg_tensor
        if not isinstance(x, torch.Tensor):
            raise TypeError("FailureAwareEncoderTorch requires torch tensor contracts.")
        if x.ndim not in (2, 3):
            raise ValueError(f"Stage 5 expected rank-2/3 tensor, got {tuple(x.shape)}")
        unbatched = x.ndim == 2
        xb = x.unsqueeze(0) if unbatched else x

        cond = None
        if self.model_variant == "m2":
            cond = self._conditioning(stage5_inputs, batch=True)
            gate = self.m2_cond_gate(cond.mean(dim=1)).unsqueeze(1)  # (B, 1, 12) per-lead gate from the record summary
            xb = xb + gate * self.m2_cond_norm(self.m2_cond_proj(cond))
        elif self.model_variant == "m1":
            xb = torch.cat([xb, self._conditioning(stage5_inputs, batch=True).detach()], dim=-1)
        if xb.shape[-1] != self.encoder_input_channels:
            raise ValueError(f"Input channel mismatch: expected {self.encoder_input_channels}, got {xb.shape[-1]}")

        if self.backbone == "u1":
            latent = self._encode_u1(xb, cond)
        elif self.backbone == "v1":
            feats = self.temporal_conv(xb.transpose(1, 2)).transpose(1, 2)
            feats = self._apply_film(feats, cond)
            latent = self.norm(self.transformer(feats))
        else:
            latent = self._encode_v2(xb, cond)
        return stage5_inputs, (latent.squeeze(0) if unbatched else latent)

    def _encode_v2(self, xb: torch.Tensor, cond: torch.Tensor | None) -> torch.Tensor:
        t0 = xb.shape[1]
        pad = (-t0) % DOWNSAMPLE
        if pad:  # replicate-pad time so the 4x down/up path is exact; cropped at the end
            xb = torch.cat([xb, xb[:, -1:, :].expand(-1, pad, -1)], dim=1)
            if cond is not None:
                cond = torch.cat([cond, cond[:, -1:, :].expand(-1, pad, -1)], dim=1)
        full = self.stem(xb.transpose(1, 2))  # (B, d/2, T)
        low = self.down(full).transpose(1, 2)  # (B, T/4, d)
        low = self._apply_film(low, cond)
        low = low + sinusoidal_positions(low.shape[1], self.d_model, low.device, low.dtype)[None]
        low = self.transformer(low)
        up = low.transpose(1, 2).repeat_interleave(DOWNSAMPLE, dim=2)  # nearest upsampling (deterministic)
        merged = self.fuse(self.up(up) + self.skip(full))
        return self.norm(merged.transpose(1, 2)[:, :t0, :])
