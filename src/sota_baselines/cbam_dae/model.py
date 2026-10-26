"""Faithful PyTorch port of CBAM-DAE (``AttentionSkipDAE2``).

Source paper
------------
W. Chorney, H. Wang, L. He, S. Lee, L.-W. Fan, "Convolutional block attention
autoencoder for denoising electrocardiograms," Biomedical Signal Processing and
Control, vol. 86, 105242, 2023.

Reference implementation (Keras/TensorFlow), translated layer-for-layer:
  repo:   https://github.com/weschorney/ecgdaecopy
  commit: ee7a7ef2ee7ffc88056d4cf723c78bbe9bed5b83 (branch master)
  file:   utils/dl_models.py  (classes: AttentionSkipDAE2, AttentionBlockBN,
          AttentionDeconvBN, CBAM, ChannelGate, SpatialGate)

This is a direct translation of the published architecture (NOT a guess). The
original repo ships no weights and has no license; we therefore reimplement the
architecture in PyTorch and train it ourselves (see scripts/.../train_cbam_dae.py).

Faithfulness notes / explicit choices
-------------------------------------
* Keras is channels-last (B, L, C); this port is channels-first (B, C, L).
* Keras ``LeakyReLU`` default alpha is 0.3 (NOT PyTorch's 0.01) -> we set 0.3.
* Conv kernel=16 with Keras ``padding='same'`` -> PyTorch ``padding='same'``
  (stride-1) and a computed transpose padding (pad=7, output_padding=0) that
  reproduces the exact 2x upsampling for kernel=16, stride=2.
* MaxPool1D(strides=2, padding='same') -> MaxPool1d(2, stride=2, ceil_mode=True).
* Channel attention = global-avg-pool over time then a length-3 conv over the
  channel axis (the repo's ECA-style ChannelGate, filters=1). Spatial attention =
  [mean,max] over channels then a length-7 conv. Both use sigmoid gating.
* Dropout rate 0.001 (the repo's default; it notes 0.1 for QTDB).
"""

from __future__ import annotations

import torch
import torch.nn as nn

_LEAKY = 0.3  # Keras LeakyReLU default alpha


class ChannelGate(nn.Module):
    """ECA-style channel attention (port of ChannelGate, kernel=3, filters=1)."""

    def __init__(self, kernel_size: int = 3) -> None:
        super().__init__()
        self.conv = nn.Conv1d(1, 1, kernel_size, padding="same")

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x: (B, C, L)
        pooled = x.mean(dim=2, keepdim=True)  # (B, C, 1) global avg over time
        m = pooled.transpose(1, 2)  # (B, 1, C): treat channels as a sequence
        m = torch.sigmoid(self.conv(m))  # (B, 1, C)
        m = m.transpose(1, 2)  # (B, C, 1)
        return x * m


class SpatialGate(nn.Module):
    """Spatial attention (port of SpatialGate, kernel=7, filters=1)."""

    def __init__(self, kernel_size: int = 7) -> None:
        super().__init__()
        self.conv = nn.Conv1d(2, 1, kernel_size, padding="same")

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x: (B, C, L)
        avg_ = x.mean(dim=1, keepdim=True)  # (B, 1, L)
        max_ = x.max(dim=1, keepdim=True).values  # (B, 1, L)
        cat = torch.cat([avg_, max_], dim=1)  # (B, 2, L)
        m = torch.sigmoid(self.conv(cat))  # (B, 1, L)
        return x * m


class CBAM(nn.Module):
    def __init__(self, channel_kernel: int = 3, spatial_kernel: int = 7, spatial: bool = True) -> None:
        super().__init__()
        self.channel = ChannelGate(channel_kernel)
        self.spatial = SpatialGate(spatial_kernel) if spatial else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.channel(x)
        if self.spatial is not None:
            x = self.spatial(x)
        return x


class AttentionBlockBN(nn.Module):
    """Encoder block: Conv -> BN -> LeakyReLU -> Dropout -> CBAM -> MaxPool(/2)."""

    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 16, dropout: float = 0.001) -> None:
        super().__init__()
        self.conv = nn.Conv1d(in_ch, out_ch, kernel_size, padding="same")
        self.bn = nn.BatchNorm1d(out_ch)
        self.act = nn.LeakyReLU(_LEAKY)
        self.dp = nn.Dropout(dropout)
        self.attention = CBAM(3, 7)
        self.pool = nn.MaxPool1d(2, stride=2, ceil_mode=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.act(self.bn(self.conv(x)))
        x = self.dp(x)
        x = self.attention(x)
        return self.pool(x)


class AttentionDeconvBN(nn.Module):
    """Decoder block: ConvT(x2) -> BN -> [LeakyReLU] -> Dropout -> CBAM."""

    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 16, linear: bool = False, dropout: float = 0.001) -> None:
        super().__init__()
        # pad=7, output_padding=0 reproduces exact 2x upsampling for k=16, stride=2.
        self.deconv = nn.ConvTranspose1d(in_ch, out_ch, kernel_size, stride=2, padding=7, output_padding=0)
        self.bn = nn.BatchNorm1d(out_ch)
        self.act = None if linear else nn.LeakyReLU(_LEAKY)
        self.dp = nn.Dropout(dropout)
        self.attention = CBAM(3, 7)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.bn(self.deconv(x))
        if self.act is not None:
            x = self.act(x)
        x = self.dp(x)
        return self.attention(x)


class CBAMDAE(nn.Module):
    """Port of ``AttentionSkipDAE2`` (signal_size=512), channels-first (B, 1, L)."""

    def __init__(self, dropout: float = 0.001) -> None:
        super().__init__()
        self.b1 = AttentionBlockBN(1, 16, dropout=dropout)
        self.b2 = AttentionBlockBN(16, 32, dropout=dropout)
        self.b3 = AttentionBlockBN(32, 64, dropout=dropout)
        self.b4 = AttentionBlockBN(64, 64, dropout=dropout)
        self.b5 = AttentionBlockBN(64, 1, dropout=dropout)
        self.d5 = AttentionDeconvBN(1, 64, dropout=dropout)
        self.d4 = AttentionDeconvBN(64, 64, dropout=dropout)
        self.d3 = AttentionDeconvBN(64, 32, dropout=dropout)
        self.d2 = AttentionDeconvBN(32, 16, dropout=dropout)
        self.d1 = AttentionDeconvBN(16, 1, linear=True, dropout=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x: (B, 1, L)
        enc1 = self.b1(x)
        enc2 = self.b2(enc1)
        enc3 = self.b3(enc2)
        enc4 = self.b4(enc3)
        enc5 = self.b5(enc4)
        dec5 = self.d5(enc5)
        dec4 = self.d4(dec5 + enc4)
        dec3 = self.d3(dec4 + enc3)
        dec2 = self.d2(dec3 + enc2)
        dec1 = self.d1(dec2 + enc1)
        return dec1


class CbamDaeFullRecord(nn.Module):
    """CBAM-DAE applied to a whole 12-lead record: every lead is cut into non-overlapping 512-sample windows (the
    published input size), denoised independently, and stitched back. Input/output (B, T, 12) or (T, 12).

    One definition for training and evaluation, so the baseline is trained exactly as it is scored. The last window
    is reflect-padded; the padding is cropped from the output.
    """

    def __init__(self, segment_length: int = 512, dropout: float = 0.001) -> None:
        super().__init__()
        self.segment_length = int(segment_length)
        self.net = CBAMDAE(dropout=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        squeeze = x.ndim == 2
        x = x.unsqueeze(0) if squeeze else x
        b, t, c = x.shape
        seg = self.segment_length
        pad = (-t) % seg
        xc = x.permute(0, 2, 1)  # (B, C, T)
        if pad:
            xc = torch.nn.functional.pad(xc, (0, pad), mode="reflect")
        n = xc.shape[-1] // seg
        segments = xc.reshape(b * c * n, 1, seg)
        out = self.net(segments).reshape(b, c, n * seg)[..., :t].permute(0, 2, 1)
        return out.squeeze(0) if squeeze else out
