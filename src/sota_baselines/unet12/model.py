"""Multi-lead 1D U-Net denoiser (12 leads in, 12 leads out) - the multi-lead CONTROL baseline.

Purpose: the published deep baselines (CBAM-DAE, DeScoD-ECG, ...) are single-lead,
512-sample models. Without a multi-lead baseline, any gain of the proposed model could be explained simply by "it sees
all 12 leads". This U-Net sees all 12 leads and the whole 10 s record, with no Stage 4 / reliability / conditioning, so
the comparison isolates the contribution of artifact-awareness.

Architecture: standard U-Net (Ronneberger et al., MICCAI 2015) in 1D. Four resolution levels (stride-2 convolutions down,
nearest-neighbour x2 + convolution up), skip connections by concatenation, GroupNorm + GELU blocks, residual output
(denoised = input + correction) with a zero-initialised output layer, so training starts at the identity. Default
widths (16, 32, 64, 128) give 517.3 K parameters (measured), matching the proposed model at width 128
(M0 509 K, M1 520 K, M2 561 K).
"""

from __future__ import annotations

import math

import torch
from torch import nn

DEFAULT_WIDTHS: tuple[int, ...] = (16, 32, 64, 128)


def _block(c_in: int, c_out: int, kernel: int) -> nn.Sequential:
    pad = kernel // 2
    return nn.Sequential(
        nn.Conv1d(c_in, c_out, kernel, padding=pad),
        nn.GroupNorm(math.gcd(8, c_out), c_out),
        nn.GELU(),
        nn.Conv1d(c_out, c_out, kernel, padding=pad),
        nn.GroupNorm(math.gcd(8, c_out), c_out),
        nn.GELU(),
    )


class UNet12(nn.Module):
    def __init__(self, n_leads: int = 12, widths: tuple[int, ...] = DEFAULT_WIDTHS, kernel: int = 9) -> None:
        super().__init__()
        if len(widths) < 2:
            raise ValueError("UNet12 needs at least two levels")
        self.n_leads = int(n_leads)
        self.widths = tuple(int(w) for w in widths)
        self.factor = 2 ** (len(self.widths) - 1)
        self.enc = nn.ModuleList()
        self.down = nn.ModuleList()
        c_prev = self.n_leads
        for i, w in enumerate(self.widths):
            self.enc.append(_block(c_prev, w, kernel))
            if i < len(self.widths) - 1:
                self.down.append(nn.Conv1d(w, w, kernel_size=4, stride=2, padding=1))
            c_prev = w
        self.up = nn.ModuleList()
        self.dec = nn.ModuleList()
        for i in range(len(self.widths) - 1, 0, -1):
            self.up.append(nn.Conv1d(self.widths[i], self.widths[i - 1], kernel_size=5, padding=2))
            self.dec.append(_block(2 * self.widths[i - 1], self.widths[i - 1], kernel))
        self.out = nn.Conv1d(self.widths[0], self.n_leads, kernel_size=1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x_btc: torch.Tensor) -> torch.Tensor:
        """(B, T, 12) -> (B, T, 12); any T (replicate-padded internally to a multiple of 2**levels)."""
        return self._run(x_btc)[0]

    def _run(self, x_btc: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, int]:
        """Returns (denoised (B, T, 12), decoder features (B, widths[0], T_padded), original length)."""
        if x_btc.ndim != 3 or x_btc.shape[-1] != self.n_leads:
            raise ValueError(f"UNet12 expects (B, T, {self.n_leads}); got {tuple(x_btc.shape)}")
        t0 = x_btc.shape[1]
        pad = (-t0) % self.factor
        x = x_btc.transpose(1, 2)
        if pad:
            x = torch.cat([x, x[:, :, -1:].expand(-1, -1, pad)], dim=2)
        skips = []
        h = x
        for i, block in enumerate(self.enc):
            h = block(h)
            if i < len(self.down):
                skips.append(h)
                h = self.down[i](h)
        for up, dec in zip(self.up, self.dec):
            h = up(h.repeat_interleave(2, dim=2))
            h = dec(torch.cat([h, skips.pop()], dim=1))
        y = x + self.out(h)
        return y[:, :, :t0].transpose(1, 2), h, t0


class UNet12Reliability(UNet12):
    """U-Net denoiser with the same supervised reliability outputs as the proposed model.

    Two small heads read the full-resolution decoder features and predict, per time step, the corruption severity of
    each of the 12 leads and of each of the 10 electrodes (logits; sigmoid = reliability-style severity in [0, 1]),
    trained against the simulator's ground truth with the same binary cross-entropy and weights as the proposed model.
    The denoising path is unchanged: ``forward`` returns the reconstruction only, exactly like ``UNet12``
    (multi-task learning, the analogue of rung R1: reliability head without conditioning).
    """

    def __init__(self, n_leads: int = 12, widths: tuple[int, ...] = DEFAULT_WIDTHS, kernel: int = 9, n_electrodes: int = 10,
                 head_width: int = 32) -> None:
        super().__init__(n_leads=n_leads, widths=widths, kernel=kernel)
        self.n_electrodes = int(n_electrodes)
        self.rel_trunk = nn.Sequential(nn.Conv1d(self.widths[0], head_width, kernel, padding=kernel // 2), nn.GELU())
        self.rel_lead = nn.Conv1d(head_width, self.n_leads, 1)
        self.rel_electrode = nn.Conv1d(head_width, self.n_electrodes, 1)

    def forward_with_reliability(self, x_btc: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """(reconstruction (B, T, 12), lead-severity logits (B, T, 12), electrode-severity logits (B, T, 10))."""
        y, h, t0 = self._run(x_btc)
        r = self.rel_trunk(h)
        return y, self.rel_lead(r)[:, :, :t0].transpose(1, 2), self.rel_electrode(r)[:, :, :t0].transpose(1, 2)
