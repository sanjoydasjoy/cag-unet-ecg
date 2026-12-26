"""12-lead 1-D U-Net denoiser, the multi-lead control baseline.

It sees all twelve leads over the whole 10 s record but has no corruption estimator and no conditioning, so a comparison with
the proposed model isolates the effect of the artifact-aware components.

Architecture: U-Net (Ronneberger et al., MICCAI 2015) in 1-D with four resolution levels (stride-2 convolutions down,
nearest-neighbour upsampling and convolution up), concatenated skip connections, GroupNorm + GELU blocks and a residual output
whose last layer is zero-initialised, so training starts at the identity. The default widths (16, 32, 64, 128) give 517,292
parameters.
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






