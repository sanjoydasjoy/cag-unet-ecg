"""Shared utilities for running *vendored official* single-lead denoisers.

Some baselines (e.g. DeScoD-ECG) are released as **single-lead** denoisers with a
fixed input length / native sampling rate. To compare them fairly against the
12-lead, 500 Hz, anchored-normalized Stage-3 tensors used by the M-models, we
adapt shapes with :class:`SingleLeadSegmentAdapter`:

  1. resample 500 Hz -> the model's native rate (if different),
  2. split each lead into fixed-length segments the model expects,
  3. run the *official* model on each segment (callable bound by the wrapper),
  4. stitch segments back and resample to 500 Hz.

This module contains **no model architecture** — only deterministic shape math.
The actual network is the official, vendored code imported directly by each
baseline wrapper.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import Callable

import numpy as np
import torch
from scipy.signal import resample_poly


class BaselineNotConfiguredError(RuntimeError):
    """Raised when vendored official code or trained weights are missing."""


@dataclass
class SingleLeadSegmentAdapter:
    """Adapts a single-lead segment denoiser to (B, T, 12) @ 500 Hz.

    Parameters
    ----------
    run_segments: callable mapping ``(N, L)`` segments at ``model_fs_hz`` to
        denoised ``(N, L)`` segments. Bound to the *official* model by the wrapper.
    model_fs_hz: native sampling rate the official model was trained at.
    segment_length: native input length (samples) the official model expects.
    io_fs_hz: sampling rate of the pipeline tensors (500 Hz here).
    """

    run_segments: Callable[[torch.Tensor], torch.Tensor]
    model_fs_hz: float
    segment_length: int
    io_fs_hz: float = 500.0

    def __post_init__(self) -> None:
        if self.model_fs_hz <= 0 or self.segment_length <= 0:
            raise ValueError("model_fs_hz and segment_length must be positive.")

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, 12) -> process each (B, lead) time series independently.
        b, t, c = x.shape
        device, dtype = x.device, x.dtype
        np_x = x.detach().cpu().numpy().astype(np.float64)

        frac = Fraction(self.model_fs_hz / self.io_fs_hz).limit_denominator(1000)
        up, down = frac.numerator, frac.denominator

        out = np.empty_like(np_x)
        for bi in range(b):
            for ci in range(c):
                out[bi, :, ci] = self._denoise_1d(np_x[bi, :, ci], up, down)[:t]
        return torch.from_numpy(np.ascontiguousarray(out, dtype=np.float32)).to(device=device, dtype=dtype)

    def _denoise_1d(self, sig: np.ndarray, up: int, down: int) -> np.ndarray:
        n0 = sig.shape[0]
        sig_m = resample_poly(sig, up, down) if (up, down) != (1, 1) else sig
        nm = sig_m.shape[0]

        seg = int(self.segment_length)
        pad = (-nm) % seg
        if pad:
            sig_m = np.pad(sig_m, (0, pad), mode="reflect")
        segments = sig_m.reshape(-1, seg)

        seg_t = torch.from_numpy(np.ascontiguousarray(segments, dtype=np.float32))
        den_t = self.run_segments(seg_t)
        den = den_t.detach().cpu().numpy().astype(np.float64).reshape(-1)[:nm]

        den_io = resample_poly(den, down, up) if (up, down) != (1, 1) else den
        return den_io[:n0] if den_io.shape[0] >= n0 else np.pad(den_io, (0, n0 - den_io.shape[0]), mode="edge")
