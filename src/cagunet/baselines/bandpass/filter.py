"""Zero-phase Butterworth band-pass baseline (SciPy only, no learned parameters).

The 0.5-40 Hz pass band is the usual monitoring band: the high-pass removes baseline wander and the low-pass attenuates muscle
noise while keeping the QRS shape. ``filtfilt`` is used so that the filter adds no phase distortion.
"""

from __future__ import annotations

import numpy as np
import torch
from scipy.signal import butter, filtfilt, sosfiltfilt

from ..base import EXPECTED_FS_HZ, BaselineProvenance, ECGDenoiserBaseline


class BandpassDenoiser(ECGDenoiserBaseline):
    """Zero-phase Butterworth bandpass filter applied per lead.

    Parameters
    ----------
    fs_hz: sampling rate of the input (500 Hz in this study).
    low_hz: high-pass cutoff (default 0.5 Hz).
    high_hz: low-pass cutoff (default 40.0 Hz).
    order: Butterworth order (default 4). With ``filtfilt`` the effective order
        is doubled and phase is zero.
    """

    def __init__(
        self,
        fs_hz: float = EXPECTED_FS_HZ,
        low_hz: float = 0.5,
        high_hz: float = 40.0,
        order: int = 4,
    ) -> None:
        self.provenance = BaselineProvenance(
            name="bandpass",
            display_name=f"Butterworth bandpass {low_hz:g}-{high_hz:g} Hz",
            family="classical",
            paper="Classical diagnostic-bandwidth bandpass reference (no ML).",
            repository="",
            repository_commit="",
            deviations=(
                "Zero-phase filtering via scipy.signal.filtfilt (no phase distortion).",
            ),
        )
        super().__init__()

        if not (0.0 < low_hz < high_hz < fs_hz / 2.0):
            raise ValueError(
                f"Invalid band: require 0 < low ({low_hz}) < high ({high_hz}) < Nyquist ({fs_hz / 2.0})."
            )
        self.fs_hz = float(fs_hz)
        self.low_hz = float(low_hz)
        self.high_hz = float(high_hz)
        self.order = int(order)

        nyq = self.fs_hz / 2.0
        # Second-order-sections form is numerically more stable for filtfilt.
        self._sos = butter(
            self.order,
            [self.low_hz / nyq, self.high_hz / nyq],
            btype="bandpass",
            output="sos",
        )

    def denoise(self, x: torch.Tensor) -> torch.Tensor:
        # (B, T, 12) -> filter along the time axis (axis=1), per lead.
        arr = x.detach().cpu().numpy().astype(np.float64)
        # filtfilt/sosfiltfilt operate along a chosen axis; T is axis=1.
        try:
            filtered = sosfiltfilt(self._sos, arr, axis=1)
        except ValueError:
            # Fallback for very short segments where padlen exceeds signal length.
            b, a = butter(
                self.order,
                [self.low_hz / (self.fs_hz / 2.0), self.high_hz / (self.fs_hz / 2.0)],
                btype="bandpass",
            )
            filtered = filtfilt(b, a, arr, axis=1)
        out = np.ascontiguousarray(filtered, dtype=np.float32)
        return torch.from_numpy(out).to(device=x.device, dtype=x.dtype)
