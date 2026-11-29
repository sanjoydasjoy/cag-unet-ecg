"""Baseline denoisers behind one interface (:class:`~cagunet.baselines.base.ECGDenoiserBaseline`):

* ``bandpass``: Butterworth band-pass filter, no learned parameters;
* ``cbam_dae``: PyTorch port of the CBAM denoising autoencoder of Chorney et al. (2023), applied lead by lead;
* ``unet12``: a 1-D U-Net with all twelve leads as input and output.

All baselines read the same corrupted, filtered and normalized tensors ``(B, T, 12)`` at 500 Hz as the proposed model.
"""

from __future__ import annotations

from .base import BaselineProvenance, ECGDenoiserBaseline

__all__ = ["BaselineProvenance", "ECGDenoiserBaseline"]
