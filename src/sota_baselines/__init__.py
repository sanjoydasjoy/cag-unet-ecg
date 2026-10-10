"""Reproducible, publication-safe SOTA baselines for ECG denoising.

This package provides a *comparison framework* for the Stage 2 -> Stage 7
pipeline. Every baseline is isolated from the M0/M1/M2 pipeline and is callable
only through the unified :class:`~sota_baselines.base.ECGDenoiserBaseline`
interface.

Research-integrity contract (see ``README.md`` for full provenance):
  * No model architecture is invented here. Deep-learning baselines
    (DeScoD-ECG, CBAM-DAE) delegate the network definition to *vendored
    official code* and refuse to run if that code/weights are absent.
  * The only fully self-contained baselines are the classical Butterworth
    bandpass filter (no learned parameters) and ``unet12``, a standard 1D U-Net
    (Ronneberger et al., 2015) defined here as the multi-lead CONTROL baseline:
    it sees all 12 leads but has no artifact-awareness.

All baselines operate on the *same* tensors the M-models are scored on:
anchored-normalized Stage-3 signals with canonical layout ``(B, T, 12)`` at
500 Hz (see ``thesis_pipeline.pipeline.tensor_layout``).
"""

from __future__ import annotations

from .base import BaselineProvenance, ECGDenoiserBaseline

__all__ = ["BaselineProvenance", "ECGDenoiserBaseline"]
