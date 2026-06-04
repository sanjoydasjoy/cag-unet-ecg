from __future__ import annotations

from typing import Any

import numpy as np

from thesis_pipeline.corruption.spatial import broadcast_noise_to_leads, choose_regional_leads
from thesis_pipeline.corruption.snr import SNRController
from thesis_pipeline.corruption.structural import apply_dropout


class LatentCorruptionMixer:
    """Apply additive corruptions parameterized by latent condition variables."""

    def __init__(self, sampler, rng: np.random.Generator) -> None:
        self.sampler = sampler
        self.rng = rng

    def _broadcast_noise(self, clean: np.ndarray, noise_1d: np.ndarray) -> np.ndarray:
        if clean.ndim == 1:
            return noise_1d
        return broadcast_noise_to_leads(noise_1d, n_leads=int(clean.shape[1]), lead_indices=None)

    def apply(self, clean_ecg: np.ndarray, params: dict[str, Any], structural_length: int = 200) -> np.ndarray:
        clean = np.asarray(clean_ecg, dtype=np.float32)
        if clean.ndim not in (1, 2):
            raise ValueError(f"Unsupported ECG shape {clean.shape}; expected 1D or 2D (T or T×C)")

        n_samples = int(clean.shape[0])
        corrupted = clean.copy()

        if "emg" in params:
            noise_1d = self.sampler.sample("ma", n_samples)
            if clean.ndim == 1:
                noise = noise_1d
            else:
                lead_indices = choose_regional_leads(n_leads=int(clean.shape[1]), rng=self.rng)
                noise = broadcast_noise_to_leads(noise_1d, n_leads=int(clean.shape[1]), lead_indices=lead_indices)
            scale = SNRController.compute_scaling(clean, noise, float(params["emg"]))
            corrupted = corrupted + noise * scale

        if "bw" in params:
            noise_1d = self.sampler.sample("bw", n_samples)
            noise = self._broadcast_noise(clean, noise_1d)
            scale = SNRController.compute_scaling(clean, noise, float(params["bw"]))
            corrupted = corrupted + noise * scale

        if "dropout" in params:
            dropout_cfg = {
                "prob": float(params["dropout"]),
                "length": int(structural_length),
                "rng": self.rng,
            }
            if clean.ndim == 2:
                dropout_cfg["lead_indices"] = choose_regional_leads(n_leads=int(clean.shape[1]), rng=self.rng)
            corrupted = apply_dropout(corrupted, dropout_cfg)

        return corrupted
