from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .mixer import CorruptionMixer
from .sampler import NSTDBNoiseSampler


@dataclass(frozen=True)
class CorruptionEngine:
    """Stage 2: literature-consistent additive corruption engine.

    - Additive model: ECG_corrupted = ECG + sum_i(lambda_i * noise_i)
    - Noise sources: NSTDB-style BW/MA/EM pools (pre-resampled offline)
    - Severity: SNR-controlled scaling (power-based)
    - Structural corruption (optional): dropout windows applied AFTER additive noise
    """

    fs_hz: float
    noise_pools_dir: Path
    rng: np.random.Generator
    noise_split: str

    def __post_init__(self) -> None:
        if self.fs_hz <= 0:
            raise ValueError("fs_hz must be > 0")

    def build_mixer(self) -> CorruptionMixer:
        sampler = NSTDBNoiseSampler(self.noise_pools_dir, fs_hz=self.fs_hz, noise_split=self.noise_split, rng=self.rng)
        return CorruptionMixer(sampler=sampler, rng=self.rng)

    def apply(self, ecg: np.ndarray, config: dict[str, Any]) -> np.ndarray:
        mixer = self.build_mixer()
        return mixer.apply(ecg, config)


def default_config() -> dict[str, Any]:
    """Default Stage 2 configuration (dict/YAML friendly).

    SNR ranges are sampled uniformly per-application.
    """

    return {
        # Global corruption (all leads)
        "bw": {"enabled": True, "snr": (5, 20), "probability": 1.0, "global": True},
        # Regional/local corruption (subset of leads)
        "ma": {"enabled": True, "snr": (0, 10), "probability": 1.0, "global": False},
        "em": {"enabled": True, "snr": (-5, 5), "probability": 1.0, "global": False},
        "structural": {"enabled": True, "prob": 0.2, "length": 200, "localized": True},
        "spatial": {"include_both_prob": 0.3},
    }
