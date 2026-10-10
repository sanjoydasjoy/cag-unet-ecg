from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from thesis_pipeline.corruption.sampler import NSTDBNoiseSampler

from .mapper import ConditionMapper
from .mixer import LatentCorruptionMixer
from .state_sampler import LatentStateSampler


@dataclass(frozen=True)
class LatentCorruptionEngine:
    """Experimental additive corruption engine with latent coupling."""

    fs_hz: float
    noise_pools_dir: Path
    rng: np.random.Generator
    noise_split: str
    structural_length: int = 200

    def __post_init__(self) -> None:
        if self.fs_hz <= 0:
            raise ValueError("fs_hz must be > 0")
        if self.structural_length <= 0:
            raise ValueError("structural_length must be > 0")

    def build(self) -> tuple[LatentStateSampler, ConditionMapper, LatentCorruptionMixer]:
        sampler = NSTDBNoiseSampler(self.noise_pools_dir, fs_hz=self.fs_hz, noise_split=self.noise_split, rng=self.rng)
        state_sampler = LatentStateSampler(self.rng)
        mapper = ConditionMapper()
        mixer = LatentCorruptionMixer(sampler=sampler, rng=self.rng)
        return state_sampler, mapper, mixer

    def apply(self, ecg: np.ndarray, config: dict[str, Any] | None = None) -> tuple[np.ndarray, dict[str, float], dict[str, float]]:
        cfg = default_latent_config()
        if config:
            cfg.update(config)

        state_sampler, mapper, mixer = self.build()
        state = state_sampler.sample_state()
        params = mapper.map(state)

        if cfg.get("disable_emg", False):
            params.pop("emg", None)
        if cfg.get("disable_bw", False):
            params.pop("bw", None)
        if cfg.get("disable_dropout", False):
            params.pop("dropout", None)

        corrupted = mixer.apply(ecg, params=params, structural_length=int(cfg["structural_length"]))
        return corrupted, state, params


def default_latent_config() -> dict[str, Any]:
    return {
        "structural_length": 200,
        "disable_emg": False,
        "disable_bw": False,
        "disable_dropout": False,
    }
