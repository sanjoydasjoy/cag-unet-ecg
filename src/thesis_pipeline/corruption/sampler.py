from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Protocol

import numpy as np


class NoiseSampler(Protocol):
    def sample(self, noise_type: str, n_samples: int) -> np.ndarray: ...


@dataclass(frozen=True)
class NSTDBPoolLayout:
    """Default on-disk layout for pre-resampled NSTDB noise pools.

    Required constraints (per spec):
    - Pre-resampled offline (NO runtime resampling)
    - Continuous waveform slices

    Expected directory layout under `noise_pools_dir`:
      nstdb/
        fs100/
          bw/*.npy
          ma/*.npy
          em/*.npy
        fs500/
          ...

    Each .npy must contain a 1D float array in raw amplitude units.
    """

    root_dirname: str = "nstdb"

    def fs_dir(self, fs_hz: float) -> str:
        return f"fs{int(round(fs_hz))}"


class NSTDBNoiseSampler:
    """Samples contiguous noise slices from precomputed NSTDB pools."""

    def __init__(
        self,
        noise_pools_dir: Path,
        fs_hz: float,
        rng: np.random.Generator | None = None,
        layout: NSTDBPoolLayout | None = None,
        cache_arrays: bool = True,
    ) -> None:
        self.noise_pools_dir = Path(noise_pools_dir)
        self.fs_hz = float(fs_hz)
        self.rng = rng or np.random.default_rng()
        self.layout = layout or NSTDBPoolLayout()
        self.cache_arrays = bool(cache_arrays)

        self._base = self.noise_pools_dir / self.layout.root_dirname / self.layout.fs_dir(self.fs_hz)
        if not self._base.exists():
            raise FileNotFoundError(
                f"NSTDB noise pool folder not found: {self._base}. "
                "Expected pre-resampled offline pools (no runtime resampling)."
            )

        self._files: dict[str, list[Path]] = {}
        for noise_type in ("bw", "ma", "em"):
            folder = self._base / noise_type
            files = sorted([p for p in folder.glob("*.npy") if p.is_file()])
            if files:
                self._files[noise_type] = files

    def available_noise_types(self) -> tuple[str, ...]:
        return tuple(sorted(self._files.keys()))

    def _choose_file(self, noise_type: str) -> Path:
        files = self._files.get(noise_type)
        if not files:
            raise FileNotFoundError(
                f"No noise files found for type='{noise_type}' in {self._base / noise_type}. "
                "Expected .npy arrays under the NSTDB pool layout."
            )
        return files[int(self.rng.integers(0, len(files)))]

    @lru_cache(maxsize=128)
    def _load_cached(self, path: Path) -> np.ndarray:
        arr = np.load(path)
        arr = np.asarray(arr)
        if arr.ndim != 1:
            raise ValueError(f"Noise file must be 1D array: {path}")
        return arr.astype(np.float32, copy=False)

    def _load(self, path: Path) -> np.ndarray:
        if self.cache_arrays:
            return self._load_cached(path)
        arr = np.load(path)
        arr = np.asarray(arr)
        if arr.ndim != 1:
            raise ValueError(f"Noise file must be 1D array: {path}")
        return arr.astype(np.float32, copy=False)

    def sample(self, noise_type: str, n_samples: int) -> np.ndarray:
        n = int(n_samples)
        if n <= 0:
            raise ValueError("n_samples must be > 0")

        noise_type = str(noise_type).lower()
        path = self._choose_file(noise_type)
        noise = self._load(path)

        if noise.shape[0] < n:
            raise ValueError(
                f"Noise file too short for requested slice: {path} has {noise.shape[0]} samples, need {n}. "
                "(Per spec we do not resample at runtime; provide longer offline noise traces.)"
            )

        start_max = noise.shape[0] - n
        start = int(self.rng.integers(0, start_max + 1))
        return noise[start : start + n].copy()
