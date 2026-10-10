from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Protocol

import numpy as np

# Contiguous time segments of every NSTDB trace (WORK_PLAN 1.1). Windows are drawn
# entirely inside one segment, so train/val/test never share a noise sample.
NOISE_SPLIT_FRACTIONS: dict[str, tuple[float, float]] = {
    "train": (0.0, 0.70),
    "val": (0.70, 0.85),
    "test": (0.85, 1.0),
    "all": (0.0, 1.0),  # figures / diagnostics only, never for experiments
}


class NoiseSampler(Protocol):
    def sample(self, noise_type: str, n_samples: int) -> np.ndarray: ...


@dataclass(frozen=True)
class NSTDBPoolLayout:
    """On-disk layout for pre-resampled NSTDB noise pools.

    Expected directory layout under `noise_pools_dir`:
      nstdb/fs500/{bw,ma,em}/*.npy   (1D float arrays in raw amplitude units)
    """

    root_dirname: str = "nstdb"

    def fs_dir(self, fs_hz: float) -> str:
        return f"fs{int(round(fs_hz))}"


@lru_cache(maxsize=64)
def _load_noise_array(path_str: str) -> np.ndarray:
    arr = np.asarray(np.load(path_str))
    if arr.ndim != 1:
        raise ValueError(f"Noise file must be 1D array: {path_str}")
    out = arr.astype(np.float32, copy=True)
    out.setflags(write=False)
    return out


def segment_bounds(n_total: int, noise_split: str) -> tuple[int, int]:
    """Return [start, end) sample indices of a split segment in a trace of length n_total."""
    if noise_split not in NOISE_SPLIT_FRACTIONS:
        raise ValueError(f"Unknown noise_split '{noise_split}'. Expected one of {tuple(NOISE_SPLIT_FRACTIONS)}.")
    lo, hi = NOISE_SPLIT_FRACTIONS[noise_split]
    return int(np.floor(lo * n_total)), int(np.floor(hi * n_total))


class NSTDBNoiseSampler:
    """Samples contiguous noise windows from one time segment of the NSTDB pools."""

    def __init__(
        self,
        noise_pools_dir: Path,
        fs_hz: float,
        *,
        noise_split: str,
        rng: np.random.Generator | None = None,
        layout: NSTDBPoolLayout | None = None,
    ) -> None:
        if noise_split not in NOISE_SPLIT_FRACTIONS:
            raise ValueError(f"Unknown noise_split '{noise_split}'. Expected one of {tuple(NOISE_SPLIT_FRACTIONS)}.")
        self.noise_pools_dir = Path(noise_pools_dir)
        self.fs_hz = float(fs_hz)
        self.noise_split = noise_split
        self.rng = rng or np.random.default_rng()
        self.layout = layout or NSTDBPoolLayout()

        self._base = self.noise_pools_dir / self.layout.root_dirname / self.layout.fs_dir(self.fs_hz)
        if not self._base.exists():
            raise FileNotFoundError(
                f"NSTDB noise pool folder not found: {self._base}. "
                "Expected pre-resampled offline pools (no runtime resampling)."
            )

        self._files: dict[str, list[Path]] = {}
        for noise_type in ("bw", "ma", "em"):
            folder = self._base / noise_type
            files = sorted(p for p in folder.glob("*.npy") if p.is_file())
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

    def sample(self, noise_type: str, n_samples: int) -> np.ndarray:
        n = int(n_samples)
        if n <= 0:
            raise ValueError("n_samples must be > 0")
        path = self._choose_file(str(noise_type).lower())
        noise = _load_noise_array(str(path))
        seg_start, seg_end = segment_bounds(int(noise.shape[0]), self.noise_split)
        if seg_end - seg_start < n:
            raise ValueError(
                f"Noise segment '{self.noise_split}' of {path} has {seg_end - seg_start} samples, need {n}."
            )
        start = int(self.rng.integers(seg_start, seg_end - n + 1))
        return noise[start : start + n].copy()
