from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from thesis_pipeline.corruption.engine import CorruptionEngine, default_config
from thesis_pipeline.corruption_electrode.engine import DipoleCorruptionEngine, ElectrodeCorruptionEngine
from thesis_pipeline.corruption_latent.engine import LatentCorruptionEngine, default_latent_config
from thesis_pipeline.pipeline.tensor_layout import assert_time_lead, to_time_lead


# Stage 2 corruption arms: additive NSTDB ("baseline"), latent-coupled additive ("latent"),
# dipole-correlated ("dipole") and electrode-physics ("electrode").
STAGE2_MODES: tuple[str, ...] = ("baseline", "latent", "dipole", "electrode")


def apply_stage2(
    clean_ecg: np.ndarray,
    *,
    fs_hz: float,
    noise_pools_dir: Path,
    mode: str,
    seed: int,
    noise_split: str,
    stage2_config: dict[str, Any] | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Stage 2 on-the-fly corruption. Canonical I/O layout: (T, C).
    Returns (corrupted, state); state holds the arm's ground-truth info (empty for the additive arm).

    ``noise_split`` selects the time segment of the NSTDB traces (train/val/test),
    which must match the data split being corrupted.
    """
    clean = np.asarray(to_time_lead(clean_ecg), dtype=np.float32)
    assert_time_lead(clean, name="clean_ecg")
    rng = np.random.default_rng(seed)

    if mode == "latent":
        engine = LatentCorruptionEngine(fs_hz=fs_hz, noise_pools_dir=noise_pools_dir, rng=rng, noise_split=noise_split)
        corrupted, state, params = engine.apply(clean, stage2_config or default_latent_config())
        latent_state: dict[str, Any] = {
            **{k: float(v) for k, v in state.items()},
            "params": {k: float(v) for k, v in params.items()},
        }
    elif mode == "baseline":
        engine = CorruptionEngine(fs_hz=fs_hz, noise_pools_dir=noise_pools_dir, rng=rng, noise_split=noise_split)
        corrupted = engine.apply(clean, stage2_config or default_config())
        latent_state = {}
    elif mode == "dipole":
        corrupted, latent_state = DipoleCorruptionEngine(
            fs_hz=fs_hz, noise_pools_dir=noise_pools_dir, rng=rng, noise_split=noise_split
        ).apply(clean, stage2_config)
    elif mode == "electrode":
        corrupted, latent_state = ElectrodeCorruptionEngine(
            fs_hz=fs_hz, noise_pools_dir=noise_pools_dir, rng=rng, noise_split=noise_split
        ).apply(clean, stage2_config)
    else:
        raise ValueError(f"Unknown Stage 2 mode '{mode}'. Expected one of {STAGE2_MODES}.")

    corrupted = np.asarray(corrupted, dtype=np.float32)
    assert_time_lead(corrupted, name="stage2_corrupted")
    return corrupted, latent_state
