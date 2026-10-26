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
# Training-only arm (RESEARCH_LOCK change log 2026-10-26): every record is corrupted by ONE of the pure arms, chosen
# uniformly from its own seed, so the model sees all noise structures. Evaluation always uses the pure arms.
MIXED_MODE = "mixed"
MIXED_ARMS: tuple[str, ...] = ("baseline", "dipole", "electrode")
TRAIN_MODES: tuple[str, ...] = (*STAGE2_MODES, MIXED_MODE)


def stage2_config_for(cfg: dict[str, Any], mode: str) -> dict[str, Any] | None:
    """The Stage 2 config for an arm; for ``mixed`` a bundle of the pure arms' configs."""
    corruption = cfg["corruption"]
    if mode == MIXED_MODE:
        arms = tuple((corruption.get(MIXED_MODE) or {}).get("arms", MIXED_ARMS))
        return {"arms": list(arms), "configs": {arm: corruption[arm] for arm in arms}}
    return corruption[mode]


def mixed_arm_for_seed(seed: int, arms: tuple[str, ...] | list[str] = MIXED_ARMS) -> str:
    """Arm used for a record in the mixed mode (independent stream, so the arm's own noise draw is unchanged)."""
    return str(arms[int(np.random.default_rng([int(seed), 0x6D697864]).integers(len(arms)))])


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
    if mode == MIXED_MODE:
        bundle = stage2_config or {"arms": list(MIXED_ARMS), "configs": {}}
        arm = mixed_arm_for_seed(seed, bundle["arms"])
        corrupted, state = apply_stage2(
            clean_ecg,
            fs_hz=fs_hz,
            noise_pools_dir=noise_pools_dir,
            mode=arm,
            seed=seed,
            noise_split=noise_split,
            stage2_config=bundle["configs"].get(arm),
        )
        return corrupted, {**state, "mixed_arm": arm}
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
        raise ValueError(f"Unknown Stage 2 mode '{mode}'. Expected one of {TRAIN_MODES}.")

    corrupted = np.asarray(corrupted, dtype=np.float32)
    assert_time_lead(corrupted, name="stage2_corrupted")
    return corrupted, latent_state
