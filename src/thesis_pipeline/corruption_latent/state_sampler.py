from __future__ import annotations

import numpy as np


class LatentStateSampler:
    """Sample a hidden acquisition state that couples additive corruption behavior."""

    def __init__(self, rng: np.random.Generator) -> None:
        self.rng = rng

    def sample_state(self) -> dict[str, float]:
        motion_level = float(self.rng.beta(2.0, 5.0))
        # Tight coupling: contact quality is mostly inverse of motion with small noise.
        contact_quality = float(np.clip(1.0 - motion_level + self.rng.normal(0.0, 0.07), 0.0, 1.0))
        electrode_stability = float(np.clip(contact_quality + self.rng.normal(0.0, 0.06), 0.0, 1.0))

        return {
            "motion_level": motion_level,
            "contact_quality": contact_quality,
            "electrode_stability": electrode_stability,
        }
