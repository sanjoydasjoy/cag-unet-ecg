from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class LeadGroups:
    limb: tuple[int, ...] = (0, 1, 2, 3, 4, 5)
    chest: tuple[int, ...] = (6, 7, 8, 9, 10, 11)

    def all_indices(self) -> tuple[int, ...]:
        return self.limb + self.chest


DEFAULT_LEAD_GROUPS = LeadGroups()


def choose_regional_leads(
    n_leads: int,
    rng: np.random.Generator,
    include_both_prob: float = 0.3,
    groups: LeadGroups = DEFAULT_LEAD_GROUPS,
) -> list[int]:
    """Choose limb/chest lead subsets for localized corruption."""
    if n_leads <= 0:
        return []
    if n_leads < 12:
        # Fallback for non-standard lead count: localize to random half.
        k = max(1, n_leads // 2)
        idx = rng.choice(n_leads, size=k, replace=False)
        return sorted(int(i) for i in idx)

    use_both = bool(rng.random() < float(include_both_prob))
    if use_both:
        return list(groups.all_indices())
    return list(groups.limb if bool(rng.random() < 0.5) else groups.chest)


def broadcast_noise_to_leads(noise_1d: np.ndarray, n_leads: int, lead_indices: list[int] | None = None) -> np.ndarray:
    """Broadcast 1D noise to selected leads only; others are zero."""
    mat = np.zeros((noise_1d.shape[0], n_leads), dtype=np.float32)
    if lead_indices is None:
        mat[:, :] = noise_1d[:, None]
        return mat
    if len(lead_indices) == 0:
        return mat
    mat[:, lead_indices] = noise_1d[:, None]
    return mat
