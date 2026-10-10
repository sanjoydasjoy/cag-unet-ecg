"""Stochastic electrode-skin contact state (WORK_PLAN 3.2).

All parameters below are PARAMETRIC choices (documented ranges, not fitted to hardware):
- body motion: a shared two-state (rest/active) Markov envelope driving all electrodes with per-electrode
  coupling (limb electrodes move together more than chest electrodes);
- local motion: independent per-electrode episodes (cable tug, patch lifting);
- muscle activity: shared + local two-state envelopes (EMG);
- impedance: one lognormal contact impedance per electrode (worse contact => larger artifacts and larger
  common-mode pickup);
- right-leg (RL) drive fault: a gain on common-mode pickup.

Setting ``inter_electrode_coupling: false`` replaces the shared body-motion / muscle envelopes by
independent per-electrode envelopes with the same statistics (ablation of inter-electrode coupling).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .lead_matrix import N_SIGNAL

_LIMB_COLUMNS = (0, 1, 2)


def markov_envelope(rng: np.random.Generator, n: int, fs: float, mean_on_s: float, mean_off_s: float, ramp_s: float) -> np.ndarray:
    """Two-state (off/on) Markov envelope in [0, 1] with exponential dwell times and smooth edges."""
    if min(mean_on_s, mean_off_s) <= 0 or n <= 0:
        raise ValueError("Envelope durations and length must be positive")
    state = bool(rng.random() < mean_on_s / (mean_on_s + mean_off_s))
    out = np.zeros(n, dtype=np.float64)
    i = 0
    while i < n:
        dur = max(1, int(rng.exponential(mean_on_s if state else mean_off_s) * fs))
        out[i : i + dur] = 1.0 if state else 0.0
        i += dur
        state = not state
    ramp = int(ramp_s * fs)
    if ramp >= 3:
        w = np.hanning(ramp + 2)[1:-1]
        w /= w.sum()
        padded = np.pad(out, (ramp, ramp), mode="edge")
        out = np.convolve(padded, w, mode="same")[ramp:-ramp]
    return np.clip(out, 0.0, 1.0)


@dataclass(frozen=True)
class ContactState:
    motion_env: np.ndarray  # (T, 9) electrode-motion intensity envelope (arbitrary units)
    muscle_env: np.ndarray  # (T, 9) EMG intensity envelope
    impedance: np.ndarray  # (9,) lognormal contact impedance, mean-normalised
    rl_extra: float  # >= 0: extra common-mode gain from a right-leg drive fault


def _envelope_cfg(cfg: dict[str, Any], key: str, default: tuple[float, float, float]) -> tuple[float, float, float]:
    c = cfg.get(key, {})
    return (
        float(c.get("mean_on_s", default[0])),
        float(c.get("mean_off_s", default[1])),
        float(c.get("ramp_s", default[2])),
    )


def sample_contact_state(rng: np.random.Generator, n: int, fs: float, cfg: dict[str, Any]) -> ContactState:
    shared = bool(cfg.get("inter_electrode_coupling", True))
    z = np.exp(rng.normal(0.0, float(cfg.get("impedance_sigma", 0.5)), size=N_SIGNAL))
    z = z / z.mean()

    body_cfg = _envelope_cfg(cfg, "body_motion", (1.5, 4.0, 0.3))
    local_cfg = _envelope_cfg(cfg, "local_motion", (0.6, 6.0, 0.1))
    mus_cfg = _envelope_cfg(cfg, "muscle_global", (1.0, 5.0, 0.2))
    mus_loc_cfg = _envelope_cfg(cfg, "muscle_local", (0.5, 7.0, 0.1))

    coupling = np.where(
        np.isin(np.arange(N_SIGNAL), _LIMB_COLUMNS),
        rng.uniform(0.5, 1.0, size=N_SIGNAL),
        rng.uniform(0.3, 0.8, size=N_SIGNAL),
    )
    alpha_motion = float(cfg.get("impedance_exponent_motion", 1.0))
    alpha_muscle = float(cfg.get("impedance_exponent_muscle", 0.5))
    floor = float(cfg.get("activity_floor", 0.15))

    if shared:
        body = markov_envelope(rng, n, fs, *body_cfg)[:, None] * coupling[None, :]
        mus = markov_envelope(rng, n, fs, *mus_cfg)[:, None] * coupling[None, :]
    else:
        body = np.stack([markov_envelope(rng, n, fs, *body_cfg) for _ in range(N_SIGNAL)], axis=1) * coupling[None, :]
        mus = np.stack([markov_envelope(rng, n, fs, *mus_cfg) for _ in range(N_SIGNAL)], axis=1) * coupling[None, :]
    local = np.stack([markov_envelope(rng, n, fs, *local_cfg) for _ in range(N_SIGNAL)], axis=1)
    mus_local = np.stack([markov_envelope(rng, n, fs, *mus_loc_cfg) for _ in range(N_SIGNAL)], axis=1)

    motion_env = (z[None, :] ** alpha_motion) * (floor + body + local)
    muscle_env = (z[None, :] ** alpha_muscle) * (floor + mus + mus_local)

    rl_extra = 0.0
    if rng.random() < float(cfg.get("rl_fault_prob", 0.15)):
        lo, hi = cfg.get("rl_fault_gain", (1.0, 4.0))
        rl_extra = float(rng.uniform(float(lo), float(hi)))
    return ContactState(
        motion_env=motion_env.astype(np.float64),
        muscle_env=muscle_env.astype(np.float64),
        impedance=z,
        rl_extra=rl_extra,
    )
