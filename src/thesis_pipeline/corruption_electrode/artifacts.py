"""Per-electrode artifact generators (WORK_PLAN 3.3). Every generator returns a (T, 9) array in the
electrode-potential domain at arbitrary (unit) scale; the engine scales components to a target SNR.

Waveform sources are real NSTDB recordings (em = electrode motion, ma = muscle artifact, bw = baseline wander),
one independent window per electrode, standardised to unit variance; time-varying intensity comes from the
contact state. Powerline, lead-off and reversal are parametric.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .contact_state import ContactState
from .lead_matrix import N_SIGNAL

_CHEST_COLUMNS = (3, 4, 5, 6, 7, 8)


def _unit(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    x = x - x.mean()
    return x / (x.std() + 1e-12)


def _windows(sampler, kind: str, n: int) -> np.ndarray:
    return np.stack([_unit(sampler.sample(kind, n)) for _ in range(N_SIGNAL)], axis=1)


def motion_component(sampler, contact: ContactState, n: int) -> np.ndarray:
    return _windows(sampler, "em", n) * contact.motion_env


def emg_component(sampler, contact: ContactState, n: int) -> np.ndarray:
    return _windows(sampler, "ma", n) * contact.muscle_env


def baseline_component(
    rng: np.random.Generator, sampler, contact: ContactState, n: int, fs: float, cfg: dict[str, Any]
) -> np.ndarray:
    """NSTDB baseline wander per electrode + a respiration term shared more strongly by chest electrodes."""
    wander = _windows(sampler, "bw", n)
    t = np.arange(n) / fs
    f_resp = rng.uniform(float(cfg.get("resp_hz_min", 0.15)), float(cfg.get("resp_hz_max", 0.4)))
    resp = np.empty((n, N_SIGNAL))
    for j in range(N_SIGNAL):
        gain = 0.7 if j in _CHEST_COLUMNS else 0.3
        resp[:, j] = gain * np.sin(2 * np.pi * f_resp * t + rng.uniform(0, 2 * np.pi))
    return (wander + resp) * (contact.impedance[None, :] ** 0.5)


def common_mode_powerline(rng: np.random.Generator, n: int, fs: float, cfg: dict[str, Any]) -> np.ndarray:
    """Mains common-mode voltage (T,): frequency jitter, slow amplitude modulation, third harmonic."""
    f0 = float(cfg.get("mains_hz", 50.0))
    jitter = np.cumsum(rng.normal(0.0, 1.0, size=n))
    jitter = jitter - np.linspace(jitter[0], jitter[-1], n)
    jitter = jitter / (np.abs(jitter).max() + 1e-12) * float(cfg.get("mains_jitter_hz", 0.15))
    phase = 2 * np.pi * np.cumsum(f0 + jitter) / fs + rng.uniform(0, 2 * np.pi)
    t = np.arange(n) / fs
    am = 1.0 + 0.2 * np.sin(2 * np.pi * rng.uniform(0.05, 0.2) * t + rng.uniform(0, 2 * np.pi))
    return am * (np.sin(phase) + 0.2 * np.sin(3 * phase + rng.uniform(0, 2 * np.pi)))


def powerline_component(
    rng: np.random.Generator, contact: ContactState, n: int, fs: float, cfg: dict[str, Any]
) -> np.ndarray:
    """Impedance-mismatch powerline: electrode j picks up kappa_j * common-mode, kappa_j = z_j * (1 + rl_extra).

    Equal kappa across electrodes cancels exactly in every lead (differences / WCT), so only impedance
    *imbalance* survives, which is the physical mechanism.
    """
    kappa = contact.impedance * (1.0 + contact.rl_extra)
    return common_mode_powerline(rng, n, fs, cfg)[:, None] * kappa[None, :]


def sample_reversal(rng: np.random.Generator, cfg: dict[str, Any]) -> tuple[np.ndarray, str | None]:
    """Permutation over the 9 signal electrodes (RA0 LA1 LL2 V1..V6=3..8) for a cable reversal."""
    perm = np.arange(N_SIGNAL)
    if not bool(cfg.get("enabled", True)) or rng.random() >= float(cfg.get("prob", 0.04)):
        return perm, None
    kind = cfg.get("kind") or rng.choice(["LA-RA", "LA-LL", "RA-LL", "V-adjacent"], p=[0.5, 0.15, 0.15, 0.2])
    if kind not in ("LA-RA", "LA-LL", "RA-LL", "V-adjacent"):
        raise ValueError(f"Unknown reversal kind: {kind}")
    if kind == "LA-RA":
        a, b = 1, 0
    elif kind == "LA-LL":
        a, b = 1, 2
    elif kind == "RA-LL":
        a, b = 0, 2
    else:
        k = int(rng.integers(3, 8))
        a, b = k, k + 1
    perm[[a, b]] = perm[[b, a]]
    return perm, str(kind)


def sample_lead_off(
    rng: np.random.Generator, n: int, fs: float, cfg: dict[str, Any]
) -> tuple[np.ndarray, np.ndarray, list[int]]:
    """Lead-off events: indicator s (T,9) in [0,1] and floating potential f (T,9) in mV (clipped at the rail)."""
    s = np.zeros((n, N_SIGNAL))
    f = np.zeros((n, N_SIGNAL))
    electrodes: list[int] = []
    if not bool(cfg.get("enabled", True)) or rng.random() >= float(cfg.get("prob", 0.15)):
        return s, f, electrodes
    n_events = 2 if rng.random() < 0.15 else 1
    rail = float(cfg.get("rail_mv", 5.0))
    ramp = max(3, int(0.05 * fs))
    t = np.arange(n) / fs
    for j in rng.choice(N_SIGNAL, size=n_events, replace=False):
        start = int(rng.uniform(0.0, 0.9) * n)
        end = n if rng.random() < 0.5 else min(n, start + int(rng.uniform(1.0, 6.0) * fs))
        ind = np.zeros(n)
        ind[start:end] = 1.0
        w = np.hanning(ramp + 2)[1:-1]
        w /= w.sum()
        ind = np.convolve(np.pad(ind, (ramp, ramp), mode="edge"), w, mode="same")[ramp:-ramp]
        walk = np.cumsum(rng.normal(size=n))
        walk = np.convolve(walk, np.ones(int(fs)) / fs, mode="same")
        drift = walk / (walk.std() + 1e-12) * rng.uniform(0.5, 3.0)
        pickup = rng.uniform(0.2, 1.5) * np.sin(2 * np.pi * float(cfg.get("mains_hz", 50.0)) * t + rng.uniform(0, 2 * np.pi))
        float_potential = np.clip(drift + pickup + rng.normal(0.0, 0.02, size=n), -rail, rail)
        s[:, j] = np.maximum(s[:, j], ind)
        f[:, j] = float_potential
        electrodes.append(int(j))
    return s, f, electrodes
