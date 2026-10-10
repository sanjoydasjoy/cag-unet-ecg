"""Electrode-physics and dipole-correlated corruption arms (WORK_PLAN 3.3-3.8).

Electrode arm:  clean leads -> 9 electrode potentials (WCT = 0 gauge) -> [reversal] -> + per-electrode artifacts
                -> [lead-off blending] -> exact projection of the potential change back to 12 leads.
Dipole arm:     the same NSTDB noise sources injected as a 3-axis dipole (Frank X, Y, Z) and projected with the
                Dower matrix (Sameni-style, inter-lead correlated but cannot express single-electrode failures).

In both, corrupted = clean + projected artifact, so a corruption-free draw returns the clean recording
exactly, and the artifact itself satisfies the Einthoven/Goldberger relations by construction.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from thesis_pipeline.corruption.sampler import NSTDBNoiseSampler

from .artifacts import (
    baseline_component,
    emg_component,
    motion_component,
    powerline_component,
    sample_lead_off,
    sample_reversal,
)
from .contact_state import markov_envelope, sample_contact_state
from .lead_matrix import (
    DIPOLE_TO_LEADS,
    N_ELECTRODES,
    N_LEADS,
    N_SIGNAL,
    RL_INDEX,
    SIGNAL_ELECTRODES,
    SIGNAL_TO_ELECTRODE_INDEX,
    lead_matrix,
    leads_to_electrodes,
)
from .severity import draw_snr_db, reference_amplitude, severity_map, total_snr_db

DEFAULT_CALIBRATION = "data/calibration/severity_wide_train.json"


def _deep_merge(base: dict[str, Any], override: dict[str, Any] | None) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def _share_alpha(cfg: dict[str, Any]) -> float | dict[str, float]:
    """Scalar ``component_share_alpha`` or a per-component dict ``component_alpha`` (which wins)."""
    per_component = cfg.get("component_alpha")
    return dict(per_component) if per_component else float(cfg["component_share_alpha"])


def default_electrode_config() -> dict[str, Any]:
    return {
        "snr_calibration": DEFAULT_CALIBRATION,
        "snr_db_range": None,
        "components": {"motion": True, "emg": True, "baseline": True, "powerline": True},
        "component_share_alpha": 1.0,
        "component_alpha": {"baseline": 4.0, "motion": 1.0, "emg": 0.3, "powerline": 0.1},
        "wct_propagation": True,
        "inter_electrode_coupling": True,
        "contact": {"impedance_sigma": 0.5, "rl_fault_prob": 0.15, "rl_fault_gain": [1.0, 4.0]},
        "baseline": {"resp_hz_min": 0.15, "resp_hz_max": 0.4},
        "powerline": {"mains_hz": 50.0, "mains_jitter_hz": 0.15},
        "lead_off": {"enabled": True, "prob": 0.15, "rail_mv": 5.0, "mains_hz": 50.0},
        "reversal": {"enabled": True, "prob": 0.04},
        "severity": {"window_s": 1.0, "ref_floor_mv": 0.02},
    }


def default_dipole_config() -> dict[str, Any]:
    return {
        "snr_calibration": DEFAULT_CALIBRATION,
        "snr_db_range": None,
        "components": {"motion": True, "emg": True, "baseline": True},
        "component_share_alpha": 1.0,
        "component_alpha": {"baseline": 4.0, "motion": 1.0, "emg": 0.3},
        "contact": {},
        "severity": {"window_s": 1.0, "ref_floor_mv": 0.02},
    }


def _check_ecg(ecg: np.ndarray) -> np.ndarray:
    x = np.asarray(ecg, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != N_LEADS:
        raise ValueError(f"Expected (T, 12) ECG; got {x.shape}")
    return x


def _allocate_and_scale(
    rng: np.random.Generator,
    components: dict[str, np.ndarray],
    projection: np.ndarray,
    p_target: float,
    alpha: float | dict[str, float],
    shape: tuple[int, int],
) -> tuple[np.ndarray, dict[str, float]]:
    """Scale components so their lead-level powers follow random shares of ``p_target``; return the summed
    source-domain artifact (T, S) and the shares. Components whose lead-level power vanishes get share 0."""
    names = list(components)
    summed = np.zeros(shape, dtype=np.float64)
    shares_out = {name: 0.0 for name in names}
    if not names:
        return summed, shares_out
    if isinstance(alpha, dict):  # per-component Dirichlet concentration (larger = larger expected share)
        concentration = np.array([float(alpha.get(name, 1.0)) for name in names])
    else:
        concentration = np.full(len(names), float(alpha))
    shares = rng.dirichlet(concentration)
    for name, share in zip(names, shares):
        power = float(np.mean((components[name] @ projection.T) ** 2))
        if power < 1e-18:
            continue
        summed = summed + components[name] * np.sqrt(share * p_target / power)
        shares_out[name] = float(share)
    p_total = float(np.mean((summed @ projection.T) ** 2))
    if p_total > 1e-18:
        summed = summed * np.sqrt(p_target / p_total)
    return summed, shares_out


@dataclass(frozen=True)
class ElectrodeCorruptionEngine:
    fs_hz: float
    noise_pools_dir: Path
    rng: np.random.Generator
    noise_split: str

    def __post_init__(self) -> None:
        if self.fs_hz <= 0:
            raise ValueError("fs_hz must be > 0")

    def apply(self, ecg: np.ndarray, config: dict[str, Any] | None = None) -> tuple[np.ndarray, dict[str, Any]]:
        cfg = _deep_merge(default_electrode_config(), config)
        x = _check_ecg(ecg)
        n, fs, rng = x.shape[0], float(self.fs_hz), self.rng
        sampler = NSTDBNoiseSampler(self.noise_pools_dir, fs_hz=fs, noise_split=self.noise_split, rng=rng)
        proj = lead_matrix(bool(cfg["wct_propagation"]))

        e_clean = leads_to_electrodes(x)
        contact_cfg = {**cfg["contact"], "inter_electrode_coupling": bool(cfg["inter_electrode_coupling"])}
        contact = sample_contact_state(rng, n, fs, contact_cfg)
        perm, reversal_kind = sample_reversal(rng, cfg["reversal"])
        e_swapped = e_clean[:, perm]

        on = cfg["components"]
        components: dict[str, np.ndarray] = {}
        if on.get("motion", False):
            components["motion"] = motion_component(sampler, contact, n)
        if on.get("emg", False):
            components["emg"] = emg_component(sampler, contact, n)
        if on.get("baseline", False):
            components["baseline"] = baseline_component(rng, sampler, contact, n, fs, cfg["baseline"])
        if on.get("powerline", False):
            components["powerline"] = powerline_component(rng, contact, n, fs, cfg["powerline"])

        snr_db = draw_snr_db(rng, cfg)
        p_target = float(np.mean(x**2)) / (10.0 ** (snr_db / 10.0))
        additive, shares = _allocate_and_scale(rng, components, proj, p_target, _share_alpha(cfg), (n, N_SIGNAL))

        lead_off_s, lead_off_f, lead_off_electrodes = sample_lead_off(rng, n, fs, cfg["lead_off"])
        e_final = (1.0 - lead_off_s) * (e_swapped + additive) + lead_off_s * lead_off_f
        delta_e = e_final - e_clean
        artifact = delta_e @ proj.T
        corrupted = (x + artifact).astype(np.float32)

        window = max(1, int(float(cfg["severity"]["window_s"]) * fs))
        ref = reference_amplitude(x, float(cfg["severity"]["ref_floor_mv"]))
        centered = delta_e - np.median(delta_e, axis=1, keepdims=True)
        electrode_severity = np.zeros((n, N_ELECTRODES), dtype=np.float32)
        electrode_severity[:, list(SIGNAL_TO_ELECTRODE_INDEX)] = severity_map(centered, ref, window)
        electrode_severity[:, RL_INDEX] = 1.0 - np.exp(-contact.rl_extra)
        info: dict[str, Any] = {
            "arm": "electrode",
            "snr_target_db": float(snr_db),
            "snr_achieved_total_db": total_snr_db(x, corrupted),
            "component_shares": shares,
            "reversal": reversal_kind,
            "lead_off_electrodes": [SIGNAL_ELECTRODES[j] for j in lead_off_electrodes],
            "rl_extra": float(contact.rl_extra),
            "electrode_severity": electrode_severity,
            "lead_severity": severity_map(artifact, ref, window),
        }
        return corrupted, info


@dataclass(frozen=True)
class DipoleCorruptionEngine:
    fs_hz: float
    noise_pools_dir: Path
    rng: np.random.Generator
    noise_split: str

    def __post_init__(self) -> None:
        if self.fs_hz <= 0:
            raise ValueError("fs_hz must be > 0")

    def apply(self, ecg: np.ndarray, config: dict[str, Any] | None = None) -> tuple[np.ndarray, dict[str, Any]]:
        cfg = _deep_merge(default_dipole_config(), config)
        x = _check_ecg(ecg)
        n, fs, rng = x.shape[0], float(self.fs_hz), self.rng
        sampler = NSTDBNoiseSampler(self.noise_pools_dir, fs_hz=fs, noise_split=self.noise_split, rng=rng)

        def axes_windows(kind: str) -> np.ndarray:
            out = np.stack([sampler.sample(kind, n).astype(np.float64) for _ in range(3)], axis=1)
            out = out - out.mean(axis=0)
            return out / (out.std(axis=0) + 1e-12)

        body = 0.15 + markov_envelope(rng, n, fs, 1.5, 4.0, 0.3)[:, None]
        muscle = 0.15 + markov_envelope(rng, n, fs, 1.0, 5.0, 0.2)[:, None]
        on = cfg["components"]
        components: dict[str, np.ndarray] = {}
        if on.get("motion", False):
            components["motion"] = axes_windows("em") * body
        if on.get("emg", False):
            components["emg"] = axes_windows("ma") * muscle
        if on.get("baseline", False):
            components["baseline"] = axes_windows("bw")

        snr_db = draw_snr_db(rng, cfg)
        p_target = float(np.mean(x**2)) / (10.0 ** (snr_db / 10.0))
        dipole_noise, shares = _allocate_and_scale(rng, components, DIPOLE_TO_LEADS, p_target, _share_alpha(cfg), (n, 3))
        artifact = dipole_noise @ DIPOLE_TO_LEADS.T
        corrupted = (x + artifact).astype(np.float32)

        window = max(1, int(float(cfg["severity"]["window_s"]) * fs))
        ref = reference_amplitude(x, float(cfg["severity"]["ref_floor_mv"]))
        info: dict[str, Any] = {
            "arm": "dipole",
            "snr_target_db": float(snr_db),
            "snr_achieved_total_db": total_snr_db(x, corrupted),
            "component_shares": shares,
            "electrode_severity": None,
            "lead_severity": severity_map(artifact, ref, window),
        }
        return corrupted, info
