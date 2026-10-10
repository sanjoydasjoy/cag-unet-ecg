from __future__ import annotations

from typing import Any

import numpy as np

from .spatial import broadcast_noise_to_leads, choose_regional_leads
from .snr import SNRController
from .structural import apply_dropout


def _sample_snr_value(snr_cfg: Any, rng: np.random.Generator) -> float:
    if isinstance(snr_cfg, (list, tuple)) and len(snr_cfg) == 2:
        lo = float(snr_cfg[0])
        hi = float(snr_cfg[1])
        if hi < lo:
            lo, hi = hi, lo
        return float(rng.uniform(lo, hi))
    return float(snr_cfg)


class CorruptionMixer:
    def __init__(self, sampler, rng: np.random.Generator | None = None):
        self.sampler = sampler
        self.rng = rng or getattr(sampler, "rng", None) or np.random.default_rng()

    def apply(self, ecg, config):
        ecg_arr = np.asarray(ecg)
        if ecg_arr.ndim == 1:
            clean = ecg_arr.astype(np.float32, copy=False)
            corrupted = clean.copy()
            n_samples = int(clean.shape[0])
            n_leads = None
        elif ecg_arr.ndim == 2:
            clean = ecg_arr.astype(np.float32, copy=False)
            corrupted = clean.copy()
            n_samples = int(clean.shape[0])
            n_leads = int(clean.shape[1])
        else:
            raise ValueError(f"Unsupported ECG shape {ecg_arr.shape}; expected 1D or 2D (T or T×C)")

        spatial_cfg = config.get("spatial", {})
        local_include_both_prob = float(spatial_cfg.get("include_both_prob", 0.3))

        # Additive noise injection (raw amplitude space; DO NOT normalize here)
        for noise_type in ["bw", "ma", "em"]:
            noise_cfg = config.get(noise_type, {})
            if not noise_cfg.get("enabled", False):
                continue

            p = float(noise_cfg.get("probability", 1.0))
            if p < 1.0 and float(self.rng.random()) >= p:
                continue

            noise_1d = self.sampler.sample(noise_type, n_samples)

            snr_cfg = noise_cfg.get("snr", noise_cfg.get("snr_db"))
            if snr_cfg is None:
                raise ValueError(f"Missing SNR config for noise_type='{noise_type}' (expected key 'snr' or 'snr_db')")
            snr_db = _sample_snr_value(snr_cfg, self.rng)

            if n_leads is None:
                noise = noise_1d
            else:
                per_lead = bool(noise_cfg.get("per_lead", False))
                if per_lead:
                    noises = [self.sampler.sample(noise_type, n_samples) for _ in range(n_leads)]
                    noise = np.stack(noises, axis=1)
                else:
                    global_noise = bool(noise_cfg.get("global", noise_type == "bw"))
                    if global_noise:
                        noise = broadcast_noise_to_leads(noise_1d, n_leads=n_leads, lead_indices=None)
                    else:
                        lead_indices = choose_regional_leads(
                            n_leads=n_leads,
                            rng=self.rng,
                            include_both_prob=local_include_both_prob,
                        )
                        noise = broadcast_noise_to_leads(noise_1d, n_leads=n_leads, lead_indices=lead_indices)

            scale = SNRController.compute_scaling(clean, noise, snr_db)
            corrupted = corrupted + noise * scale

        # Optional: rescale the summed additive noise to a drawn TOTAL SNR (keeps the per-type mix), so the
        # additive arm can share one severity distribution with the dipole and electrode arms.
        calib = config.get("total_snr_calibration")
        snr_range = config.get("total_snr_db_range")
        if calib is not None or snr_range is not None:
            from thesis_pipeline.corruption_electrode.severity import draw_snr_db  # lazy: avoids an import cycle

            target_db = draw_snr_db(self.rng, {"snr_calibration": calib, "snr_db_range": snr_range})
            added = corrupted - clean
            p_added = float(np.mean(added.astype(np.float64) ** 2))
            if p_added > 1e-18:
                p_target = float(np.mean(clean.astype(np.float64) ** 2)) / (10.0 ** (target_db / 10.0))
                corrupted = (clean + added * np.sqrt(p_target / p_added)).astype(np.float32)

        # Structural corruption AFTER additive mixing
        structural_cfg = config.get("structural", {})
        if structural_cfg.get("enabled", False):
            structural_cfg = dict(structural_cfg)
            structural_cfg.setdefault("rng", self.rng)
            if n_leads is not None and bool(structural_cfg.get("localized", True)):
                structural_cfg.setdefault(
                    "lead_indices",
                    choose_regional_leads(
                        n_leads=n_leads,
                        rng=self.rng,
                        include_both_prob=local_include_both_prob,
                    ),
                )
            corrupted = apply_dropout(corrupted, structural_cfg)

        return corrupted
