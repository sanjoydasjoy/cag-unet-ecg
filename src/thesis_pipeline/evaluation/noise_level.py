"""Injection-validated noise-level estimator (total SNR of a recording without a clean reference).

The beat-template residual used in realism.py has a floor of ~5 dB on CLEAN records (beat-to-beat ECG variability
counts as noise), so it cannot resolve mild noise. This estimator instead regresses the known total SNR of
synthetic corruptions on amplitude-invariant spectral features of the recording (out-of-band power where the ECG has
almost none, band shape) plus the template residual. It is trained on clean_train records with injected noise of known
strength and validated on held-out clean_val records, so its error and its floor are measured, not assumed.

Limits to report with any use: it estimates the SNR "as if the noise were like the simulated noise types", and it
saturates near the clean-record floor, which is measured by running it on un-corrupted records.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import signal as sp_signal

from thesis_pipeline.corruption_electrode.lead_matrix import independent_lead_indices
from thesis_pipeline.evaluation.realism import beat_residual

BANDS_HZ: tuple[tuple[float, float], ...] = (
    (0.05, 0.3), (0.3, 0.67), (0.67, 2.0), (2.0, 5.0), (5.0, 15.0), (15.0, 25.0), (25.0, 40.0), (40.0, 60.0), (60.0, 100.0)
)
SNR_CLIP_DB = (-5.0, 35.0)
N_FEATURES = len(BANDS_HZ) + 3


def noise_features(ecg: np.ndarray, fs: float) -> np.ndarray | None:
    """Feature vector (9 band log-fractions, template-residual SNR, its square, HF/LF ratio) or None."""
    x = np.asarray(ecg, np.float64)[:, list(independent_lead_indices())]
    freqs, psd = sp_signal.welch(x, fs=fs, nperseg=min(2048, x.shape[0]), axis=0)
    mean_psd = psd.mean(axis=1)

    def band(lo: float, hi: float) -> float:
        sel = (freqs >= lo) & (freqs < hi)
        return float(np.trapezoid(mean_psd[sel], freqs[sel])) + 1e-18

    total = band(0.05, 100.0)
    fractions = [np.log10(band(lo, hi) / total) for lo, hi in BANDS_HZ]
    res = beat_residual(np.asarray(ecg, np.float64), fs)
    if res is None:
        return None
    snr_res = 10 * np.log10((np.mean(res.ecg**2) + 1e-18) / (np.mean(res.residual**2) + 1e-18))
    hf_lf = np.log10(band(40, 100) / band(0.05, 0.67))
    return np.asarray([*fractions, snr_res, snr_res**2 / 10.0, hf_lf], dtype=np.float64)


@dataclass
class NoiseLevelModel:
    mean: np.ndarray
    scale: np.ndarray
    weights: np.ndarray  # (N_FEATURES + 1,)

    @classmethod
    def fit(cls, features: np.ndarray, snr_db: np.ndarray, l2: float = 1.0) -> "NoiseLevelModel":
        mean, scale = features.mean(0), features.std(0) + 1e-9
        z = np.hstack([(features - mean) / scale, np.ones((len(features), 1))])
        reg = l2 * np.eye(z.shape[1])
        reg[-1, -1] = 0.0
        w = np.linalg.solve(z.T @ z + reg, z.T @ snr_db)
        return cls(mean=mean, scale=scale, weights=w)

    def predict(self, features: np.ndarray) -> np.ndarray:
        z = np.hstack([(np.atleast_2d(features) - self.mean) / self.scale, np.ones((np.atleast_2d(features).shape[0], 1))])
        return np.clip(z @ self.weights, *SNR_CLIP_DB)

    def to_dict(self) -> dict:
        return {"mean": self.mean.tolist(), "scale": self.scale.tolist(), "weights": self.weights.tolist()}

    @classmethod
    def from_dict(cls, d: dict) -> "NoiseLevelModel":
        return cls(np.asarray(d["mean"]), np.asarray(d["scale"]), np.asarray(d["weights"]))
