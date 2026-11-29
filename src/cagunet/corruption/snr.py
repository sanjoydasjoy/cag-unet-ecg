from __future__ import annotations

import numpy as np


class SNRController:
    @staticmethod
    def compute_scaling(clean, noise, snr_db):
        p_signal = np.mean(clean**2)
        p_noise = np.mean(noise**2)

        target_noise_power = p_signal / (10 ** (snr_db / 10))
        scale = np.sqrt(target_noise_power / (p_noise + 1e-8))
        return scale


def compute_snr_db(clean: np.ndarray, noise: np.ndarray, eps: float = 1e-12) -> float:
    """Compute achieved SNR in dB using mean power.

    SNR(dB) = 10 log10(P_signal / P_noise)

    Inputs are expected to be in raw amplitude space (no normalization).
    """
    p_signal = float(np.mean(np.asarray(clean) ** 2))
    p_noise = float(np.mean(np.asarray(noise) ** 2))
    return 10.0 * float(np.log10((p_signal + eps) / (p_noise + eps)))
