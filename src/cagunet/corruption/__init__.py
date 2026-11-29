"""Stage 2 corruption engine (artifact injection).

This package implements a literature-consistent additive corruption model with:
- NSTDB-style BW/MA/EM noise pools (pre-resampled offline; no runtime resampling)
- Strict power-based SNR scaling
- Optional structural dropouts applied after additive mixing
"""

from .engine import CorruptionEngine, default_config
from .mixer import CorruptionMixer
from .sampler import NSTDBNoiseSampler
from .snr import SNRController, compute_snr_db
from .structural import apply_dropout
from .validation import validate_noise_psd, verify_snr, welch_psd

__all__ = [
    "CorruptionEngine",
    "CorruptionMixer",
    "NSTDBNoiseSampler",
    "SNRController",
    "apply_dropout",
    "compute_snr_db",
    "default_config",
    "validate_noise_psd",
    "verify_snr",
    "welch_psd",
]
