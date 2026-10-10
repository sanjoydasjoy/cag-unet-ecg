"""Factory mapping ``--model-type`` names to fully-runnable baseline instances.

All registered baselines are real and runnable:
  * ``bandpass`` : classical SciPy Butterworth (no training).
  * ``descod``   : official vendored DeScoD-ECG (shipped or retrained weights).
  * ``cbam_dae`` : faithful PyTorch port of AttentionSkipDAE2 (trained weights).
  * ``unet12``   : multi-lead 1D U-Net control baseline (trained with scripts/pipeline/train_unet12.py).
"""

from __future__ import annotations

from .base import ECGDenoiserBaseline

BASELINE_MODEL_TYPES = ("descod", "cbam_dae", "bandpass", "unet12")


def build_baseline(
    model_type: str,
    *,
    device: str = "cpu",
    fs_hz: float = 500.0,
    weights_path: str | None = None,
    vendor_dir: str | None = None,
    noise_type: int = 1,
    n_shots: int = 1,
    native_fs_hz: float | None = None,
    deviation_note: str | None = None,
) -> ECGDenoiserBaseline:
    """Instantiate a baseline denoiser by name."""

    mt = model_type.lower()
    extra_deviations = (deviation_note,) if deviation_note else ()
    if mt == "bandpass":
        # Import from submodule directly (Kaggle infra may clear __init__.py exports).
        from .bandpass.filter import BandpassDenoiser

        return BandpassDenoiser(fs_hz=fs_hz)
    if mt == "descod":
        from .descod_ecg.model_wrapper import DeScoDDenoiser

        kwargs: dict = {}
        if native_fs_hz is not None:
            kwargs["model_fs_hz"] = float(native_fs_hz)
        return DeScoDDenoiser(
            weights_path=weights_path,
            device=device,
            vendor_dir=vendor_dir,
            noise_type=noise_type,
            n_shots=n_shots,
            io_fs_hz=fs_hz,
            deviations=extra_deviations,
            **kwargs,
        )
    if mt == "cbam_dae":
        from .cbam_dae.model_wrapper import CbamDaeDenoiser

        return CbamDaeDenoiser(
            weights_path=weights_path,
            device=device,
            io_fs_hz=fs_hz,
            deviations=extra_deviations,
        )
    if mt == "unet12":
        from .unet12.model_wrapper import Unet12Denoiser

        return Unet12Denoiser(weights_path=weights_path, device=device, deviations=extra_deviations)
    raise ValueError(f"Unknown baseline model_type: {model_type!r}. Expected one of {BASELINE_MODEL_TYPES}.")
