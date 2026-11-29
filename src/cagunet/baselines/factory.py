"""Build a baseline denoiser from its ``--model-type`` name."""

from __future__ import annotations

from .base import ECGDenoiserBaseline

BASELINE_MODEL_TYPES = ("cbam_dae", "bandpass", "unet12")


def build_baseline(
    model_type: str,
    *,
    device: str = "cpu",
    fs_hz: float = 500.0,
    weights_path: str | None = None,
    deviation_note: str | None = None,
) -> ECGDenoiserBaseline:
    """Instantiate a baseline denoiser by name."""
    mt = model_type.lower()
    extra_deviations = (deviation_note,) if deviation_note else ()
    if mt == "bandpass":
        from .bandpass.filter import BandpassDenoiser

        return BandpassDenoiser(fs_hz=fs_hz)
    if mt == "cbam_dae":
        from .cbam_dae.model_wrapper import CbamDaeDenoiser

        return CbamDaeDenoiser(weights_path=weights_path, device=device, io_fs_hz=fs_hz, deviations=extra_deviations)
    if mt == "unet12":
        from .unet12.model_wrapper import Unet12Denoiser

        return Unet12Denoiser(weights_path=weights_path, device=device, deviations=extra_deviations)
    raise ValueError(f"Unknown baseline model_type: {model_type!r}. Expected one of {BASELINE_MODEL_TYPES}.")
