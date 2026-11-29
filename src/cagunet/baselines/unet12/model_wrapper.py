"""Multi-lead U-Net baseline (trained with ``scripts/train/train_baseline.py``)."""

from __future__ import annotations

from pathlib import Path

import torch

from ..base import BaselineProvenance, ECGDenoiserBaseline
from ..segment_adapter import BaselineNotConfiguredError
from .model import DEFAULT_WIDTHS, UNet12


class Unet12Denoiser(ECGDenoiserBaseline):
    def __init__(self, weights_path: str | None = None, device: str = "cpu", deviations: tuple[str, ...] = ()) -> None:
        self.provenance = BaselineProvenance(
            name="unet12",
            display_name="Multi-lead 1D U-Net (12-in / 12-out)",
            family="autoencoder",
            paper="O. Ronneberger, P. Fischer, T. Brox, U-Net, MICCAI 2015 (architecture), adapted to 1D 12-lead ECG.",
            deviations=(
                "Defined in this repository: all 12 leads and the full 10 s record, without a corruption estimator or "
                "conditioning.",
                "Trained on the noise models, device filter and normalization of this study with an MSE loss; "
                "checkpoint = lowest validation RMSE in mV.",
                *deviations,
            ),
        )
        super().__init__()
        if weights_path is None:
            raise BaselineNotConfiguredError(
                "[unet12] no trained weights provided. Train first:\n"
                "  python scripts/train/train_baseline.py --model unet12 --mode electrode --run-id unet12_electrode_s0\n"
                "then pass --baseline-weights outputs/runs/unet12_electrode_s0/best_model.pt"
            )
        path = Path(weights_path)
        if not path.exists():
            raise BaselineNotConfiguredError(f"[unet12] weights not found at {path}.")
        self.device = torch.device(device)
        payload = torch.load(path, map_location=self.device)
        widths = tuple(payload.get("widths", DEFAULT_WIDTHS))
        self.model = UNet12(widths=widths).to(self.device)
        self.model.load_state_dict(payload["model_state"])
        self.model.eval()

    @torch.no_grad()
    def denoise(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x.to(self.device, dtype=torch.float32)).to(x.device)
