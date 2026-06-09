"""CBAM-DAE baseline wrapper (faithful PyTorch port + thesis-trained weights).

The architecture (:class:`CBAMDAE`) is a layer-for-layer port of the official
Keras ``AttentionSkipDAE2`` (Chorney et al., BSPC 2023). Because the official
repo ships no weights, this baseline is trained on THIS thesis's Stage-2
corruption (see scripts/pipeline/train_cbam_dae.py) and therefore operates
directly in the 500 Hz / Stage-3-normalized space the M-models use.

Input adaptation: the model is single-lead with a 512-sample receptive field, so
we apply it per lead on 512-sample windows at 500 Hz (no resampling, since it is
trained at the pipeline rate).
"""

from __future__ import annotations

from pathlib import Path

import torch

from ..base import EXPECTED_FS_HZ, BaselineProvenance, ECGDenoiserBaseline
from .._vendor_adapter import BaselineNotConfiguredError, SingleLeadSegmentAdapter
from .model import CBAMDAE

_REPO = "https://github.com/weschorney/ecgdaecopy"
_COMMIT = "ee7a7ef2ee7ffc88056d4cf723c78bbe9bed5b83"
_SEGMENT_LEN = 512


class CbamDaeDenoiser(ECGDenoiserBaseline):
    def __init__(
        self,
        weights_path: str | None = None,
        device: str = "cpu",
        segment_length: int = _SEGMENT_LEN,
        io_fs_hz: float = EXPECTED_FS_HZ,
        deviations: tuple[str, ...] = (),
    ) -> None:
        self.provenance = BaselineProvenance(
            name="cbam_dae",
            display_name="CBAM-DAE (conv autoencoder + attention)",
            family="autoencoder",
            paper="W. Chorney et al., CBAM autoencoder for denoising ECG, BSPC 86:105242, 2023.",
            repository=_REPO,
            repository_commit=_COMMIT,
            deviations=(
                "Faithful PyTorch port of official Keras AttentionSkipDAE2 "
                "(architecture translated layer-for-layer; LeakyReLU alpha=0.3).",
                "Trained on this thesis's Stage-2 corruption (official repo ships no "
                "weights); applied per-lead on 512-sample windows at 500 Hz.",
                *deviations,
            ),
        )
        super().__init__()

        self.device = torch.device(device)
        if weights_path is None:
            raise BaselineNotConfiguredError(
                "[cbam_dae] no trained weights provided. Train first:\n"
                "  python scripts/pipeline/train_cbam_dae.py --mode baseline --out runs/cbam_dae.pt\n"
                "then pass --baseline-weights runs/cbam_dae.pt"
            )
        weights = Path(weights_path)
        if not weights.exists():
            raise BaselineNotConfiguredError(f"[cbam_dae] weights not found at {weights}.")

        self.model = CBAMDAE().to(self.device)
        state = torch.load(weights, map_location=self.device)
        state = state.get("model_state", state) if isinstance(state, dict) else state
        self.model.load_state_dict(state)
        self.model.eval()

        self._adapter = SingleLeadSegmentAdapter(
            run_segments=self._run_segments,
            model_fs_hz=float(io_fs_hz),  # trained at pipeline rate -> no resample
            segment_length=int(segment_length),
            io_fs_hz=float(io_fs_hz),
        )

    @torch.no_grad()
    def _run_segments(self, segments: torch.Tensor) -> torch.Tensor:
        x = segments.to(self.device).unsqueeze(1)  # (N, 1, 512)
        out = self.model(x)
        return out.squeeze(1).cpu()

    @torch.no_grad()
    def denoise(self, x: torch.Tensor) -> torch.Tensor:
        return self._adapter(x)
