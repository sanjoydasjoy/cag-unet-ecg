"""DeScoD-ECG baseline — runs the OFFICIAL vendored model + pretrained weights.

Source
------
H. Li, G. Ditzler, J. Roveda, A. Li, "DeScoD-ECG: Deep Score-Based Diffusion
Model for ECG Baseline Wander and Noise Removal," IEEE JBHI, 2023.
DOI: 10.1109/JBHI.2023.3237712

Official code (vendored under ``_vendor/``, see README.md):
  repo:   https://github.com/HuayuLiArizona/Score-based-ECG-Denoising
  commit: f32cd5a47bd99e6064a894711af49366e627b748 (branch main)
  license: research-use only (Univ. of Arizona); see _vendor/LICENSE.txt

What this wrapper does
----------------------
* Imports the official ``ConditionalModel`` (denoising_model_small.py) and
  ``DDPM`` (main_model.py) directly from the vendored repo — the architecture is
  NOT reimplemented.
* Builds the model from the official ``config/base.yaml`` (feats=80, 50 diffusion
  steps, quadratic schedule) and loads the shipped checkpoint
  ``check_points/noise_type_{1,2}/model.pth`` (trained on QTDB beats + NSTDB BW).
* Adapts our 12-lead / 500 Hz / anchored-normalized Stage-3 tensors to the
  model's native single-lead 512-sample segments and back
  (:class:`SingleLeadSegmentAdapter`).

Official pretrained checkpoint sampling rate (traced from vendored code)
---------------------------------------------------------------------
* QTDB clean beats: resampled to **360 Hz** via ``resample_poly(..., newFs=360,
  fields['fs'])`` in ``_vendor/Data_Preparation/Prepare_QTDatabase.py`` (L11,
  L70–75).
* NSTDB BW noise: loaded at native WFDB rate (no resample in
  ``Prepare_NSTDB.py``); combined with 512-sample beat windows in
  ``data_preparation.py`` (L137–144) — therefore training tensors are **512
  samples at 360 Hz** (NSTDB is 360 Hz on PhysioNet; beat/noise indexing assumes
  matched rate).
* Training entry: ``main_exp.py`` → ``Data_Preparation(n_type)`` → permute to
  ``(N, 1, 512)`` → ``utils.train`` → saves ``check_points/noise_type_{n}/model.pth``.
* No additional resampling exists between data tensors and ``DDPM`` forward.

Faithful pretrained inference (what we reproduce vs what we cannot)
---------------------------------------------------------------------
Reproduced for shipped weights:
  1. Resample pipeline input 500 Hz → **360 Hz** (``model_fs_hz=360``).
  2. Non-overlapping **512-sample** segments per lead.
  3. Official ``DDPM.denoising`` on ``(N, 1, 512)`` tensors.

NOT reproduced (cross-domain when using PTB-XL Stage-3):
  * QTDB beat isolation, ``init_padding=16``, baseline centering
    ``beat - (beat[0]+beat[-1])/2`` (``data_preparation.py`` L118–123).
  * NSTDB BW noise injection (we denoise Stage-3 corrupted signal instead).

Documented reproducibility assumptions / deviations
---------------------------------------------------
* Pretrained weights are applied cross-domain to PTB-XL 12-lead 500 Hz strips.
  A fair arm uses ``train_descod.py`` with ``--baseline-native-fs 500``.
* Two unused imports in the vendored ``denoising_model_small.py``
  (``torchsummary``, ``leaf_audio_pytorch`` — only referenced in that file's
  ``__main__`` demo) are satisfied with lightweight stubs at import time so the
  model loads without pulling those heavy deps. The model code itself is unchanged.
"""

from __future__ import annotations

import importlib
import sys
import types
from pathlib import Path

import torch
import yaml

from ..base import EXPECTED_FS_HZ, BaselineProvenance, ECGDenoiserBaseline
from .._vendor_adapter import BaselineNotConfiguredError, SingleLeadSegmentAdapter

_REPO = "https://github.com/HuayuLiArizona/Score-based-ECG-Denoising"
_COMMIT = "f32cd5a47bd99e6064a894711af49366e627b748"
_DEFAULT_VENDOR = Path(__file__).resolve().parent / "_vendor"

# Official pretrained training rate (see Prepare_QTDatabase.py newFs=360).
_NATIVE_FS_HZ = 360.0
_SEGMENT_LEN = 512


def _install_unused_import_stubs() -> None:
    """Satisfy two imports used only by the vendored file's __main__ demo."""
    if "torchsummary" not in sys.modules:
        m = types.ModuleType("torchsummary")
        m.summary = lambda *a, **k: None  # type: ignore[attr-defined]
        sys.modules["torchsummary"] = m
    if "leaf_audio_pytorch" not in sys.modules:
        pkg = types.ModuleType("leaf_audio_pytorch")
        frontend = types.ModuleType("leaf_audio_pytorch.frontend")
        pkg.frontend = frontend  # type: ignore[attr-defined]
        sys.modules["leaf_audio_pytorch"] = pkg
        sys.modules["leaf_audio_pytorch.frontend"] = frontend


def import_descod_modules(vendor_dir: Path):
    """Import the vendored official DeScoD modules + config (no reimplementation)."""
    if not (Path(vendor_dir) / "main_model.py").exists():
        raise BaselineNotConfiguredError(
            f"[descod] vendored official code not found at {vendor_dir}.\n"
            f"  git clone {_REPO} \"{vendor_dir}\"\n"
            f"  cd \"{vendor_dir}\" && git checkout {_COMMIT}\n"
        )
    _install_unused_import_stubs()
    vendor = str(vendor_dir)
    if vendor not in sys.path:
        sys.path.insert(0, vendor)
    dms = importlib.import_module("denoising_model_small")
    mm = importlib.import_module("main_model")
    with (Path(vendor_dir) / "config" / "base.yaml").open("r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    return dms, mm, config


def build_descod_ddpm(
    vendor_dir: Path,
    device: torch.device | str,
    *,
    weights_path: str | Path | None = None,
    feats: int | None = None,
):
    """Construct the official ConditionalModel+DDPM (optionally load weights)."""
    dms, mm, config = import_descod_modules(Path(vendor_dir))
    n_feats = int(feats) if feats is not None else int(config["train"]["feats"])
    base_model = dms.ConditionalModel(n_feats).to(device)
    ddpm = mm.DDPM(base_model, config, device)
    if weights_path is not None:
        ddpm.load_state_dict(torch.load(weights_path, map_location=device))
    ddpm.to(device)
    return ddpm, config


class DeScoDDenoiser(ECGDenoiserBaseline):
    def __init__(
        self,
        weights_path: str | None = None,
        device: str = "cpu",
        vendor_dir: str | Path | None = None,
        noise_type: int = 1,
        n_shots: int = 1,
        model_fs_hz: float = _NATIVE_FS_HZ,
        segment_length: int = _SEGMENT_LEN,
        io_fs_hz: float = EXPECTED_FS_HZ,
        sampling_seed: int = 0,
        deviations: tuple[str, ...] = (),
    ) -> None:
        self.provenance = BaselineProvenance(
            name="descod",
            display_name="DeScoD-ECG (diffusion)",
            family="diffusion",
            paper="H. Li et al., DeScoD-ECG, IEEE JBHI 2023, DOI:10.1109/JBHI.2023.3237712",
            repository=_REPO,
            repository_commit=_COMMIT,
            deviations=(
                "Pretrained QTDB-beat (360 Hz) + NSTDB-BW weights applied cross-domain "
                "to PTB-XL 12-lead 500 Hz via per-lead resample(500->360 Hz)+512-sample "
                "segmentation (SingleLeadSegmentAdapter).",
                f"n_shots={n_shots}, noise_type={noise_type} (official ensemble averaging).",
                *deviations,
            ),
        )
        super().__init__()

        self.device = torch.device(device)
        self.vendor_dir = Path(vendor_dir) if vendor_dir is not None else _DEFAULT_VENDOR
        self.n_shots = int(n_shots)
        self.sampling_seed = int(sampling_seed)

        if not (self.vendor_dir / "main_model.py").exists():
            raise BaselineNotConfiguredError(
                f"[descod] vendored official code not found at {self.vendor_dir}.\n"
                f"Clone it (pinned commit) per sota_baselines/README.md:\n"
                f"  git clone {_REPO} \"{self.vendor_dir}\"\n"
                f"  cd \"{self.vendor_dir}\" && git checkout {_COMMIT}\n"
            )

        weights = (
            Path(weights_path)
            if weights_path is not None
            else self.vendor_dir / "check_points" / f"noise_type_{int(noise_type)}" / "model.pth"
        )
        if not weights.exists():
            raise BaselineNotConfiguredError(
                f"[descod] weights not found at {weights}. The official repo ships "
                f"check_points/noise_type_1/model.pth and noise_type_2/model.pth."
            )

        self._ddpm = self._build_model(weights)
        self._adapter = SingleLeadSegmentAdapter(
            run_segments=self._run_segments,
            model_fs_hz=float(model_fs_hz),
            segment_length=int(segment_length),
            io_fs_hz=float(io_fs_hz),
        )

    def _build_model(self, weights: Path) -> torch.nn.Module:
        ddpm, _config = build_descod_ddpm(self.vendor_dir, self.device, weights_path=weights)
        ddpm.eval()
        return ddpm

    @torch.no_grad()
    def _run_segments(self, segments: torch.Tensor) -> torch.Tensor:
        # segments: (N, 512) at native rate -> (N, 1, 512) for the official model.
        torch.manual_seed(self.sampling_seed)
        x = segments.to(self.device).unsqueeze(1)
        out = self._ddpm.denoising(x)
        for _ in range(self.n_shots - 1):
            out = out + self._ddpm.denoising(x)
        if self.n_shots > 1:
            out = out / float(self.n_shots)
        return out.squeeze(1).cpu()

    @torch.no_grad()
    def denoise(self, x: torch.Tensor) -> torch.Tensor:
        return self._adapter(x)
