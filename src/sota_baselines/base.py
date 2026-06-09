"""Unified interface for ECG denoising baselines.

Every baseline plugged into the evaluation system MUST subclass
:class:`ECGDenoiserBaseline` and implement :meth:`denoise`. This guarantees
plug-and-play compatibility with the Stage 2 -> Stage 7 evaluation path without
copying any of the M0/M1/M2 pipeline.

Tensor contract
---------------
``denoise`` receives and returns tensors in the *exact* space the M-models are
scored on:

  * shape: ``(B, T, C)`` with ``C = 12`` leads (canonical time-lead layout, see
    :mod:`thesis_pipeline.pipeline.tensor_layout`),
  * values: anchored-normalized Stage-3 signal (the same ``stage3_preprocessed``
    tensor the M-models consume),
  * sampling rate: 500 Hz,
  * dtype: ``float32``.

This is what makes the comparison *fair*: a baseline denoises the identical
corrupted input and is scored by the identical metric registry against the same
``clean_ecg_normalized`` target.
"""

from __future__ import annotations

import abc
from dataclasses import dataclass, field

import torch

EXPECTED_LEADS = 12
EXPECTED_FS_HZ = 500.0


@dataclass(frozen=True)
class BaselineProvenance:
    """Traceability record attached to every baseline (for the paper/methods).

    Attributes
    ----------
    name: short identifier used by the ``--model-type`` flag.
    display_name: human-readable name for tables/figures.
    family: e.g. ``"diffusion"``, ``"autoencoder"``, ``"classical"``.
    paper: full citation of the source paper.
    repository: official/verified code URL (empty for code-free classical
        methods).
    repository_commit: pinned commit/tag of the vendored code, if applicable.
    deviations: explicit list of any deviations from the original setup. An
        empty list asserts a faithful reproduction.
    """

    name: str
    display_name: str
    family: str
    paper: str
    repository: str = ""
    repository_commit: str = ""
    deviations: tuple[str, ...] = field(default_factory=tuple)

    def as_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "display_name": self.display_name,
            "family": self.family,
            "paper": self.paper,
            "repository": self.repository,
            "repository_commit": self.repository_commit,
            "deviations": list(self.deviations),
        }


class ECGDenoiserBaseline(abc.ABC):
    """Abstract base class for all denoising baselines."""

    #: Subclasses MUST set this so results stay traceable.
    provenance: BaselineProvenance

    def __init__(self) -> None:
        if not hasattr(self, "provenance"):
            raise TypeError(
                f"{type(self).__name__} must define a `provenance` BaselineProvenance "
                "before calling super().__init__()."
            )

    @abc.abstractmethod
    def denoise(self, x: torch.Tensor) -> torch.Tensor:
        """Denoise a batch of anchored-normalized Stage-3 signals.

        Parameters
        ----------
        x: ``(B, T, 12)`` float32 tensor (500 Hz, anchored-normalized).

        Returns
        -------
        ``(B, T, 12)`` float32 tensor in the same space and shape as ``x``.
        """
        raise NotImplementedError

    # -- shared helpers -------------------------------------------------

    @staticmethod
    def _validate_io(x: torch.Tensor, *, name: str = "input") -> None:
        if x.ndim != 3:
            raise ValueError(f"{name} must be rank-3 (B, T, 12); got {tuple(x.shape)}")
        if x.shape[-1] != EXPECTED_LEADS:
            raise ValueError(
                f"{name} must have {EXPECTED_LEADS} leads on the last axis; got {tuple(x.shape)}"
            )

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        self._validate_io(x, name="denoise input")
        y = self.denoise(x)
        self._validate_io(y, name="denoise output")
        if y.shape != x.shape:
            raise ValueError(
                f"denoise must preserve shape; in={tuple(x.shape)} out={tuple(y.shape)}"
            )
        return y
