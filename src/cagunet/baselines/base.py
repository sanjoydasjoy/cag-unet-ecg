"""Common interface of the baseline denoisers.

``denoise`` receives and returns the tensors the proposed model works on: shape ``(B, T, 12)`` (time-lead layout, see
:mod:`cagunet.pipeline.tensor_layout`), float32, 500 Hz, after the device filter and the robust normalization of the input.
"""

from __future__ import annotations

import abc
from dataclasses import dataclass, field

import torch

EXPECTED_LEADS = 12
EXPECTED_FS_HZ = 500.0


@dataclass(frozen=True)
class BaselineProvenance:
    """Source of a baseline and how it deviates from it.

    Attributes
    ----------
    name: short identifier used by the ``--model-type`` flag.
    display_name: human-readable name for tables/figures.
    family: e.g. ``"autoencoder"`` or ``"classical"``.
    paper: full citation of the source paper.
    repository: code URL of the source (empty for classical methods).
    repository_commit: commit the port follows, if applicable.
    deviations: differences from the original setup.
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

    #: Set by every subclass.
    provenance: BaselineProvenance

    def __init__(self) -> None:
        if not hasattr(self, "provenance"):
            raise TypeError(
                f"{type(self).__name__} must define a `provenance` BaselineProvenance "
                "before calling super().__init__()."
            )

    @abc.abstractmethod
    def denoise(self, x: torch.Tensor) -> torch.Tensor:
        """Denoise a batch of normalized signals.

        Parameters
        ----------
        x: ``(B, T, 12)`` float32 tensor (500 Hz).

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
