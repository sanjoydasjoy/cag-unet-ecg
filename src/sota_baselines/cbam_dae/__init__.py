"""CBAM-DAE baseline: faithful PyTorch port (trained on Stage-2 corruption)."""

from __future__ import annotations

from .model import CBAMDAE
from .model_wrapper import CbamDaeDenoiser

__all__ = ["CBAMDAE", "CbamDaeDenoiser"]
