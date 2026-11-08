"""Reading phone photos (HEIC/JPEG/PNG) as plain RGB arrays; writing metadata-free PNGs."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

try:  # iPhone photos are HEIC
    import pillow_heif

    pillow_heif.register_heif_opener()
except ImportError:  # pragma: no cover - JPEG/PNG still work
    pass


def read_rgb(path: Path) -> np.ndarray:
    """(H, W, 3) uint8 with the camera orientation applied; no metadata is kept."""
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        return np.asarray(im)


def write_png(path: Path, rgb: np.ndarray) -> None:
    """Lossless PNG without any EXIF / device / GPS / time metadata."""
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb).save(path, format="PNG", compress_level=6)
