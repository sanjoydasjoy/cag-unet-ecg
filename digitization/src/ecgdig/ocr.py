"""OCR of the report header with RapidOCR (ONNX, CPU, no internet needed after the pip install)."""

from __future__ import annotations

import numpy as np

from .phi import HEADER_FRACTION, HeaderReading, Line, find_anchor

_ENGINE = None
MAX_SIDE = 3600  # the header crop is downscaled to this width before OCR (speed, memory)


def _engine():
    global _ENGINE
    if _ENGINE is None:
        from rapidocr_onnxruntime import RapidOCR

        _ENGINE = RapidOCR()
    return _ENGINE


def read_header(rgb: np.ndarray, fraction: float = HEADER_FRACTION) -> HeaderReading:
    """OCR the top ``fraction`` of the sheet; boxes are returned in full-image pixel coordinates."""
    h, w = rgb.shape[:2]
    crop = rgb[: int(h * fraction)]
    scale = min(1.0, MAX_SIDE / crop.shape[1])
    if scale < 1.0:
        from PIL import Image

        crop = np.asarray(Image.fromarray(crop).resize((int(crop.shape[1] * scale), int(crop.shape[0] * scale)), Image.LANCZOS))
    result, _ = _engine()(crop)
    lines: list[Line] = []
    for box, text, conf in result or []:
        xs = [p[0] for p in box]
        ys = [p[1] for p in box]
        lines.append(Line(str(text), int(min(xs) / scale), int(min(ys) / scale), int(max(xs) / scale), int(max(ys) / scale), float(conf)))
    anchor = find_anchor(lines)
    template = "mac5" if anchor is not None else ("mac2000" if lines else "unknown")
    return HeaderReading(lines=lines, anchor_x=anchor, template=template)
