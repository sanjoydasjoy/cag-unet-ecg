"""Read the structure of a flattened ECG sheet: scale from the printed grid, calibration pulses, device and settings from the footer.

Why these cues and not lead-label OCR: small labels sitting on a grid are read badly on phone photos. The grid gives the scale in px per
mm, the calibration pulses give row position and gain, and the footer line names the device, speed, gain and layout. From the footer only
a closed vocabulary of tokens is kept, never free text, so nothing identifying can pass through this module.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import cv2
import numpy as np

COARSE_MM = 5.0  # a bold grid square
FOOTER_FRACTION = 0.09
DARK_RATIO = 0.70  # a trace pixel is at least this much darker than the local paper
MIN_DARK_RATIO = 0.45
REDDISH = 0.04  # red minus green, as a share of the paper brightness
MIN_INK_AREA = 60  # px, at about 11 px per mm: below this it is a grid dot or a speck
INK_SHARE_12X1 = 0.10
DENSE_INK = 0.15
PULSE_WIDTH_GE_MM = 4.0  # GE pulses are about 5 mm wide, SE-12 about 3 mm


@dataclass
class Pulse:
    x_left: int
    x_right: int
    y_top: int
    y_bottom: int  # the baseline (0 mV) of the row

    @property
    def height(self) -> int:
        return self.y_bottom - self.y_top


@dataclass
class SheetLayout:
    px_per_mm_x: float
    px_per_mm_y: float
    grid_ok: bool
    pulses: list[Pulse] = field(default_factory=list)
    device: str = "unknown"  # mac5 | mac2000 | se12 | unknown
    layout: str = "unknown"  # 3x4+1 | 12x1 | unknown
    speed_mm_s: float | None = None
    gain_mm_mv: float | None = None
    filter_text: str = ""
    pulse_width_mm: float = 0.0
    pulse_height_mm: float = 0.0
    row_fit: list[int] = field(default_factory=list)  # the best four equally spaced rows
    row_share: float = 0.0  # share of the ink on those rows
    ink_share: float = 0.0  # share of ink in the signal area: GE sheets about 2-7 %, SE-12 about 19-38 %
    layout_unsure: bool = False


def trace_mask(rgb: np.ndarray, neutral_only: bool = True) -> np.ndarray:
    """Boolean mask of the printed trace. The grid is pink, so it stays bright in the red channel where the trace is dark; tiny specks
    (the grey dots of the GE grid, paper texture) are removed by area."""
    red = rgb[..., 0].astype(np.float32)
    paper = cv2.GaussianBlur(cv2.dilate(red, np.ones((9, 9), np.uint8)), (0, 0), 25)
    ratio = red / np.maximum(paper, 1.0)
    # the darkness of grid and trace differs per photo: the cut sits between them, measured on everything darker than clean paper
    candidates = np.clip(ratio[ratio < 0.88] * 255, 0, 255).astype(np.uint8)
    cut = DARK_RATIO
    if candidates.size > 1000:
        otsu, _ = cv2.threshold(candidates.reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        cut = float(np.clip(otsu / 255, MIN_DARK_RATIO, DARK_RATIO))
    # trace ink is neutral; a dark grid line is still reddish, so it is left out however dark the photo made it
    reddish = (rgb[..., 0].astype(np.float32) - rgb[..., 1].astype(np.float32)) > REDDISH * paper
    ink = ((ratio < cut) & ~reddish).astype(np.uint8) if neutral_only else (ratio < cut).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    keep = stats[:, cv2.CC_STAT_AREA] >= MIN_INK_AREA
    keep[0] = False
    return keep[labels]


def _period(profile: np.ndarray, low: float, high: float) -> tuple[float, float]:
    """Strongest period of a 1-D profile within [low, high] samples and its peak-to-median strength."""
    p = profile - cv2.GaussianBlur(profile.reshape(-1, 1).astype(np.float32), (0, 0), 30).ravel()
    n = len(p)
    spec = np.abs(np.fft.rfft(p * np.hanning(n), n=4 * n))
    freqs = np.fft.rfftfreq(4 * n)
    band = (freqs > 1 / high) & (freqs < 1 / low)
    if not band.any():
        return 0.0, 0.0
    k = int(np.argmax(spec * band))
    return float(1 / freqs[k]), float(spec[k] / (np.median(spec[band]) + 1e-9))


def grid_scale(rgb: np.ndarray) -> tuple[float, float, bool]:
    """px per mm along x and y from the period of the bold grid (red minus green shows a pink grid, grey is used for a grey one)."""
    h, w = rgb.shape[:2]
    core = rgb[int(0.3 * h) : int(0.9 * h), int(0.05 * w) : int(0.95 * w)].astype(np.float32)
    colour = core[..., 0] - core[..., 1]
    grey = core.mean(axis=2)
    # A printed sheet of about 280 mm across: the bold square is w / 56 give or take 35 %
    guess = w / 56
    best = (0.0, 0.0, 0.0)
    for img in (colour, grey):
        px, sx = _period(img.mean(axis=0), 0.65 * guess, 1.35 * guess)
        py, sy = _period(img.mean(axis=1), 0.65 * guess, 1.35 * guess)
        if min(sx, sy) > best[2]:
            best = (px, py, min(sx, sy))
    ok = best[2] > 4.0 and 0.9 < best[0] / max(best[1], 1e-6) < 1.1
    if not ok:
        return w / 280.0, w / 280.0, False
    return best[0] / COARSE_MM, best[1] / COARSE_MM, True


def ink_profile(mask: np.ndarray, px_mm_y: float) -> np.ndarray:
    """Share of ink per image row, across the signal area, lightly smoothed."""
    h, w = mask.shape
    profile = mask[:, int(0.06 * w) : int(0.94 * w)].mean(axis=1)
    win = max(3, round(0.6 * px_mm_y))
    return np.convolve(profile, np.ones(win) / win, mode="same")


def four_row_fit(profile: np.ndarray, px_mm_y: float) -> tuple[list[int], float]:
    """Best four equally spaced rows (a 3x4+1 sheet): their positions and the share of the signal area's ink lying within 3 mm of them.

    GE printers space the rows evenly; a 12x1 sheet spreads its ink over the page, so this share separates the two families.
    """
    h = len(profile)
    start, stop = int(0.15 * h), int(0.97 * h)  # the bold header above is not a row
    body = profile.copy()
    body[:start] = 0
    body[stop:] = 0
    total = float(body.sum()) + 1e-9
    cum = np.concatenate(([0.0], np.cumsum(body)))
    half = round(3 * px_mm_y)
    best: tuple[list[int], float] = ([], 0.0)
    for spacing in range(round(25 * px_mm_y), round(50 * px_mm_y), 2):
        for y0 in range(start, stop - 3 * spacing, 2):
            rows = [y0 + k * spacing for k in range(4)]
            share = sum(cum[min(h, r + half + 1)] - cum[max(0, r - half)] for r in rows) / total
            if share > best[1]:
                best = (rows, float(share))
    return best


def _vertical_runs(column: np.ndarray, min_len: int, max_len: int) -> list[tuple[int, int]]:
    d = np.diff(np.concatenate(([0], column.astype(np.int8), [0])))
    starts, ends = np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]
    return [(int(s), int(e)) for s, e in zip(starts, ends) if min_len <= e - s <= max_len]


def find_pulses(mask: np.ndarray, px_mm_x: float, px_mm_y: float) -> list[Pulse]:
    """Calibration pulses in the left quarter: two vertical strokes about 10 mm tall and 2-8 mm apart, joined along the top."""
    h, w = mask.shape
    # the 2 px of tolerance in a stroke come from a tiny closing: strokes photographed slightly tilted stay in one column band
    closed = cv2.morphologyEx(mask[:, : int(0.25 * w)].astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 3), np.uint8)) > 0
    lo, hi = round(7.5 * px_mm_y), round(12.5 * px_mm_y)
    strokes = []
    for x in range(closed.shape[1]):
        for s, e in _vertical_runs(closed[:, x], lo, hi):
            strokes.append((x, s, e))
    pulses: list[Pulse] = []
    used: list[tuple[int, int, int, int]] = []
    for i, (xa, sa, ea) in enumerate(strokes):
        for xb, sb, eb in strokes[i + 1 :]:
            dx = xb - xa
            if dx > 8 * px_mm_x:
                break
            if dx < 2 * px_mm_x or abs(sa - sb) > 1.2 * px_mm_y:
                continue
            top = min(sa, sb)
            join = closed[max(0, top - 3) : top + round(1.5 * px_mm_y), xa : xb + 1].any(axis=0).mean()
            if join < 0.9:
                continue
            box = (xa, top, xb, max(ea, eb))
            if any(abs(box[1] - u[1]) < 3 * px_mm_y and abs(box[0] - u[0]) < 10 * px_mm_x for u in used):
                continue
            used.append(box)
            pulses.append(Pulse(xa, xb, top, max(ea, eb)))
    return _keep_aligned(pulses, px_mm_x, px_mm_y)


def _keep_aligned(pulses: list[Pulse], px_mm_x: float, px_mm_y: float) -> list[Pulse]:
    """A printer draws every pulse at one horizontal position and one size; steep QRS strokes that look like pulses do not line up.
    Among the candidates about 10 mm tall, take the largest group sharing left edge and width, and prefer the leftmost such group."""
    tall = [q for q in pulses if 7.5 * px_mm_y <= q.height <= 12.5 * px_mm_y]
    best: list[Pulse] = []
    for ref in sorted(tall, key=lambda q: q.x_left):
        width = ref.x_right - ref.x_left
        group = [q for q in tall if abs(q.x_left - ref.x_left) <= 1.5 * px_mm_x and abs((q.x_right - q.x_left) - width) <= 1.2 * px_mm_x
                 and abs(q.height - ref.height) <= 0.15 * ref.height]
        if len(group) > len(best):
            best = group
    # one pulse per row
    out: list[Pulse] = []
    for q in sorted(best, key=lambda q: q.y_top):
        if out and q.y_top - out[-1].y_top < 1.5 * px_mm_y:
            continue
        out.append(q)
    return out


FOOTER_TOKENS = {
    "se12": re.compile(r"SE\W?-?12", re.I),
    "mac5": re.compile(r"MAC\W*5|HD\s*Pace", re.I),
    "mac2000": re.compile(r"MAC\W*2000|MAC\W*2\s*0", re.I),
    "3x4+1": re.compile(r"4\s*by\s*2\.?5|\+\s*1\s*rhythm", re.I),
    "12x1": re.compile(r"1\s*[*x]\s*10(\.0)?\s*s", re.I),
}
SPEED = re.compile(r"(\d{2}(?:\.\d)?)\s*mm\s*/?\s*s", re.I)
GAIN = re.compile(r"(\d{1,2}(?:\.\d)?)\s*mm\s*/?\s*mv", re.I)
FILTER = re.compile(r"(\d+(?:\.\d+)?)\s*[~-]\s*(\d+(?:\.\d+)?)\s*Hz", re.I)


def parse_footer(text: str) -> dict:
    """Closed vocabulary only: device, layout, speed, gain, filter band."""
    out: dict = {"device": "unknown", "layout": "unknown", "speed_mm_s": None, "gain_mm_mv": None, "filter_text": ""}
    for dev in ("se12", "mac5", "mac2000"):
        if FOOTER_TOKENS[dev].search(text):
            out["device"] = dev
            break
    for lay in ("3x4+1", "12x1"):
        if FOOTER_TOKENS[lay].search(text):
            out["layout"] = lay
            break
    m = SPEED.search(text)
    if m:
        out["speed_mm_s"] = float(m.group(1))
    m = GAIN.search(text)
    if m:
        out["gain_mm_mv"] = float(m.group(1))
    m = FILTER.search(text)
    if m:
        out["filter_text"] = f"{m.group(1)}-{m.group(2)}"
    return out


def footer_text(rgb: np.ndarray) -> str:
    """OCR of the bottom strip only; the caller must keep only what parse_footer extracts."""
    from .ocr import _engine

    h, w = rgb.shape[:2]
    strip = rgb[int((1 - FOOTER_FRACTION) * h) :]
    parts = []
    for a in range(0, 3):  # overlapping pieces, because the OCR shrinks long images and the footer print is small
        piece = strip[:, int(a * 0.3 * w) : int((a * 0.3 + 0.4) * w)]
        result, _ = _engine()(piece)
        parts.extend(str(r[1]) for r in result or [])
    return " ".join(parts)


def read_layout(rgb: np.ndarray, ocr: bool = True) -> SheetLayout:
    px, py, ok = grid_scale(rgb)
    mask = trace_mask(rgb, neutral_only=False)  # pulses cross grid lines: leaving out reddish pixels would break them apart
    lay = SheetLayout(px, py, ok, find_pulses(mask, px, py))
    if ocr:
        info = parse_footer(footer_text(rgb))
        lay.device, lay.layout, lay.speed_mm_s, lay.gain_mm_mv, lay.filter_text = (
            info["device"], info["layout"], info["speed_mm_s"], info["gain_mm_mv"], info["filter_text"])
    if lay.pulses:
        lay.pulse_width_mm = float(np.median([q.x_right - q.x_left for q in lay.pulses])) / px
        lay.pulse_height_mm = float(np.median([q.height for q in lay.pulses])) / py
        if not ok:  # the pulse is 10 mm tall: a better scale than a guess when the grid could not be read
            scale = float(np.median([q.height for q in lay.pulses])) / 10.0
            lay.px_per_mm_x, lay.px_per_mm_y = scale, scale
    lay.row_fit, lay.row_share = four_row_fit(ink_profile(mask, lay.px_per_mm_y), lay.px_per_mm_y)
    h = mask.shape[0]
    lay.ink_share = float(mask[int(0.3 * h) : int(0.93 * h)].mean())
    by_ink = "3x4+1" if lay.ink_share < INK_SHARE_12X1 else "12x1"
    n = len(lay.pulses)
    # wide pulses mean GE, unless the ink is as dense as 12 rows: a GE sheet stays below about 9 % (extra false pulses do occur on GE sheets)
    by_pulse = "3x4+1" if lay.pulse_width_mm >= PULSE_WIDTH_GE_MM and lay.ink_share < DENSE_INK else "12x1"
    if lay.layout == "unknown":
        lay.layout = by_pulse if n >= 2 else by_ink
    # sure when printed text decided, or several pulses agree; few pulses that contradict the ink are often false detections
    lay.layout_unsure = lay.device == "unknown" and (n < 2 or (n < 4 and by_pulse != by_ink))
    return lay
