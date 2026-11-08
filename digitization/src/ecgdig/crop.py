"""Find the ECG sheet in a phone photo and flatten it: corner detection + perspective warp (classical vision, runs locally).

The mask keeps pixels close to the paper colour measured at the centre of each photo (LAB a/b distance, with a lightness floor relative
to the paper), because white balance differs between photos and the same cloth can look nearly colourless in some of them. Opening removes small white patterns and detaches other sheets that touch this one at
a corner. A straight line is then fitted robustly (RANSAC) to each of the four edges of the largest component, and the corners are the
intersections of those lines: a leak or a shadow along part of an edge does not move the line. Every result carries quality flags, so
that only doubtful sheets need a human look.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

WORK_SIDE = 1000  # detection runs on this long side
LIGHT_FLOOR_RANGE = (0.6, 0.85)  # allowed lightness cut, as shares of the paper lightness
STRICT_LEVELS = ((1.0, 0.6), (0.75, 0.85), (0.6, 0.9))  # retries when a fit looks wrong: colour limit factor, lowest lightness cut
MIN_COLOUR_DIST, MAX_COLOUR_DIST = 4.0, 12.0  # LAB a/b distance from the paper colour
RANSAC_TOL = 3.0  # pixels at WORK_SIDE


@dataclass
class SheetQuad:
    corners: np.ndarray  # (4, 2) float32 in full-image pixels: top-left, top-right, bottom-right, bottom-left
    area_frac: float  # quadrilateral area / image area
    fill: float  # share of the quadrilateral covered by the paper mask
    aspect: float  # long side / short side
    width_px: float
    height_px: float
    flags: list[str] = field(default_factory=list)


def paper_mask(small_rgb: np.ndarray, level: int = 0) -> np.ndarray:
    """uint8 mask of pixels that look like THIS photo's paper. The paper colour is measured at the centre of the photo, so changes in
    white balance do not matter; shadow on the paper is tolerated through the lightness floor, and any part it still removes is bridged
    by the line fit."""
    lab = cv2.cvtColor(small_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    h, w = lab.shape[:2]
    core = lab[int(0.3 * h) : int(0.7 * h), int(0.3 * w) : int(0.7 * w)].reshape(-1, 3)
    light = np.median(core[:, 0])
    paper = np.median(core[core[:, 0] > 0.9 * light], axis=0)  # ignores the dark traces
    dist = np.hypot(lab[..., 1] - paper[1], lab[..., 2] - paper[2])
    otsu, _ = cv2.threshold(np.clip(dist * 8, 0, 255).astype(np.uint8), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    limit = float(np.clip(otsu / 8, MIN_COLOUR_DIST, MAX_COLOUR_DIST)) * STRICT_LEVELS[level][0]
    close_colour = dist < limit
    # the lightness cut sits between this photo's background and its paper, inside limits that keep shadowed paper where possible
    light8 = np.clip(lab[..., 0], 0, 255).astype(np.uint8)
    otsu_light, _ = cv2.threshold(light8[close_colour].reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    floor = float(np.clip(otsu_light, STRICT_LEVELS[level][1] * paper[0], max(STRICT_LEVELS[level][1], LIGHT_FLOOR_RANGE[1]) * paper[0]))
    mask = (close_colour & (lab[..., 0] > floor)).astype(np.uint8) * 255
    side = max(h, w)
    close = cv2.getStructuringElement(cv2.MORPH_RECT, (max(3, side // 100),) * 2)
    opened = cv2.getStructuringElement(cv2.MORPH_RECT, (max(3, side // 40),) * 2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, close)  # dark traces and printed text inside the sheet
    return cv2.morphologyEx(mask, cv2.MORPH_OPEN, opened)  # flowers on the cloth, bridges to neighbouring sheets


def order_corners(pts: np.ndarray) -> np.ndarray:
    """(4, 2) points -> top-left, top-right, bottom-right, bottom-left."""
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    centre = pts.mean(axis=0)
    angle = np.arctan2(pts[:, 1] - centre[1], pts[:, 0] - centre[0])
    ring = pts[np.argsort(angle)]  # clockwise in image coordinates
    start = int(np.argmin(ring.sum(axis=1)))
    return np.roll(ring, -start, axis=0)


def _edge_line(along: np.ndarray, across: np.ndarray, rng: np.random.Generator) -> tuple[float, float, float]:
    """RANSAC fit across = a * along + b. Returns a, b and the share of points on the line."""
    best, best_n = (0.0, float(np.median(across))), -1
    for _ in range(300):
        i, j = rng.integers(0, len(along), 2)
        if along[i] == along[j]:
            continue
        a = (across[j] - across[i]) / (along[j] - along[i])
        b = across[i] - a * along[i]
        n = int((np.abs(a * along + b - across) < RANSAC_TOL).sum())
        if n > best_n:
            best, best_n = (float(a), float(b)), n
    a, b = best
    keep = np.abs(a * along + b - across) < RANSAC_TOL
    if keep.sum() >= 2:
        a, b = np.polyfit(along[keep], across[keep], 1)
    return float(a), float(b), float(keep.mean())


def _intersect(h: tuple[float, float], v: tuple[float, float]) -> tuple[float, float]:
    """h: y = a x + b; v: x = c y + d."""
    a, b = h
    c, d = v
    y = (a * d + b) / (1 - a * c)
    return c * y + d, y


def _fit_quad(component: np.ndarray) -> tuple[np.ndarray, float] | None:
    """Corners from one robust line per edge of a boolean mask, and the worst share of edge points on its line."""
    ys, xs = np.nonzero(component)
    if len(xs) == 0:
        return None
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    dx, dy = max(1, round(0.1 * (x1 - x0))), max(1, round(0.1 * (y1 - y0)))
    columns = np.arange(x0 + dx, x1 - dx + 1, 2)
    rows = np.arange(y0 + dy, y1 - dy + 1, 2)
    if len(columns) < 10 or len(rows) < 10:
        return None
    rng = np.random.default_rng(0)
    h, w = component.shape
    has_col, has_row = component[:, columns].any(axis=0), component[rows, :].any(axis=1)
    columns, rows = columns[has_col], rows[has_row]
    top = component[:, columns].argmax(axis=0).astype(float)
    bottom = h - 1 - component[::-1, :][:, columns].argmax(axis=0).astype(float)
    left = component[rows, :].argmax(axis=1).astype(float)
    right = w - 1 - component[:, ::-1][rows, :].argmax(axis=1).astype(float)
    at, bt, st = _edge_line(columns.astype(float), top, rng)
    ab, bb, sb = _edge_line(columns.astype(float), bottom, rng)
    al, bl, sl = _edge_line(rows.astype(float), left, rng)
    ar, br, sr = _edge_line(rows.astype(float), right, rng)
    corners = [_intersect((at, bt), (al, bl)), _intersect((at, bt), (ar, br)), _intersect((ab, bb), (ar, br)), _intersect((ab, bb), (al, bl))]
    return np.array(corners, dtype=np.float32), min(st, sb, sl, sr)


def _side_lengths(c: np.ndarray) -> tuple[float, float]:
    width = (np.linalg.norm(c[1] - c[0]) + np.linalg.norm(c[2] - c[3])) / 2
    height = (np.linalg.norm(c[3] - c[0]) + np.linalg.norm(c[2] - c[1])) / 2
    return float(width), float(height)


def find_sheet(rgb: np.ndarray) -> SheetQuad:
    """Detect the sheet; if the proportions or corners look wrong, retry with stricter paper matching (bright patterns touching an edge)."""
    first = _find_sheet(rgb, 0)
    if not {"ODD_ASPECT", "SKEWED_CORNER"} & set(first.flags):
        return first
    for level in range(1, len(STRICT_LEVELS)):
        quad = _find_sheet(rgb, level)
        if not {"ODD_ASPECT", "SKEWED_CORNER", "NO_SHEET_FOUND"} & set(quad.flags) and quad.area_frac > 0.25:
            quad.flags.append("STRICT_RETRY")
            return quad
    return first


def _find_sheet(rgb: np.ndarray, level: int) -> SheetQuad:
    """One detection attempt. If nothing plausible is found the whole image is returned with the flag NO_SHEET_FOUND."""
    h, w = rgb.shape[:2]
    scale = WORK_SIDE / max(h, w)
    small = cv2.resize(rgb, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
    sh, sw = small.shape[:2]
    mask = paper_mask(small, level)
    flags: list[str] = []
    n, comp, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=4)
    fit = None
    if n > 1:
        fit = _fit_quad(comp == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA])))
    if fit is None:
        full = np.array([[0, 0], [w, 0], [w, h], [0, h]], dtype=np.float32)
        return SheetQuad(full, 1.0, 0.0, max(w, h) / min(w, h), float(w), float(h), ["NO_SHEET_FOUND"])
    quad, support = fit
    if support < 0.6:
        flags.append("WEAK_EDGE")
    quad = order_corners(quad)
    area = cv2.contourArea(quad)
    poly = np.zeros((sh, sw), np.uint8)
    cv2.fillConvexPoly(poly, quad.astype(np.int32), 255)
    fill = float(((poly > 0) & (mask > 0)).sum()) / max(1, int((poly > 0).sum()))
    wd, ht = _side_lengths(quad)
    aspect = max(wd, ht) / max(1.0, min(wd, ht))
    if (quad[:, 0] < 0).any() or (quad[:, 0] > sw - 1).any() or (quad[:, 1] < 0).any() or (quad[:, 1] > sh - 1).any():
        flags.append("CORNER_OUTSIDE_PHOTO")
    if area / (sh * sw) > 0.97:
        flags.append("FILLS_PHOTO")
    if area / (sh * sw) < 0.25:
        flags.append("SMALL_SHEET")
    if fill < 0.85:
        flags.append("LOW_FILL")
    if not 1.28 <= aspect <= 1.55:  # also catches a sheet cut short by a shadow over one whole edge
        flags.append("ODD_ASPECT")
    for i in range(4):
        a, b, c = quad[i - 1], quad[i], quad[(i + 1) % 4]
        cos = float(np.dot(a - b, c - b) / (np.linalg.norm(a - b) * np.linalg.norm(c - b) + 1e-9))
        if abs(cos) > 0.17:  # more than 10 degrees away from a right angle
            flags.append("SKEWED_CORNER")
            break
    return SheetQuad(quad / scale, float(area / (sh * sw)), fill, float(aspect), wd / scale, ht / scale, flags)


def warp_sheet(rgb: np.ndarray, quad: SheetQuad, long_side: int, pad_frac: float = 0.004) -> tuple[np.ndarray, float]:
    """Flatten the sheet to a fronto-parallel image with the given long side. Returns the image and the resize factor (>1 = enlarged)."""
    c = quad.corners
    centre = c.mean(axis=0)
    src = (centre + (c - centre) * (1 + 2 * pad_frac)).astype(np.float32)  # keep a hair outside the edge rather than cut a trace
    factor = long_side / max(quad.width_px, quad.height_px)
    out_w, out_h = round(quad.width_px * factor), round(quad.height_px * factor)
    dst = np.array([[0, 0], [out_w - 1, 0], [out_w - 1, out_h - 1], [0, out_h - 1]], dtype=np.float32)
    interp = cv2.INTER_AREA if factor < 1 else cv2.INTER_CUBIC
    return cv2.warpPerspective(rgb, cv2.getPerspectiveTransform(src, dst), (out_w, out_h), flags=interp, borderMode=cv2.BORDER_REPLICATE), float(factor)


def upright(rgb: np.ndarray) -> tuple[np.ndarray, list[str]]:
    """Landscape, with the printed header at the top: portrait photos are turned; the upside-down test is left to OCR by the caller."""
    flags: list[str] = []
    if rgb.shape[0] > rgb.shape[1]:
        rgb = np.rot90(rgb, -1).copy()
        flags.append("ROTATED_90")
    return rgb, flags
