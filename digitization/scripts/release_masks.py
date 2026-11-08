"""Masks for the public release, on top of the header blackout: data/redacted -> data/release_images.

EDAN SE-12 footer: the printed line '0.67~75Hz AC50 25mm/s 10mm/mV 1*10.0s SE-12 V2.21 Glasgow V28.6.7 <clinic name>'
and a stamp below it. The line sits level with the dark grey block at the bottom-left of the sheet; the right part of the
line (from 'Glasgow' on, which ends with the clinic name) and the stamp area below it are blacked out. OCR could not read
this small print on the grid, so the mask is placed by geometry and every footer is checked by eye on contact sheets.

Extra boxes for single sheets (found in the visual review) come from private/release_review.csv, column 'mask':
'x0,y0,x1,y1' as fractions of width / height, several separated by ';'.

  python scripts/release_masks.py [--only BDECG-0336 ...]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
# EDAN SE-12 sheets that the layout detector called 3x4+1 (found in the visual review): they get the footer mask too
SE12_MISLABELLED = {"BDECG-0247", "BDECG-0251", "BDECG-0252", "BDECG-0254"}
SRC, DST = ROOT / "data" / "redacted", ROOT / "data" / "release_images"


def footer_box(rgb: np.ndarray) -> tuple[int, int, int, int] | None:
    """Box over the right part of the SE-12 footer line (from about 'V28.6.7' on, which ends with the clinic name).

    The line is the row band in the bottom 20 % where the left half of the sheet (always '0.67~75Hz AC50 25mm/s 10mm/mV
    1*10.0s SE-12 V2.21') has the densest dark, unsaturated ink. Rows where ink covers more than a quarter of the width are
    background below the paper and are ignored. The clinic name starts at about 0.56-0.60 of the width on every sheet seen."""
    h, w = rgb.shape[:2]
    y0 = int(0.80 * h)
    sub = rgb[y0:, int(0.10 * w) : int(0.45 * w)].astype(int)
    ink = ((sub.mean(2) < 110) & (sub.max(2) - sub.min(2) < 60)).sum(1).astype(float)
    ink[ink > 0.25 * sub.shape[1]] = 0
    k = max(3, int(0.012 * h))
    dens = np.convolve(ink, np.ones(k) / k, "same")
    if dens.max() < 0.02 * sub.shape[1]:
        return None
    # the footer is the LOWEST printed text line: of the row bands with at least half the peak density, take the lowest one
    # (the densest band was sometimes the V5/V6 trace, which then got masked; 18 of 179 sheets in the first release build)
    from scipy.signal import find_peaks

    peaks, _ = find_peaks(dens, height=0.5 * dens.max(), distance=max(3, int(0.015 * h)))
    centre = y0 + int(peaks.max() if len(peaks) else np.argmax(dens))
    half = int(0.024 * h)
    return int(0.53 * w), max(0, centre - half), w, h  # down to the sheet bottom: only the paper brand and background lie below


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=None)
    args = ap.parse_args()
    DST.mkdir(parents=True, exist_ok=True)
    meta = pd.read_csv(ROOT / "data" / "metadata.csv", keep_default_na=False)
    rev_path = ROOT / "private" / "release_review.csv"
    rev = pd.read_csv(rev_path, keep_default_na=False) if rev_path.exists() else pd.DataFrame(columns=["id", "status", "note"])
    extra = dict(zip(rev["id"], rev["mask"])) if "mask" in rev else {}
    log = []
    for rid, layout in zip(meta["id"], meta["layout"]):
        if args.only and rid not in args.only:
            continue
        im = Image.open(SRC / f"{rid}.jpg").convert("RGB")
        rgb = np.asarray(im)
        h, w = rgb.shape[:2]
        draw = ImageDraw.Draw(im)
        note = ""
        if layout == "12x1" or rid in SE12_MISLABELLED:
            box = footer_box(rgb)
            if box is None:
                # fallback: black out the whole bottom strip where the footer is printed
                box = (0, int(0.93 * h), w, h)
                note = "footer block not found: bottom strip masked"
            draw.rectangle(box, fill=(0, 0, 0))
        for spec in [s for s in str(extra.get(rid, "")).split(";") if s.strip()]:
            a, b, c, d = (float(v) for v in spec.split(","))
            draw.rectangle((int(a * w), int(b * h), int(c * w), int(d * h)), fill=(0, 0, 0))
        im.save(DST / f"{rid}.jpg", quality=92)
        log.append({"id": rid, "layout": layout, "note": note})
    pd.DataFrame(log).to_csv(ROOT / "private" / "release_masks_log.csv", index=False)
    print(f"masked {len(log)}; footer fallback {sum(1 for r in log if r['note'])}")


if __name__ == "__main__":
    main()
