"""Cut only the printed measurement block (Vent. rate, PR, QRS, QT/QTc, axes) out of each GE sheet, for transcription.

The crop starts at the left edge of the measurement labels, so the name / ID / birth-date column to their left is not in
it; any OCR line inside the crop that looks like an identifier, date or time is blacked out as a second guard. Crops and
contact sheets stay in private/ (they come from the original photos).

  python scripts/measurement_crops.py            # all GE rows of private/transcription_GE.csv
"""

from __future__ import annotations

import argparse
import csv
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = Path(os.environ.get("BDECG_DATA_ROOT", ROOT / "private"))  # base of the relative image paths
sys.path.insert(0, str(ROOT / "src"))

from ecgdig.ocr import read_header  # noqa: E402
from ecgdig.phi import DATE, LONG_NUMBER, TIME, classify_line  # noqa: E402

LABEL = re.compile(r"ent\W*rate|interval|duration|[QO0]T\s*/\s*[QO0]T?c|\baxes\b|\bbpm\b", re.I)


MS_LINE = re.compile(r"\d{2,3}\W*ms\W*$", re.I)
# a line made only of these words and numbers of up to 3 digits is a measurement: it cannot hold a name, an ID or a dated year
MEASURE_WORDS = re.compile(r"ms|bpm|QTc?|QRSD?|Baz|Vent|rate|PR|interval|duration|axes|P-R-T|HR|RR|PP|[PQRST]\b", re.I)


def crop_box(lines, w: int, h: int, values_only: bool = False):
    pad = int(0.012 * h)
    labels = [] if values_only else [ln for ln in lines if LABEL.search(ln.text)]
    if labels:  # GE MAC 5500 style: 'Vent. rate', 'PR interval', ... with the values to their right
        x1 = min(ln.x1 for ln in labels)
        # labels of one block sit in one column; drop strays far to the right of it (e.g. 'interval' in a statement)
        labels = [ln for ln in labels if ln.x1 < x1 + 0.12 * w]
        y1, y2 = min(ln.y1 for ln in labels), max(ln.y2 for ln in labels)
        if not any(re.search(r"rate|bpm", ln.text, re.I) for ln in labels):
            y1 -= int(0.03 * h)  # the 'Vent. rate' line was not read: keep the line above the first label found
        # OCR often misses the QT/QTc and axes lines, so the crop always reaches well below the last label it found
        return max(0, x1 - pad), max(0, y1 - pad), min(w, x1 + int(0.24 * w)), min(h, max(y2 + pad, y1 + int(0.085 * h)))
    values = [ln for ln in lines if MS_LINE.search(ln.text) and ln.y1 < 0.3 * h]
    if not values:
        return None
    # second GE template: unit-ending values ('84ms', '392/441ms') with short labels about 0.13 of the width to their left
    x1, x2 = min(ln.x1 for ln in values), max(ln.x2 for ln in values)
    y1, y2 = min(ln.y1 for ln in values), max(ln.y2 for ln in values)
    return max(0, x1 - int(0.15 * w)), max(0, y1 - int(0.035 * h)), min(w, x2 + int(0.03 * w)), min(h, y2 + int((0.075 if values_only else 0.035) * h))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "private" / "measure_crops"))
    ap.add_argument("--per-sheet", type=int, default=10)
    ap.add_argument("--only", nargs="*", default=None, help="study ids to redo")
    ap.add_argument("--values-only", action="store_true", help="use the unit-ending value lines (second template), with room below for RR/PP")
    ap.add_argument("--no-guard", action="store_true", help="skip the second blackout (it hid QT values the OCR merged into one token)")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader(open(ROOT / "private" / "transcription_GE.csv", encoding="utf-8")))
    log = open(out / "crops.log", "a", encoding="utf-8")
    if args.only:
        rows = [r for r in rows if r['id'] in set(args.only)]
    for i, r in enumerate(rows, 1):
        dest = out / f"{r['id']}.png"
        if dest.exists() and not args.only:
            continue
        t0 = time.perf_counter()
        rgb = np.asarray(Image.open(DATA_ROOT / r["open_this_file"]).convert("RGB"))
        h, w = rgb.shape[:2]
        reading = read_header(rgb)
        box = crop_box(reading.lines, w, h, args.values_only)
        if box is None:
            msg = "NO_LABELS"
        else:
            x1, y1, x2, y2 = box
            crop = rgb[y1:y2, x1:x2].copy()
            hidden = 0
            for ln in ([] if args.no_guard else reading.lines):  # second guard: black out identifier-like text that falls inside the crop
                t = ln.text
                if re.fullmatch(r"[\d\s/:.,*-]{2,9}m\s*s\W*", t, re.I):
                    continue  # a value printed with its unit, e.g. '296/430 ms' read as '2961430:ms'
                rest = MEASURE_WORDS.sub("", t)
                if not (DATE.search(t) or TIME.search(t)) and not re.search(r"[A-Za-z]|\d{4,}", rest):
                    continue  # only measurement words and short numbers: leave it readable
                if classify_line(ln, reading.anchor_x) or DATE.search(t) or TIME.search(t) or LONG_NUMBER.search(t):
                    a, b = max(ln.x1, x1) - x1, max(ln.y1, y1) - y1
                    c, d = min(ln.x2, x2) - x1, min(ln.y2, y2) - y1
                    if c > a and d > b:
                        crop[max(0, b - 4) : d + 4, max(0, a - 4) : c + 4] = 0
                        hidden += 1
            img = Image.fromarray(crop)
            img.thumbnail((900, 400))
            img.save(dest)
            msg = f"ok hidden={hidden}"
        print(f"{time.strftime('%H:%M:%S')} {i}/{len(rows)} {r['id']} {msg} {time.perf_counter() - t0:.1f}s", file=log, flush=True)
        del rgb

    # contact sheets: several crops per image, each under its id
    crops = sorted(out.glob("BDECG-*.png"))
    for k in range(0, len(crops), args.per_sheet):
        group = crops[k : k + args.per_sheet]
        ims = [Image.open(p) for p in group]
        cw = max(im.width for im in ims)
        sheet = Image.new("RGB", (cw, sum(im.height + 26 for im in ims)), "white")
        draw, y = ImageDraw.Draw(sheet), 0
        for p, im in zip(group, ims):
            draw.rectangle([0, y, cw, y + 24], fill=(255, 255, 160))
            draw.text((6, y + 6), p.stem, fill="black")
            sheet.paste(im, (0, y + 26))
            y += im.height + 26
        sheet.save(out / f"contact_{k // args.per_sheet + 1:02d}.png")
    print("done", file=log, flush=True)


if __name__ == "__main__":
    main()
