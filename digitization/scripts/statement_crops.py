"""Cut only the machine's printed interpretation statements out of each sheet's header, for transcription into diagnosis labels.

The crop is the union of the OCR lines made of ECG-interpretation vocabulary (header.STATEMENT_WORDS) that carry no identifier pattern;
any OCR line inside it that looks like a name/ID/date/time line is blacked out as a second guard. Crops stay in private/. Waits while
free memory is low, so it can run next to the Open-ECG-Digitizer job.

  python scripts/statement_crops.py [--only BDECG-0001 ...]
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
import psutil
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
SHEETS = Path(os.environ.get("BDECG_SHEETS_DIR", ROOT / "private" / "sheets"))  # cropped sheet images (not distributed)
sys.path.insert(0, str(ROOT / "src"))

from ecgdig.header import STATEMENT_WORDS  # noqa: E402
from ecgdig.ocr import read_header  # noqa: E402
from ecgdig.phi import AGE, DATE, LONG_NUMBER, SEX, TIME, classify_line  # noqa: E402

MEASURE = re.compile(r"\bms\b|bpm|interval|duration|axes|QT\s*/|rate|RV5|SV1|mm/mV|Hz", re.I)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "private" / "statement_crops"))
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--per-sheet", type=int, default=8)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    ids = list(csv.DictReader(open(ROOT / "private" / "id_map.csv", encoding="utf-8")))
    log = open(out / "crops.log", "a", encoding="utf-8")
    for r in ids:
        rid = r["id"]
        if args.only and rid not in args.only:
            continue
        dest = out / f"{rid}.png"
        if dest.exists():
            continue
        while psutil.virtual_memory().available < 1200 * 10**6:
            time.sleep(15)
        src = SHEETS / r["cropped_file"] if "cropped_file" in r else None
        if src is None or not src.exists():
            stem = Path(r["original_file"]).stem
            cands = [SHEETS / f"old_{stem}.jpg", SHEETS / f"{stem}.jpg"]
            src = cands[0] if (r["batch"] == "old" and cands[0].exists()) else cands[1]
        rgb = np.asarray(Image.open(src).convert("RGB"))
        h, w = rgb.shape[:2]
        reading = read_header(rgb, 0.30)
        keep = [ln for ln in reading.lines if STATEMENT_WORDS.search(ln.text) and not MEASURE.search(ln.text)
                and not classify_line(ln, reading.anchor_x) and not DATE.search(ln.text) and not TIME.search(ln.text)
                and not AGE.search(ln.text) and not SEX.match(ln.text) and len(ln.text.strip()) > 3]
        if not keep:
            print(f"{rid} NONE", file=log, flush=True)
            continue
        pad = int(0.008 * h)
        x1, y1 = max(0, min(l.x1 for l in keep) - pad), max(0, min(l.y1 for l in keep) - pad)
        x2, y2 = min(w, max(l.x2 for l in keep) + 4 * pad), min(h, max(l.y2 for l in keep) + pad)
        crop = Image.fromarray(rgb[y1:y2, x1:x2].copy())
        d = ImageDraw.Draw(crop)
        hidden = 0
        for ln in reading.lines:
            if ln in keep:
                continue
            t = ln.text
            if classify_line(ln, reading.anchor_x) or DATE.search(t) or TIME.search(t) or LONG_NUMBER.search(t) or AGE.search(t) or not STATEMENT_WORDS.search(t):
                a, b, c, e = ln.x1 - x1 - 4, ln.y1 - y1 - 4, ln.x2 - x1 + 4, ln.y2 - y1 + 4
                if c > 0 and e > 0 and a < crop.width and b < crop.height and not MEASURE.search(t):
                    d.rectangle((a, b, c, e), fill=(0, 0, 0))
                    hidden += 1
        crop.thumbnail((1100, 500))
        crop.save(dest)
        print(f"{time.strftime('%H:%M:%S')} {rid} ok lines={len(keep)} hidden={hidden}", file=log, flush=True)
        del rgb
    crops = sorted(out.glob("BDECG-*.png"))
    for k in range(0, len(crops), args.per_sheet):
        group = [Image.open(p) for p in crops[k : k + args.per_sheet]]
        cw = max(i.width for i in group)
        sheet = Image.new("RGB", (cw, sum(i.height + 24 for i in group)), "white")
        dr, y = ImageDraw.Draw(sheet), 0
        for p, im in zip(crops[k : k + args.per_sheet], group):
            dr.rectangle([0, y, cw, y + 22], fill=(255, 255, 160))
            dr.text((6, y + 5), p.stem, fill="black")
            sheet.paste(im, (0, y + 24))
            y += im.height + 24
        sheet.save(out / f"contact_{k // args.per_sheet + 1:02d}.png")
    print("done", file=log, flush=True)


if __name__ == "__main__":
    main()
