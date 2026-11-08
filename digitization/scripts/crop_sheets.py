"""Crop and flatten phone photos of ECG sheets to the sheet itself, at one fixed long side. Originals are never changed.

Writes, for every photo, a metadata-free JPEG (no device, GPS or capture time) under the original file name, a report (crop_report.csv) and
quality flags. The sheets still show patient details: this script does not anonymize; run anonymize_batch.py on its output before anything
leaves this computer. Already finished photos are skipped, so an interrupted run can simply be started again. Run:
  python scripts/crop_sheets.py --src "../../size need to be cropped" --out "../../ECG CROPPED" [--limit 5]
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from ecgdig.crop import find_sheet, upright, warp_sheet  # noqa: E402
from ecgdig.imageio import read_rgb  # noqa: E402
from ecgdig.ocr import read_header  # noqa: E402

SOURCE_SUFFIXES = (".heic", ".jpg", ".jpeg", ".png")
LONG_SIDE = 3200  # about what the sheets measure in the 4032 x 3024 photos, so little or no enlargement
COLUMNS = ["file", "output", "orig_w", "orig_h", "out_w", "out_h", "resize_factor", "area_frac", "fill", "aspect", "flags"]


def text_score(rgb: np.ndarray) -> float:
    """How much readable text OCR finds in the top third of a downscaled sheet (only a count of characters is kept)."""
    small = cv2.resize(rgb, (1600, round(1600 * rgb.shape[0] / rgb.shape[1])), interpolation=cv2.INTER_AREA)
    reading = read_header(small, fraction=0.34)
    return float(sum(len(ln.text) for ln in reading.lines))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--long-side", type=int, default=LONG_SIDE)
    ap.add_argument("--no-orientation", action="store_true", help="Skip the OCR test for upside-down sheets")
    ap.add_argument("--prefix", default="", help="Added to the output name (different photos with one name in two batches)")
    ap.add_argument("--only", nargs="*", default=None, help="Only these source file names")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    report_path = out / "crop_report.csv"
    done: dict[str, dict] = {}
    if report_path.exists():
        with report_path.open(newline="", encoding="utf-8") as fh:
            done = {r["file"]: r for r in csv.DictReader(fh)}
    sources = sorted(p for p in Path(args.src).iterdir() if p.is_file() and p.suffix.lower() in SOURCE_SUFFIXES)
    if args.only:
        sources = [p for p in sources if p.name in set(args.only)]
    if args.limit:
        sources = sources[: args.limit]
    t0 = time.perf_counter()
    for i, src in enumerate(sources, start=1):
        key = args.prefix + src.name
        if key in done:
            continue
        rgb = read_rgb(src)
        h, w = rgb.shape[:2]
        quad = find_sheet(rgb)
        sheet, factor = warp_sheet(rgb, quad, args.long_side)
        sheet, turn = upright(sheet)
        flags = quad.flags + turn
        if not args.no_orientation:
            flipped = np.rot90(sheet, 2)
            up, down = text_score(sheet), text_score(flipped)
            if down > 1.5 * up + 20:
                sheet = flipped.copy()
                flags.append("TURNED_180")
            elif max(up, down) < 40:
                flags.append("ORIENTATION_UNSURE")
        name = args.prefix + src.stem + ".jpg"
        Image.fromarray(sheet).save(out / name, format="JPEG", quality=95, subsampling=0, optimize=True)  # no EXIF is passed on
        done[key] = {"file": key, "output": name, "orig_w": w, "orig_h": h, "out_w": sheet.shape[1], "out_h": sheet.shape[0],
                          "resize_factor": round(factor, 3), "area_frac": round(quad.area_frac, 3), "fill": round(quad.fill, 3),
                          "aspect": round(quad.aspect, 3), "flags": ";".join(flags)}
        with report_path.open("w", newline="", encoding="utf-8") as fh:
            wr = csv.DictWriter(fh, fieldnames=COLUMNS)
            wr.writeheader()
            wr.writerows(done.values())
        print(f"{i}/{len(sources)} {src.name} area={quad.area_frac:.2f} aspect={quad.aspect:.2f} fill={quad.fill:.2f} flags={';'.join(flags) or '-'} | {time.perf_counter() - t0:.0f}s", flush=True)
    print(f"done: {len(done)} sheets -> {out}", flush=True)


if __name__ == "__main__":
    main()
