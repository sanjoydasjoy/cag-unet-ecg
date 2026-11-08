"""QA of finished crops: tiny thumbnails with the top quarter blurred, so nothing on the sheet is readable.

  python scripts/crop_result_sheet.py --dir "../../ECG CROPPED" --out private/crop_qa [--start 0 --count 96] [--files a.jpg b.jpg] [--name x]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--count", type=int, default=96)
    ap.add_argument("--files", nargs="*", default=None)
    ap.add_argument("--name", default="")
    args = ap.parse_args()
    files = sorted(Path(args.dir).glob("*.jpg"))
    files = [p for p in files if p.stem in set(args.files)] if args.files else files[args.start : args.start + args.count]
    tw, th, cols = 160, 125, 10
    rows = (len(files) + cols - 1) // cols
    sheet = np.full((rows * th, cols * tw, 3), 255, np.uint8)
    for i, p in enumerate(files):
        im = cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_REDUCED_COLOR_4)
        t = 152 / im.shape[1]
        im = cv2.resize(im, (152, round(im.shape[0] * t)), interpolation=cv2.INTER_AREA)
        band = im.shape[0] // 4
        im[:band] = cv2.GaussianBlur(im[:band], (0, 0), 2.5)
        y, x = (i // cols) * th + 2, (i % cols) * tw + 4
        sheet[y : y + min(im.shape[0], th - 16), x : x + 152] = im[: th - 16]
        cv2.putText(sheet, p.stem.replace("IMG_", ""), (x, (i // cols) * th + th - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (200, 0, 0), 1)
    out = Path(args.out) / f"crops_{args.name or args.start}.jpg"
    cv2.imwrite(str(out), sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])
    print(out, len(files))


if __name__ == "__main__":
    main()
