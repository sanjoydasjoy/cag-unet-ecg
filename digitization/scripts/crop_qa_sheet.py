"""QA of the sheet detector: tiny thumbnails of photos with the detected outline (green) and paper mask (blue tint); text stays unreadable.

  python scripts/crop_qa_sheet.py --src "../../size need to be cropped" --out private/crop_qa [--start 0 --count 48] [--files a.HEIC b.HEIC]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from ecgdig.crop import WORK_SIDE, find_sheet, paper_mask  # noqa: E402
from ecgdig.imageio import read_rgb  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--count", type=int, default=48)
    ap.add_argument("--files", nargs="*", default=None)
    ap.add_argument("--name", default="")
    args = ap.parse_args()
    files = sorted(p for p in Path(args.src).iterdir() if p.is_file() and p.suffix.lower() in (".heic", ".jpg", ".png"))
    files = [p for p in files if p.name in set(args.files)] if args.files else files[args.start : args.start + args.count]
    tile_w, tile_h, cols = 200, 165, 8
    rows = (len(files) + cols - 1) // cols
    sheet = np.full((rows * tile_h, cols * tile_w, 3), 255, np.uint8)
    for i, p in enumerate(files):
        rgb = read_rgb(p)
        quad = find_sheet(rgb)
        s = WORK_SIDE / max(rgb.shape[:2])
        small = cv2.resize(rgb, (round(rgb.shape[1] * s), round(rgb.shape[0] * s)), interpolation=cv2.INTER_AREA)
        tint = small.copy()
        tint[paper_mask(small) > 0, 2] = 255
        vis = cv2.addWeighted(small, 0.6, tint, 0.4, 0)
        cv2.polylines(vis, [(quad.corners * s).astype(np.int32)], True, (0, 255, 0), 6)
        t = 190 / vis.shape[1]
        vis = cv2.resize(vis, (190, round(vis.shape[0] * t)), interpolation=cv2.INTER_AREA)
        y, x = (i // cols) * tile_h + 2, (i % cols) * tile_w + 5
        sheet[y : y + min(vis.shape[0], tile_h - 2), x : x + 190] = vis[: tile_h - 2]
        label = str(args.start + i) + ("!" if quad.flags else "")
        cv2.putText(sheet, label, (x + 2, y + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 0, 0), 1)
    out = Path(args.out) / f"outline_{args.name or args.start}.jpg"
    cv2.imwrite(str(out), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 80])
    print(out)


if __name__ == "__main__":
    main()
