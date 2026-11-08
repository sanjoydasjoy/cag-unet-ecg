"""Contact sheets of the REDACTED header areas for human review (flagged sheets first).

  python scripts/make_qa_sheets.py [--out data/qa_sheets] [--per-sheet 24]
Open the JPEGs and confirm that every black band hides all text; flagged sheets come first.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default=str(ROOT / "data"))
    ap.add_argument("--out", default=str(ROOT / "data" / "qa_sheets"))
    ap.add_argument("--per-sheet", type=int, default=24)
    ap.add_argument("--cols", type=int, default=2)
    ap.add_argument("--width", type=int, default=1000)
    args = ap.parse_args()
    data, out = Path(args.data), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader((data / "metadata.csv").open(encoding="utf-8")))
    rows.sort(key=lambda r: (not r["flags"], r["id"]))  # flagged first
    for s in range(0, len(rows), args.per_sheet):
        chunk = rows[s:s + args.per_sheet]
        tiles = []
        for r in chunk:
            t = Image.open(data / "qa" / f"header_{r['id'][-4:]}.jpg")
            t = t.resize((args.width, int(t.size[1] * args.width / t.size[0])))
            ImageDraw.Draw(t).text((4, 2), f"{r['id']} {r['flags']}", fill=(255, 0, 0))
            tiles.append(t)
        hh = max(t.size[1] for t in tiles)
        nrows = (len(tiles) + args.cols - 1) // args.cols
        sheet = Image.new("RGB", (args.cols * args.width, nrows * (hh + 4)), "white")
        for k, t in enumerate(tiles):
            sheet.paste(t, ((k % args.cols) * args.width, (k // args.cols) * (hh + 4)))
        sheet.save(out / f"qa_{s // args.per_sheet:02d}.jpg", quality=82)
    print(f"{len(rows)} sheets -> {out}")


if __name__ == "__main__":
    main()
