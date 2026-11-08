"""Census of the flattened sheets: scale, pulses and layout per sheet, no OCR by default. No text from the sheet is stored.

  python scripts/census_sheets.py --dir "../../ECG CROPPED" --out data/census.csv [--ocr]
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ecgdig.imageio import read_rgb  # noqa: E402
from ecgdig.layout import read_layout  # noqa: E402

COLUMNS = ["file", "w", "h", "px_mm_x", "px_mm_y", "grid_ok", "n_pulses", "pulse_w_mm", "pulse_h_mm", "layout", "device", "speed", "gain", "filter", "first_pulse_frac", "row_share", "ink_share", "unsure", "rows"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ocr", action="store_true")
    args = ap.parse_args()
    files = sorted(Path(args.dir).glob("*.jpg"))
    with open(args.out, "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=COLUMNS)
        wr.writeheader()
        for i, f in enumerate(files, 1):
            rgb = read_rgb(f)
            L = read_layout(rgb, ocr=args.ocr)
            wr.writerow({"file": f.stem, "w": rgb.shape[1], "h": rgb.shape[0], "px_mm_x": round(L.px_per_mm_x, 2), "px_mm_y": round(L.px_per_mm_y, 2),
                         "grid_ok": int(L.grid_ok), "n_pulses": len(L.pulses), "pulse_w_mm": round(L.pulse_width_mm, 2), "pulse_h_mm": round(L.pulse_height_mm, 2),
                         "layout": L.layout, "device": L.device, "speed": L.speed_mm_s, "gain": L.gain_mm_mv, "filter": L.filter_text,
                         "first_pulse_frac": round(L.pulses[0].y_top / rgb.shape[0], 3) if L.pulses else "", "row_share": round(L.row_share, 3), "ink_share": round(L.ink_share, 4), "unsure": int(L.layout_unsure),
                         "rows": " ".join(str(round(r / rgb.shape[0], 3)) for r in L.row_fit)})
            fh.flush()
            if i % 25 == 0:
                print(i, "/", len(files), flush=True)
    print("done", len(files), flush=True)


if __name__ == "__main__":
    main()
