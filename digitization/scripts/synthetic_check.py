"""Ground-truth test of the digitizer: render known PTB-XL signals as sheets in each layout, digitize them, compare with the truth.

The rendered sheets are cleaner than phone photos (flat, even light, no shadows or fading), so this is an upper bound on real accuracy: it shows what
the method loses by itself, above all where traces cross on 12x1 sheets. Real sheets are judged separately (rhythm strip, Einthoven, printed values).

  python scripts/synthetic_check.py --ptbxl "../../ptb-xl-.../" --n 20 --out data/synthetic_check.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import wfdb  # noqa: E402
from scipy.signal import resample_poly  # noqa: E402

from ecgdig.layout import read_layout  # noqa: E402
from ecgdig.trace import LAYOUTS, LEADS, digitize  # noqa: E402

PX_MM = 11.0
W, H = 3200, 2300


def paper(rng: np.random.Generator) -> np.ndarray:
    img = np.full((H, W, 3), (232, 232, 226), np.uint8)
    mm = PX_MM
    for k in range(int(W / mm) + 1):
        x = round(k * mm)
        cv2.line(img, (x, 0), (x, H), (235, 200, 200) if k % 5 else (225, 150, 150), 1 if k % 5 else 2)
    for k in range(int(H / mm) + 1):
        y = round(k * mm)
        cv2.line(img, (0, y), (W, y), (235, 200, 200) if k % 5 else (225, 150, 150), 1 if k % 5 else 2)
    return img


def draw_pulse(img: np.ndarray, x: int, base: int, width_mm: float) -> int:
    top, right = round(base - 10 * PX_MM), round(x + width_mm * PX_MM)
    pts = np.array([[x - 15, base], [x, base], [x, top], [right, top], [right, base], [right + 12, base]], np.int32)
    cv2.polylines(img, [pts], False, (40, 40, 40), 3, cv2.LINE_AA)
    return right


def draw_trace(img: np.ndarray, sig: np.ndarray, x0: int, base: int) -> None:
    t = np.arange(len(sig)) / 500.0
    xs = x0 + t * 25 * PX_MM
    ys = base - sig * 10 * PX_MM
    pts = np.stack([xs, ys], axis=1).round().astype(np.int32)
    cv2.polylines(img, [pts], False, (40, 40, 40), 3, cv2.LINE_AA)


def render_12x1(sig: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    img = paper(rng)
    # row spacing as measured on SE-12 sheets, in mm above V6: tight limb leads, wider V leads, varying per record
    above_v6 = np.array([140, 128, 120, 112, 103, 94, 82, 66, 50, 34, 17, 0], float) + rng.normal(0, 1.5, 12) * (np.arange(12, 0, -1) > 1)
    base_v6 = round(0.93 * H)
    for r, lead in enumerate(LEADS):
        base = round(base_v6 - above_v6[r] * PX_MM)
        right = draw_pulse(img, 90, base, 3.2)
        draw_trace(img, sig[:, r], right + 11, base)
    return img


def render_3x4(sig: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    img = paper(rng)
    rows = [round(y * H) for y in (0.32, 0.48, 0.64, 0.80)]
    for r, base in enumerate(rows):
        right = draw_pulse(img, 90, base, 5.0)
        if r == 3:
            draw_trace(img, sig[:, LEADS.index("II")], right + 11, base)
    for slot in LAYOUTS["3x4+1"]["slots"]:
        a, b = int(slot.start_s * 500), int(slot.end_s * 500)
        right = 90 + round(5.0 * PX_MM)
        draw_trace(img, sig[a:b, LEADS.index(slot.lead)], right + 11 + round(slot.start_s * 25 * PX_MM), rows[slot.row])
    return img


def finish(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    img = cv2.GaussianBlur(img, (0, 0), 0.8).astype(np.float32)
    img += rng.normal(0, 3, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ptbxl", required=True)
    ap.add_argument("--splits", default=str(ROOT.parent / "data" / "splits" / "clean_val.csv"))
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    rng = np.random.default_rng(0)
    records = pd.read_csv(args.splits).sample(args.n, random_state=0)
    rows = []
    for i, rec in enumerate(records.itertuples(), 1):
        sig, _ = wfdb.rdsamp(str(Path(args.ptbxl) / rec.filename_hr))
        sig = sig[:5000].astype(np.float32)
        for name, render, layout_expected in (("3x4+1", render_3x4, "3x4+1"), ("12x1", render_12x1, "12x1")):
            img = finish(render(sig, rng), rng)
            L = read_layout(img, ocr=False)
            D = digitize(img, L)
            for j, lead in enumerate(LEADS):
                est, true = D.signals[:, j], sig[:, j]
                good = np.isfinite(est)
                if good.sum() < 200:
                    rows.append({"ecg_id": rec.ecg_id, "layout": name, "detected": L.layout, "lead": lead, "rmse_mv": np.nan, "corr": np.nan, "covered": 0.0, "n_pulses": len(L.pulses)})
                    continue
                a = est[good] - np.median(est[good])
                b = true[good] - np.median(true[good])
                corr = float(np.corrcoef(a, b)[0, 1]) if a.std() > 1e-6 and b.std() > 1e-6 else np.nan
                # tracing error is judged after the best small time shift: a scale error of 1 % moves the last seconds by 100 ms
                best_c, best_r, best_lag = -2.0, np.nan, 0
                for lag in range(-75, 76, 3):  # +- 150 ms
                    s = np.roll(true, lag)[good]
                    s = s - np.median(s)
                    c = float(np.corrcoef(a, s)[0, 1]) if s.std() > 1e-6 and a.std() > 1e-6 else -2.0
                    if c > best_c:
                        best_c, best_r, best_lag = c, float(np.sqrt(np.mean((a - s) ** 2))), lag * 2
                rows.append({"ecg_id": rec.ecg_id, "layout": name, "detected": L.layout, "lead": lead, "rmse_mv": float(np.sqrt(np.mean((a - b) ** 2))), "corr": corr,
                             "aligned_rmse_mv": best_r, "aligned_corr": best_c, "lag_ms": best_lag, "covered": float(good.mean()), "n_pulses": len(L.pulses),
                             "px_mm_x": L.px_per_mm_x, "px_mm_y": L.px_per_mm_y, "row_rms": len(D.baselines)})
        print(f"{i}/{args.n}", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(args.out, index=False)
    print(df.groupby("layout")[["rmse_mv", "corr", "aligned_rmse_mv", "aligned_corr", "lag_ms", "covered", "px_mm_x", "px_mm_y"]].median().round(3).to_string())
    print(df.groupby(["layout", "lead"])["aligned_corr"].median().round(2).unstack(0).to_string())
    print("layout detected correctly:", df.drop_duplicates(["ecg_id", "layout"]).eval("layout == detected").groupby(df.drop_duplicates(["ecg_id", "layout"])["layout"]).mean().round(3).to_dict())
    group = df.assign(kind=np.where(df["lead"].str.startswith("V"), "V leads", "limb leads")).groupby(["layout", "kind"])
    print(group[["aligned_rmse_mv", "aligned_corr"]].median().round(3).to_string())


if __name__ == "__main__":
    main()
