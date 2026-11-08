"""Anonymize the flattened sheets (output of crop_sheets.py): everything above the traces and right of them is blacked out, no metadata.

Works incrementally: a sheet that already has an id keeps it, new sheets get the next numbers, sheets already done are skipped, so new photos can
be added at any time. Digitization reads the private crops, not these images, so the blackout may be generous: a peak lost here is not lost
from the signal. Writes
  data/redacted/BDECG-0001.jpg ...  redacted sheet
  data/metadata.csv                 id, batch, layout, age, sex, device measurements, statements, flags; groups as salted hashes only
  private/id_map.csv                id -> original file, batch, capture time (KEEP OFFLINE, never share)
Fields are read by OCR and stay marked unverified until a human checked a sample. Run:
  python scripts/anonymize_batch.py --crops "../../ECG CROPPED" --raw "../../ECG PICS=old" "../../size need to be cropped=new" [--limit 5]
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from ecgdig.header import read_fields, statements  # noqa: E402
from ecgdig.imageio import read_rgb  # noqa: E402
from ecgdig.layout import read_layout, trace_mask  # noqa: E402
from ecgdig.ocr import _engine  # noqa: E402
from ecgdig.phi import AGE, DATE, SEX, TIME, Line, classify_line  # noqa: E402

DEFAULT_BAND = 0.33  # when no pulse was found: GE traces start near 0.32 of the sheet height, SE-12 earlier, so review is required
MIN_REVIEW_BAND, MAX_BAND = 0.25, 0.45  # no header reaches below this, and less than this leaves a header visible
META = ["id", "batch", "layout", "layout_unsure", "patient_group", "duplicate_of", "age_years", "sex", "heart_rate", "pr_ms", "qrs_ms", "qt_ms", "qtc_ms",
        "statements", "band_bottom_frac", "right_edge_frac", "n_residual_text", "fields_verified", "flags"]


def capture_time(path: Path) -> str:
    try:
        with Image.open(path) as im:
            return str(im.getexif().get_ifd(0x8769).get(36867, ""))
    except Exception:  # noqa: BLE001 - only used for the private map
        return ""


def group_key(salt: str, text: str) -> str:
    norm = re.sub(r"[^a-z0-9]", "", text.lower())
    return hashlib.sha256((salt + norm).encode()).hexdigest()[:12] if norm else ""


def ocr_tiles(rgb: np.ndarray, y0: int, y1: int, n: int = 3) -> list[Line]:
    """OCR of a band in overlapping pieces, because the engine shrinks wide images and small print is lost. Boxes in sheet coordinates."""
    if y1 <= y0:
        return []
    w = rgb.shape[1]
    lines: list[Line] = []
    width = int(1.5 * w / (n + 0.5)) if n > 1 else w
    step = (w - width) // max(1, n - 1) if n > 1 else 0
    seen: set[tuple[str, int]] = set()
    for k in range(n):
        x0 = k * step
        result, _ = _engine()(rgb[y0:y1, x0 : x0 + width])
        for box, text, conf in result or []:
            xs, ys = [p[0] for p in box], [p[1] for p in box]
            key = (str(text), round((min(ys) + y0) / 12))
            if key in seen:
                continue
            seen.add(key)
            lines.append(Line(str(text), int(min(xs)) + x0, int(min(ys)) + y0, int(max(xs)) + x0, int(max(ys)) + y0, float(conf)))
    return lines


def right_edge(mask: np.ndarray, y0: int, px_mm: float) -> int:
    """Column after the end of the traces, from where the ink below the band stops being continuous."""
    h, w = mask.shape
    columns = mask[y0 : int(0.93 * h)].any(axis=0)
    win = max(3, round(5 * px_mm))
    share = np.convolve(columns.astype(float), np.ones(win) / win, mode="same")
    filled = np.nonzero(share > 0.5)[0]
    return int(min(w, filled.max() + round(3 * px_mm))) if len(filled) else w


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--crops", required=True)
    ap.add_argument("--raw", nargs="+", required=True, help="Original folders as PATH=BATCH, oldest first (keeps the ids stable)")
    ap.add_argument("--out", default=str(ROOT / "data"))
    ap.add_argument("--private", default=str(ROOT / "private"))
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    out, private = Path(args.out), Path(args.private)
    (out / "redacted").mkdir(parents=True, exist_ok=True)
    private.mkdir(parents=True, exist_ok=True)
    salt_file = private / "salt.txt"
    if not salt_file.exists():
        salt_file.write_text(hashlib.sha256(np.random.default_rng().bytes(32)).hexdigest(), encoding="utf-8")
    salt = salt_file.read_text(encoding="utf-8").strip()

    map_path = private / "id_map.csv"
    id_map: list[dict] = []
    if map_path.exists():
        with map_path.open(newline="", encoding="utf-8") as fh:
            id_map = list(csv.DictReader(fh))
    # (batch, file name) identifies a photo: two batches contain different photos under one name
    known = {(r.get("batch") or "old", r["original_file"]): r for r in id_map}
    crops = {p.stem: p for p in Path(args.crops).glob("*.jpg")}
    next_no = 1 + max((int(r["id"].split("-")[1]) for r in id_map), default=0)
    work: list[tuple[dict, Path]] = []
    newer_names = {q.stem for spec in args.raw[1:] for q in Path(spec.rsplit("=", 1)[0]).iterdir()}
    for spec in args.raw:
        folder, batch = spec.rsplit("=", 1)
        for src in sorted(Path(folder).iterdir()):
            stem = src.stem
            # a name in two batches means two different photos: the older batch's crop carries the prefix
            crop = crops.get(f"{batch}_{stem}") or crops.get(stem)
            if batch == "old" and f"old_{stem}" not in crops and stem in newer_names:
                crop = None
            if crop is None:
                continue
            row = known.get((batch, src.name))
            if row is None:
                row = {"id": f"BDECG-{next_no:04d}", "original_file": src.name, "batch": batch, "capture_time": capture_time(src)}
                next_no += 1
                id_map.append(row)
                known[(batch, src.name)] = row
            row["batch"] = batch
            work.append((row, crop))
    with map_path.open("w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=["id", "original_file", "batch", "capture_time"])
        wr.writeheader()
        wr.writerows(id_map)
    print(f"{len(work)} sheets have ids; id map updated", flush=True)

    meta_path = out / "metadata.csv"
    meta: dict[str, dict] = {}
    if meta_path.exists():
        with meta_path.open(newline="", encoding="utf-8") as fh:
            meta = {r["id"]: r for r in csv.DictReader(fh) if "batch" in r and r.get("batch")}
    patient_groups: dict[str, str] = {}
    keys_path = private / "group_keys.csv"  # salted hashes only, so the groups stay stable when new sheets arrive
    sheet_keys: dict[str, str] = {}
    if keys_path.exists():
        with keys_path.open(newline="", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                if r["kind"] == "patient":
                    patient_groups[r["key"]] = r["value"]
                else:
                    sheet_keys[r["key"]] = r["value"]
    work.sort(key=lambda it: it[0]["id"])
    done = 0
    for row, crop in work:
        rid = row["id"]
        if rid in meta and (out / "redacted" / f"{rid}.jpg").exists():
            continue
        if args.limit and done >= args.limit:
            break
        done += 1
        rgb = read_rgb(crop)
        h, w = rgb.shape[:2]
        layout = read_layout(rgb, ocr=False)
        flags: list[str] = []
        first = min((p.y_top for p in layout.pulses), default=None)
        if first is None or first < 0.12 * h or first > MAX_BAND * h:
            # no usable pulse (some GE sheets print one only on the rhythm row): the rows found in the ink decide, within safe limits
            row0 = layout.row_fit[0] - round(12 * layout.px_per_mm_y) if layout.row_fit else int(DEFAULT_BAND * h)
            bottom = int(np.clip(row0, MIN_REVIEW_BAND * h, MAX_BAND * h))
            flags.append("BAND_DEFAULT_REVIEW")
        else:
            bottom = max(0, first - round(1.0 * layout.px_per_mm_y))
        edge = right_edge(trace_mask(rgb), bottom, layout.px_per_mm_x)
        header = ocr_tiles(rgb, 0, bottom)
        fields = read_fields(header)
        red = rgb.copy()
        red[:bottom] = 0
        red[:, edge:] = 0
        # verification: read the remaining sheet; lead labels and the footer are expected, anything identifying is not
        rest, _ = _engine()(red)
        rest_lines = [Line(str(t), 0, 0, 0, 0, float(c)) for _b, t, c in rest or []]
        residual = [ln for ln in rest_lines if classify_line(ln, None)]
        if residual:
            flags.append("RESIDUAL_TEXT_REVIEW")
        id_text = " ".join(ln.text for ln in header if re.search(r"\d{6,}", ln.text.replace(" ", "")))
        pkey = group_key(salt, id_text)
        stamp = " ".join(ln.text for ln in header if DATE.search(ln.text) or TIME.search(ln.text))
        skey = group_key(salt, stamp)
        pgroup = patient_groups.setdefault(pkey, f"P{len(patient_groups) + 1:03d}") if pkey else ""
        dup_of = sheet_keys.setdefault(skey, rid) if skey else ""
        if fields["no_signal"]:
            flags.append("NO_SIGNAL")
        if not header:
            flags.append("NO_HEADER_TEXT")
        Image.fromarray(red).save(out / "redacted" / f"{rid}.jpg", format="JPEG", quality=95, subsampling=0)
        meta[rid] = {"id": rid, "batch": row["batch"], "layout": layout.layout, "layout_unsure": int(layout.layout_unsure), "patient_group": pgroup,
                     "duplicate_of": dup_of if dup_of != rid else "", "age_years": fields["age_years"], "sex": fields["sex"], "heart_rate": fields["heart_rate"],
                     "pr_ms": fields["pr_ms"], "qrs_ms": fields["qrs_ms"], "qt_ms": fields["qt_ms"], "qtc_ms": fields["qtc_ms"],
                     "statements": statements(header, None), "band_bottom_frac": round(bottom / h, 3), "right_edge_frac": round(edge / w, 3),
                     "n_residual_text": len(residual), "fields_verified": "no", "flags": ";".join(flags)}
        with meta_path.open("w", newline="", encoding="utf-8") as fh:
            wr = csv.DictWriter(fh, fieldnames=META)
            wr.writeheader()
            wr.writerows(meta[k] for k in sorted(meta))
        with keys_path.open("w", newline="", encoding="utf-8") as fh:
            wr = csv.DictWriter(fh, fieldnames=["kind", "key", "value"])
            wr.writeheader()
            wr.writerows({"kind": "patient", "key": k, "value": v} for k, v in patient_groups.items())
            wr.writerows({"kind": "sheet", "key": k, "value": v} for k, v in sheet_keys.items())
        print(f"{rid} {layout.layout} band={bottom / h:.2f} edge={edge / w:.2f} flags={';'.join(flags) or '-'}", flush=True)
    print(f"done: {len(meta)} sheets -> {out}", flush=True)


if __name__ == "__main__":
    main()
