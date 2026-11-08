"""Assemble the public release of the Bangladeshi paper-ECG cohort (for Kaggle) in release/bd-paper-ecg/.

Nothing private is copied: no original file names, no id_map, no salt, no transcription crops, no header text. Images are
included ONLY when private/release_review.csv marks them status = ok after a person
has looked at the whole redacted image for remaining identifiers (names, dates, IDs, signatures, clinic names, handwriting).
Images are re-encoded, which also drops any embedded metadata. Signals and metadata are included for every sheet; a sheet
with status = exclude is left out completely.

  python scripts/build_release.py            # writes release/bd-paper-ecg/ and prints what was left out
  python scripts/build_release.py --check    # only lists sheets still waiting for review
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "release" / "bd-paper-ecg"
LEADS = ("I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6")
NO_ANALYSIS = {"BDECG-0036", "BDECG-0039", "BDECG-0061", "BDECG-0062", "BDECG-0063"}


def review_table(ids: list[str]) -> pd.DataFrame:
    path = ROOT / "private" / "release_review.csv"
    if not path.exists():
        pd.DataFrame({"id": ids, "status": "", "note": ""}).to_csv(path, index=False)
    rev = pd.read_csv(path, keep_default_na=False)
    missing = sorted(set(ids) - set(rev["id"]))
    if missing:
        rev = pd.concat([rev, pd.DataFrame({"id": missing, "status": "", "note": ""})], ignore_index=True)
        rev.to_csv(path, index=False)
    return rev.set_index("id")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    meta = pd.read_csv(ROOT / "data" / "metadata.csv", keep_default_na=False)
    rev = review_table(meta["id"].tolist())
    pending = rev[~rev["status"].isin(["ok", "exclude"])].index.tolist()
    print(f"review: ok {int((rev.status == 'ok').sum())}, exclude {int((rev.status == 'exclude').sum())}, pending {len(pending)} of {len(rev)}")
    if args.check:
        return

    ids = pd.read_csv(ROOT / "private" / "id_map.csv")
    meta = meta.merge(ids[["id", "original_file", "batch"]], on=["id", "batch"], how="left")
    stems = {r: ("old_" if b == "old" and (ROOT / "data" / "signals" / f"old_{Path(f).stem}.npz").exists() else "") + Path(f).stem
             for r, f, b in zip(meta["id"], meta["original_file"], meta["batch"])}
    tr = pd.read_csv(ROOT / "private" / "transcription_GE.csv", keep_default_na=False).set_index("id")
    qual = pd.read_csv(ROOT / "data" / "external_quality.csv")
    dup_extra = {"BDECG-0340": "BDECG-0340", "BDECG-0343": "BDECG-0340"}  # SE-12, visual confirmation

    if OUT.exists():
        shutil.rmtree(OUT)
    (OUT / "signals").mkdir(parents=True)
    (OUT / "images").mkdir()
    rows = []
    for _, m in meta.iterrows():
        rid = m["id"]
        if rev.loc[rid, "status"] == "exclude":
            continue
        ge = m["layout"] == "3x4+1" and rid not in {"BDECG-0247", "BDECG-0251", "BDECG-0252", "BDECG-0254"}  # 4 SE-12 sheets mislabelled by the layout detector
        digitizer = "Open-ECG-Digitizer" if ge else "classical (this work)"
        npz = (ROOT / "data" / ("signals_oed" if ge else "signals") / f"{stems[rid]}.npz")
        has_signal = npz.exists()
        if has_signal:
            z = np.load(npz, allow_pickle=False)
            s = z["signals"][:5000, :12].astype(np.float32)
            table = pd.DataFrame(s, columns=list(LEADS))
            if ge and "rows" in z.files and z["rows"].shape[0] == 4:
                row = z["rows"][-1].astype(float)
                table["rhythm_strip"] = np.interp(np.linspace(0, len(row) - 1, 5000), np.arange(len(row)), row) if len(row) != 5000 else row
            table.insert(0, "time_s", np.arange(5000) / 500)
            table.round(4).to_csv(OUT / "signals" / f"{rid}.csv", index=False, na_rep="")
        q = qual[(qual["id"] == rid) & qual["digitizer"].str.startswith("published" if ge else "ours")]
        img_ok = rev.loc[rid, "status"] == "ok"
        if img_ok:
            Image.open(ROOT / "data" / "release_images" / f"{rid}.jpg").convert("RGB").save(OUT / "images" / f"{rid}.jpg", quality=90)
        t = tr.loc[rid] if rid in tr.index else None
        dup = (t["dup_group"] if t is not None and t["dup_group"] else dup_extra.get(rid, ""))
        rows.append({
            "id": rid,
            "device": "GE MAC (3x4 + rhythm strip)" if ge else "EDAN SE-12 (12x1)",
            "image_file": f"images/{rid}.jpg" if img_ok else "",
            "signal_file": f"signals/{rid}.csv" if has_signal else "",
            "digitizer": digitizer if has_signal else "",
            "recovered_share": round(float(q["coverage"].iloc[0]), 3) if len(q) else "",
            "einthoven_corr": round(float(q["einthoven_corr"].iloc[0]), 3) if len(q) and np.isfinite(q["einthoven_corr"].iloc[0]) else "",
            "usable": bool(q["usable"].iloc[0]) if len(q) else False,
            "repeat_photo_group": dup,
            "device_no_analysis": rid in NO_ANALYSIS,
            "device_heart_rate_bpm": t["heart_rate"] if t is not None else "",
            "device_pr_ms": t["pr_ms"] if t is not None else "",
            "device_qrs_ms": t["qrs_ms"] if t is not None else "",
            "device_qt_ms": t["qt_ms"] if t is not None else "",
            "device_qtc_bazett_ms": t["qtc_ms"] if t is not None else "",
            "device_rr_ms": t["rr_ms"] if t is not None else "",
        })
    pd.DataFrame(rows).to_csv(OUT / "metadata.csv", index=False)
    shutil.copy(ROOT / "release_README.md", OUT / "README.md")
    (OUT / "dataset-metadata.json").write_text(json.dumps({
        "title": "Bangladeshi Paper ECG Photographs (digitized)",
        "id": "YOUR_KAGGLE_USERNAME/bd-paper-ecg",
        "licenses": [{"name": "CC-BY-NC-SA-4.0"}],
    }, indent=2), encoding="utf-8")
    n_img = sum(1 for r in rows if r["image_file"])
    print(f"wrote {OUT}: {len(rows)} sheets, {n_img} images, {sum(1 for r in rows if r['signal_file'])} signal files")
    if pending:
        print(f"{len(pending)} images NOT included (not reviewed yet)")


if __name__ == "__main__":
    main()
