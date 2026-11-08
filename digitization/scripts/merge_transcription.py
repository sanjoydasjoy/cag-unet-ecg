"""Merge the values read from the measurement-block crops into private/transcription_GE.csv and check them.

Reading: values were read from crops of the printed measurement block (scripts/measurement_crops.py) by a vision-language
model , not by a person; checked = 'read' marks them. A value whose digits were not clearly legible was
left empty, never guessed.

Checks written next to the values:
  bazett_diff_ms  printed QTc minus QT / sqrt(RR), RR from the printed RR (second template) or 60000 / printed rate. The
                  device computed QTc from the same QT and RR, so a misread digit shows up as a large difference.
  dup_group       sheets whose full set of printed values is identical: very likely the same printout photographed twice.
                  Agreement statistics must count each group once.

  python scripts/merge_transcription.py
"""

from __future__ import annotations

import csv
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PRIVATE = ROOT / "private"
FIELDS = ("heart_rate", "pr_ms", "qrs_ms", "qt_ms", "qtc_ms", "rr_ms")
NO_ANALYSIS = {"BDECG-0036", "BDECG-0039", "BDECG-0061", "BDECG-0062", "BDECG-0063"}  # device printed 'No QRS complexes found'


def main() -> None:
    read = {r["id"]: r for r in csv.DictReader(open(PRIVATE / "transcription_read.csv", encoding="utf-8"))}
    for u in csv.DictReader(open(PRIVATE / "transcription_updates.csv", encoding="utf-8")):
        read[u["id"]][u["field"]] = u["value"]
    rows = list(csv.DictReader(open(PRIVATE / "transcription_GE.csv", encoding="utf-8")))
    cols = list(rows[0].keys())
    for extra in ("rr_ms", "hr_source", "bazett_diff_ms", "dup_group", "reader"):
        if extra not in cols:
            cols.append(extra)
    groups: dict[tuple, list[str]] = {}
    for r in rows:
        v = read.get(r["id"])
        r.update(rr_ms="", hr_source="", bazett_diff_ms="", dup_group="", reader="")
        if r["id"] in NO_ANALYSIS:
            r.update(checked="read", reader="model", notes="device printed: No QRS complexes found, no ECG analysis possible")
            continue
        if v is None:
            r.update(checked="read", reader="model", notes="no measurement block found in the photo (header not readable)")
            continue
        for k in FIELDS[:-1]:
            r[k] = v.get(k, "")
        r["rr_ms"] = v.get("rr_ms", "")
        if r["heart_rate"]:
            r["hr_source"] = "printed rate"
        elif r["rr_ms"]:
            r["heart_rate"] = str(round(60000 / float(r["rr_ms"])))
            r["hr_source"] = "60000 / printed RR"
        rr = float(r["rr_ms"]) if r["rr_ms"] else (60000 / float(r["heart_rate"]) if r["heart_rate"] else None)
        if rr and r["qt_ms"] and r["qtc_ms"]:
            r["bazett_diff_ms"] = str(round(float(r["qtc_ms"]) - float(r["qt_ms"]) / math.sqrt(rr / 1000), 1))
        r.update(checked="read", reader="model", notes=v.get("notes", ""))
        key = tuple(r[k] for k in ("heart_rate", "pr_ms", "qrs_ms", "qt_ms", "qtc_ms"))
        if sum(bool(x) for x in key) >= 4:
            groups.setdefault(key, []).append(r["id"])
    for ids in groups.values():
        if len(ids) > 1:
            for r in rows:
                if r["id"] in ids:
                    r["dup_group"] = ids[0]
    with open(PRIVATE / "transcription_GE.csv", "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=cols)
        wr.writeheader()
        wr.writerows(rows)

    def n(k: str) -> int:
        return sum(1 for r in rows if r[k])

    diffs = [abs(float(r["bazett_diff_ms"])) for r in rows if r["bazett_diff_ms"]]
    print(f"sheets {len(rows)}; with value: rate {n('heart_rate')}, PR {n('pr_ms')}, QRS {n('qrs_ms')}, QT {n('qt_ms')}, QTc {n('qtc_ms')}")
    print(f"Bazett check on {len(diffs)}: |diff| <= 5 ms {sum(d <= 5 for d in diffs)}, 5-10 {sum(5 < d <= 10 for d in diffs)}, > 10 {sum(d > 10 for d in diffs)}")
    for r in rows:
        if r["bazett_diff_ms"] and abs(float(r["bazett_diff_ms"])) > 10:
            print("  CHECK", r["id"], r["heart_rate"], r["rr_ms"], r["qt_ms"], r["qtc_ms"], r["bazett_diff_ms"], r["notes"])
    dup = [ids for ids in groups.values() if len(ids) > 1]
    print(f"duplicate groups {len(dup)} covering {sum(len(g) for g in dup)} sheets; unique printouts with values {len(groups)}")


if __name__ == "__main__":
    main()
