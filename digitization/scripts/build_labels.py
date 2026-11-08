"""Turn the machine's printed interpretation statements into PTB-XL diagnostic superclass labels (NORM, MI, STTC, CD, HYP).

Source: private/statements_read.csv, read from statement crops (scripts/statement_crops.py) by a vision-language model; text the
crop guard blacked out or the photo cut off is marked [line hidden] / [cut]. Labels are the device algorithm's opinion (GE 12SL or
the Glasgow program), not a cardiologist's; they are a weak reference and are reported as such.

Rules follow the PTB-XL superclass assignment of the SCP-ECG statements (Wagner et al., Sci Data 2020, scp_statements.csv), applied to
the printed English text. Statements of every certainty ("possible", "cannot rule out", "consider") count, as in the PTB-XL benchmark,
which uses all diagnostic statements; this is an explicit choice and a sensitivity row without them is computed.
  NORM  'Normal ECG', 'Otherwise normal ECG', 'Normal ECG except for rate' (rhythm statements alone are not diagnostic in PTB-XL)
  MI    any 'infarct' statement, 'injury' (PTB-XL INJ* codes are MI), 'consider acute infarct'; not 'poor R-wave progression' alone
  STTC  ST / T abnormality, ischemia, ST depression / elevation (not 'probably early repolarization'), prolonged QT (not 'borderline');
        a statement that the finding 'may be age and gender related, consider normal variant' does not count
  CD    left / right / incomplete right bundle branch block, fascicular / bifascicular block, 1st degree AV block (not 'borderline'),
        'right ventricular conduction delay'
  HYP   left / right ventricular hypertrophy (also 'by voltage only', 'voltage criteria for LVH' without 'may be normal variant'),
        left / right atrial enlargement or abnormality; 'minimal / moderate voltage criteria for LVH, may be normal variant' does not
        count (kept as a separate flag)
Sheets: complete = no hidden or cut line; no_analysis = 'No QRS complexes found'.

  python scripts/build_labels.py
"""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CLASSES = ("CD", "HYP", "MI", "NORM", "STTC")

R = {
    "NORM": re.compile(r"^(otherwise )?normal ecg( except for rate)?$", re.I),
    "MI": re.compile(r"infarct|injury", re.I),
    "STTC_any": re.compile(r"\bST\b|ST-T|\bT wave|ischemi|repolarization abnormality|ST junctional|ST elevation|ST depression|prolonged QT", re.I),
    "CD": re.compile(r"bundle branch block|bundl|fascicular block|bifascicular|1st degree a-?v block|ventricular conduction delay", re.I),
    "HYP": re.compile(r"ventricular hypertrophy|atrial (enlarg|abnormality)|voltage criteria for left ventricular hyp|lvh by voltage", re.I),
}
UNCERTAIN = re.compile(r"possible|cannot rule out|cannot be excluded|consider|probable|may be", re.I)


def classify(stmt: str) -> tuple[set[str], set[str], bool]:
    """(labels, labels from certain statements only, minor-LVH-voltage flag) of one sheet's statements."""
    labels, certain, minor_lvh = set(), set(), False
    for s in [p.strip() for p in stmt.split(";") if p.strip()]:
        s_clean = re.sub(r"\[[^\]]*\]", "", s).strip()
        got: set[str] = set()
        if R["NORM"].match(s_clean):
            got.add("NORM")
        if R["MI"].search(s_clean) and not re.match(r"^poor r-wave progression", s_clean, re.I):
            got.add("MI")
        if R["STTC_any"].search(s_clean):
            normal_variant = re.search(r"consider normal variant|probably early repolarization|early repolarization", s_clean, re.I)
            borderline_qt = re.search(r"borderline prolonged qt", s_clean, re.I) and not re.search(r"\bST\b|T wave", s_clean, re.I)
            if not normal_variant and not borderline_qt and not re.search(r"injury|infarct", s_clean, re.I):
                got.add("STTC")
            if re.search(r"repolarization abnormality", s_clean, re.I):
                got.add("STTC")
        if R["CD"].search(s_clean) and not re.search(r"borderline 1st degree", s_clean, re.I):
            got.add("CD")
        if re.search(r"(minimal|moderate) voltage criteria", s_clean, re.I):
            minor_lvh = True
        elif R["HYP"].search(s_clean):
            got.add("HYP")
        labels |= got
        if not UNCERTAIN.search(s_clean):
            certain |= got
    return labels, certain, minor_lvh


def main() -> None:
    st = pd.read_csv(ROOT / "private" / "statements_read.csv", sep="|", dtype=str).fillna("")
    meta = pd.read_csv(ROOT / "data" / "metadata.csv", keep_default_na=False)[["id", "layout"]]
    df = meta.merge(st, on="id", how="left").fillna({"statements": ""})
    rows = []
    for _, r in df.iterrows():
        s = r["statements"]
        no_analysis = bool(re.search(r"no qrs complexes found", s, re.I))
        labels, certain, minor = classify(s) if s and not no_analysis else (set(), set(), False)
        row = {"id": r["id"], "has_statement": bool(s) and not no_analysis and not s.startswith("[no statement"),
               "complete": bool(s) and not re.search(r"\[(line hidden|cut|top cut|top hidden|partly hidden|no statement)", s),
               "no_analysis": no_analysis, "minor_lvh_voltage": minor, "statements": s}
        for c in CLASSES:
            row[c] = int(c in labels)
            row[f"{c}_certain"] = int(c in certain)
        row["any_label"] = int(bool(labels))
        rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(ROOT / "private" / "labels_machine.csv", index=False)
    lab = out[out.any_label == 1]
    print(f"sheets {len(out)}; with statement {int(out.has_statement.sum())}; with a superclass label {len(lab)}; complete text {int(lab.complete.sum())}")
    print("positives:", {c: int(lab[c].sum()) for c in CLASSES})
    print("positives, certain statements only:", {c: int(lab[f'{c}_certain'].sum()) for c in CLASSES})
    print("rhythm/other only (no superclass):", int((out.has_statement & (out.any_label == 0)).sum()))


if __name__ == "__main__":
    main()
