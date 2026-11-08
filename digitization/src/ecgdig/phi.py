"""Find and remove patient-identifying text from the header of a photographed ECG report.

Default-deny by position and pattern, then verified: the header band (top of the sheet) is read with OCR; a line is
redacted when it matches an identifier pattern (date, time, patient id, age, sex, site, title, long numbers) or lies in
the patient block left of the measurement table (name, sex, age, room). Device measurements (rate, PR, QRS, QT) and the
printed diagnosis stay, because they are the reference for the digitization check. The redacted image is read again;
any remaining match flags the sheet for human review.

Two printer templates occur in the Bangladeshi set (GE MAC 5 "HD Pace Off" with a patient block, and GE MAC 2000 with
only a date/time and site line); the same rules cover both.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

HEADER_FRACTION = 0.22  # identifiers sit in the top fifth of the sheet

DATE = re.compile(r"\d{1,2}\s*[./-]\s*\d{1,2}\s*[./-]\s*\d{2,4}")
TIME = re.compile(r"\d{1,2}\s*[:.]\s*\d{2}\s*[:.]\s*\d{2}|\d{1,2}\s*:\s*\d{2}\s*[AaPp][Mm]|\b[AaPp][Mm]\b")
AGE = re.compile(r"\d{1,3}\s*(years?|yrs?|months?|weeks?|days?)\b", re.I)
SEX = re.compile(r"^\W*(male|female)\W*$", re.I)
LONG_NUMBER = re.compile(r"\d{6,}")
GENERIC_TERMS = (
    r"patient", r"\bid\b", r"room", r"\bbed\b", r"\bward\b", r"hospital", r"clinic", r"diagnostic", r"req\.?\s*no", r"\bname\b",
    r"\b(mr|mrs|dr|baby)\b\.?\s*[a-z]", r"referred", r"physician", r"technician", r"operator",
)


def site_terms() -> tuple[str, ...]:
    """Names printed by the recording site (hospital, area), one regular expression per line.

    Read from the file named by ECGDIG_SITE_TERMS, or private/site_terms.txt. The file stays local because the terms identify
    the site.
    """
    path = Path(os.environ.get("ECGDIG_SITE_TERMS", Path(__file__).resolve().parents[2] / "private" / "site_terms.txt"))
    if not path.is_file():
        return ()
    lines = (line.strip() for line in path.read_text(encoding="utf-8").splitlines())
    return tuple(line for line in lines if line and not line.startswith("#"))


KEYWORDS = re.compile("|".join(GENERIC_TERMS + site_terms()), re.I)
# Words only the MAC 5 measurement table has (tolerant of OCR dropping spaces or the leading V):
# "Vent. rate", "PR interval", "QRS duration", "P-R-T axes". The patient block is everything left of this column.
ANCHOR = re.compile(r"ent\W*rate|interval|duration|\baxes\b", re.I)


@dataclass
class Line:
    text: str
    x1: int
    y1: int
    x2: int
    y2: int
    conf: float = 1.0

    @property
    def h(self) -> int:
        return self.y2 - self.y1


@dataclass
class HeaderReading:
    lines: list[Line]
    anchor_x: int | None = None  # left edge of the measurement table (None: template without a patient block)
    template: str = "unknown"


def classify_line(line: Line, anchor_x: int | None) -> str | None:
    """Reason a line must be redacted, or None."""
    t = line.text.strip()
    if not t:
        return None
    if DATE.search(t):
        return "date"
    if TIME.search(t):
        return "time"
    if AGE.search(t):
        return "age"
    if SEX.match(t):
        return "sex"
    if LONG_NUMBER.search(t.replace(" ", "")):
        return "number"
    if KEYWORDS.search(t):
        return "keyword"
    if anchor_x is not None and line.x2 <= anchor_x + 4:
        return "patient_block"
    return None


def find_anchor(lines: list[Line]) -> int | None:
    xs = [ln.x1 for ln in lines if ANCHOR.search(ln.text)]
    return min(xs) if xs else None


def redaction_boxes(reading: HeaderReading, pad_ratio: float = 0.5) -> tuple[list[tuple[int, int, int, int]], list[str]]:
    boxes, reasons = [], []
    for ln in reading.lines:
        why = classify_line(ln, reading.anchor_x)
        if why:
            px, py = max(14, int(2 * pad_ratio * ln.h)), max(6, int(pad_ratio * ln.h))  # wide horizontal margin: OCR boxes can end early
            boxes.append((ln.x1 - px, ln.y1 - py, ln.x2 + px, ln.y2 + py))
            reasons.append(why)
    return boxes, reasons


def apply_boxes(rgb: np.ndarray, boxes: list[tuple[int, int, int, int]]) -> np.ndarray:
    out = rgb.copy()
    h, w = out.shape[:2]
    for x1, y1, x2, y2 in boxes:
        out[max(0, y1):min(h, y2), max(0, x1):min(w, x2)] = 0  # solid black: visibly redacted, outside the waveform area
    return out


def residual_flags(reading: HeaderReading) -> list[str]:
    """Matches left in a re-read of the redacted header (must be empty). Black boxes themselves read as no text."""
    out = []
    for ln in reading.lines:
        why = classify_line(ln, reading.anchor_x)
        if why:
            out.append(f"{why}:{len(ln.text)}ch")
    return out


@dataclass
class ReportFields:
    """Non-identifying values typed on the sheet, used as the digitization reference."""

    age_years: int | None = None
    sex: str | None = None
    heart_rate: int | None = None
    pr_ms: int | None = None
    qrs_ms: int | None = None
    qt_ms: int | None = None
    qtc_ms: int | None = None
    no_signal: bool = False
    raw: dict[str, str] = field(default_factory=dict)


_NUM = r"(\d{2,3})"
_FIELD_PATTERNS = (
    (r"ent\W*rate\D{0,12}" + _NUM, "heart_rate"),
    (_NUM + r"\s*bpm", "heart_rate"),
    (r"\bPR(?:\s*interval)?\D{0,12}" + _NUM + r"\s*ms", "pr_ms"),
    (r"QRS(?:\s*duration)?\D{0,12}" + _NUM + r"\s*ms", "qrs_ms"),
)


def parse_fields(lines: list[Line]) -> ReportFields:
    """Parse age, sex and device measurements from header OCR lines (checked against a human-typed sample later)."""
    f = ReportFields()
    ordered = sorted(lines, key=lambda ln: (round(ln.y1 / 12), ln.x1))
    joined = " | ".join(ln.text.strip() for ln in ordered)
    m = re.search(r"(\d{1,3})\s*years?", joined, re.I)
    if m:
        f.age_years = int(m.group(1))
    if re.search(r"\bfemale\b", joined, re.I):
        f.sex = "F"
    elif re.search(r"\bmale\b", joined, re.I):
        f.sex = "M"
    f.no_signal = bool(re.search(r"no\s*QRS\s*complexes", joined, re.I))
    for pat, key in _FIELD_PATTERNS:
        m = re.search(pat, joined, re.I)
        if m and getattr(f, key) is None:
            setattr(f, key, int(m.group(1)))
    m = re.search(r"QT\s*/\s*QTc[- ]?(?:Baz|B)?\D{0,12}" + _NUM + r"\s*/\s*" + _NUM, joined, re.I)
    if m:
        f.qt_ms, f.qtc_ms = int(m.group(1)), int(m.group(2))
    return f
