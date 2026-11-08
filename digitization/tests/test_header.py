"""Header redaction rules: the band is black, nothing below the traces' start is touched, fields are parsed by row."""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ecgdig.header import blackout_band, header_bottom, read_fields, statements  # noqa: E402
from ecgdig.phi import Line, classify_line, site_terms  # noqa: E402


def L(text: str, x1: int = 0, y1: int = 0, x2: int = 100, y2: int = 20) -> Line:
    return Line(text, x1, y1, x2, y2)


class BandTest(unittest.TestCase):
    def test_default_band_and_lead_label_raise(self) -> None:
        self.assertEqual(header_bottom([], 1000), (220, None))
        low = [L("aVR", y1=400, y2=420)]
        self.assertEqual(header_bottom(low, 1000), (220, 0.4))  # traces start well below the default band
        high = [L("V1", y1=250, y2=270)]
        bottom, label = header_bottom(high, 1000)
        self.assertLessEqual(bottom, 250 - 80)  # tall peaks of row 1 may reach 8 % above the label: stay above them
        self.assertEqual(label, 0.25)

    def test_blackout_covers_every_header_pixel_and_nothing_else(self) -> None:
        img = np.full((100, 60, 3), 200, np.uint8)
        out = blackout_band(img, 22)
        self.assertTrue((out[:22] == 0).all())
        self.assertTrue((out[22:] == 200).all())
        self.assertTrue((img == 200).all())  # input untouched


class FieldsTest(unittest.TestCase):
    def test_mac5_rows_by_geometry(self) -> None:
        lines = [L("Vent. rate", 0, 0, 80, 20), L("61 BPM", 200, 2, 260, 22),
                 L("PRinterval", 0, 30, 80, 50), L("162 ms", 200, 30, 260, 50),
                 L("QRSduration", 0, 60, 80, 80), L("93 ms", 200, 60, 260, 80),
                 L("QT/QTc-Baz", 0, 90, 80, 110), L("394/397ms", 200, 90, 260, 110),
                 L("(50 Years)", 0, 130, 60, 150), L("Male", 0, 160, 40, 180)]
        f = read_fields(lines)
        self.assertEqual((f["heart_rate"], f["pr_ms"], f["qrs_ms"], f["qt_ms"], f["qtc_ms"]), (61, 162, 93, 394, 397))
        self.assertEqual((f["age_years"], f["sex"]), (50, "M"))

    def test_mac2000_rows_and_no_signal(self) -> None:
        lines = [L("QRS", 100, 0, 150, 20), L("88 ms", 300, 0, 360, 20), L("PR", 110, 30, 150, 50), L("150 ms", 300, 30, 360, 50),
                 L("70 bpm", 900, 0, 1000, 30)]
        f = read_fields(lines)
        self.assertEqual((f["qrs_ms"], f["pr_ms"], f["heart_rate"]), (88, 150, 70))
        self.assertTrue(read_fields([L("** No QRS complexes found, no ECG analysis possible **")])["no_signal"])


class TolerantFieldsTest(unittest.TestCase):
    def test_ocr_slips_seen_on_phone_photos(self) -> None:
        lines = [L("Vent.rate", 0, 0, 80, 20), L("65BPM", 200, 2, 260, 22), L("R:interval", 0, 30, 80, 50), L("170ms", 200, 34, 260, 54),
                 L("2RS.duration", 0, 60, 80, 80), L("92 ms", 200, 62, 260, 82), L("OT/QTc-Baz", 0, 90, 80, 110), L("380/396ms", 200, 94, 260, 114)]
        f = read_fields(lines)
        self.assertEqual((f["heart_rate"], f["pr_ms"], f["qrs_ms"], f["qt_ms"], f["qtc_ms"]), (65, 170, 92, 380, 396))

    def test_se12_style_and_impossible_values_are_rejected(self) -> None:
        f = read_fields([L("QRS : 100 ms", 0, 0, 100, 20), L("QT/QTcBz : 390/410", 0, 30, 100, 50), L("HR : 900 bpm", 0, 60, 100, 80)])
        self.assertEqual((f["qrs_ms"], f["qt_ms"], f["qtc_ms"], f["heart_rate"]), (100, 390, 410, None))


class StatementsTest(unittest.TestCase):
    def test_only_interpretation_vocabulary_without_identifiers(self) -> None:
        lines = [L("Normal sinus rhythm", y1=0), L("Possible Left atrial enlargement", y1=30), L("01.01.2000 12:00:00 PM", y1=60),
                 L("Patient ID: 123456789", y1=90), L("Doe, Jane", y1=120), L("(50 Years)", y1=150), L("EXAMPLE GENERAL HOSPITAL", y1=180)]
        s = statements(lines, None)
        self.assertIn("Normal sinus rhythm", s)
        self.assertIn("enlargement", s)
        for forbidden in ("2000", "123456789", "Doe", "Years", "EXAMPLE"):
            self.assertNotIn(forbidden, s)


class SiteTermsTest(unittest.TestCase):
    def test_terms_are_read_from_a_local_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "terms.txt"
            path.write_text("# recording site\nexample\\s*town\n", encoding="utf-8")
            with mock.patch.dict(os.environ, {"ECGDIG_SITE_TERMS": str(path)}):
                self.assertEqual(site_terms(), (r"example\s*town",))


class ClassifyTest(unittest.TestCase):
    def test_identifier_patterns(self) -> None:
        for text in ("01.01.2000 12:00:00 PM", "Patient ID: 123456789", "(50 Years)", "Female", "EXAMPLE GENERAL HOSPITAL", "Room: 1"):
            self.assertIsNotNone(classify_line(L(text), None), text)
        for text in ("Vent. rate", "202 ms", "Normal sinus rhythm", "356/456 ms"):
            self.assertIsNone(classify_line(L(text), None), text)


if __name__ == "__main__":
    unittest.main()
