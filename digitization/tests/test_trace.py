"""Digitizer on rendered sheets with known signals: mask, layout decision, rows, lead names, accuracy."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from ecgdig.layout import parse_footer, read_layout, trace_mask  # noqa: E402
from ecgdig.trace import LEADS, digitize  # noqa: E402
from synthetic_check import finish, paper, render_3x4, render_12x1  # noqa: E402


def signal() -> np.ndarray:
    """10 s, 12 leads: a QRS-like spike at 1 Hz with a different size and a slow wave per lead."""
    t = np.arange(5000) / 500.0
    out = np.zeros((5000, 12), np.float32)
    for j in range(12):
        beat = np.exp(-(((t % 1.0) - 0.5) ** 2) / (2 * 0.012 ** 2))
        out[:, j] = (0.3 + 0.05 * j) * beat + 0.1 * np.sin(2 * np.pi * 0.7 * t + j)
    return out


class MaskTest(unittest.TestCase):
    def test_grid_is_left_out_and_a_trace_kept(self) -> None:
        rng = np.random.default_rng(0)
        self.assertLess(float(trace_mask(finish(paper(rng), rng)).mean()), 0.005)
        self.assertGreater(float(trace_mask(finish(render_3x4(signal(), rng), rng)).mean()), 0.005)


class LayoutTest(unittest.TestCase):
    def test_pulse_width_decides_between_the_printers(self) -> None:
        rng = np.random.default_rng(1)
        self.assertEqual(read_layout(finish(render_3x4(signal(), rng), rng), ocr=False).layout, "3x4+1")
        self.assertEqual(read_layout(finish(render_12x1(signal(), rng), rng), ocr=False).layout, "12x1")

    def test_footer_keeps_only_the_closed_vocabulary(self) -> None:
        info = parse_footer("25mm/s 10.0mm/mV 0.56-20 Hz HD Pace Off MAC 5 4 by 2.5s + 1 rhythm ld Some Hospital Name")
        self.assertEqual((info["device"], info["layout"], info["speed_mm_s"], info["gain_mm_mv"]), ("mac5", "3x4+1", 25.0, 10.0))
        self.assertNotIn("Hospital", " ".join(str(v) for v in info.values()))


class DigitizeTest(unittest.TestCase):
    def test_3x4_recovers_the_right_lead_in_the_right_place(self) -> None:
        rng = np.random.default_rng(2)
        sig = signal()
        img = finish(render_3x4(sig, rng), rng)
        d = digitize(img, read_layout(img, ocr=False))
        for lead, a, b in (("I", 0, 1250), ("aVR", 1250, 2500), ("V1", 2500, 3750), ("V6", 3750, 5000)):
            j = LEADS.index(lead)
            est = d.signals[a:b, j]
            good = np.isfinite(est)
            self.assertGreater(good.mean(), 0.9, lead)
            # shape after the best small shift, and that shift itself must stay small (a 0.2 % scale error moves the last column by 20 ms)
            lags = range(-30, 31)
            corr = [np.corrcoef(est[good], np.roll(sig[:, j], k)[a:b][good])[0, 1] for k in lags]
            self.assertGreater(max(corr), 0.9, lead)
            self.assertLessEqual(abs(lags[int(np.argmax(corr))]) * 2, 40, lead)
        self.assertTrue(np.isnan(d.signals[1250:, LEADS.index("I")]).all())  # not shown on the sheet: stays empty, not invented
        self.assertGreater(d.checks["rhythm_vs_lead_corr"], 0.9)


if __name__ == "__main__":
    unittest.main()
