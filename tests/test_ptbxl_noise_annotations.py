from __future__ import annotations

import sys
import unittest
from pathlib import Path

import pandas as pd

_SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from thesis_pipeline.data.ptbxl_noise_annotations import (
    LEAD_NAMES,
    build_noise_label_table,
    parse_noise_annotation,
)


def _leads(value: str) -> set[str]:
    parsed = parse_noise_annotation(value)
    return {LEAD_NAMES[i] for i, on in enumerate(parsed.leads) if on}


ALL = set(LEAD_NAMES)
LIMB = {"I", "II", "III", "AVR", "AVL", "AVF"}


class TestParseNoiseAnnotation(unittest.TestCase):
    def test_missing_is_not_flagged(self) -> None:
        for value in (None, float("nan"), "", "   "):
            parsed = parse_noise_annotation(value)
            self.assertFalse(parsed.flagged)
            self.assertFalse(any(parsed.leads))

    def test_all_leads_words(self) -> None:
        for value in (" , alles,  ", "alles", "Alles", "alle Abl.,  ", "alle Abl.", " , alles, noisy recording,"):
            self.assertEqual(_leads(value), ALL, value)

    def test_ranges_in_standard_order(self) -> None:
        self.assertEqual(_leads(" , I-AVR,  "), {"I", "II", "III", "AVR"})
        self.assertEqual(_leads(" , I-AVF,  "), LIMB)
        self.assertEqual(_leads(" , I - AVF,  "), LIMB)
        self.assertEqual(_leads(" , I -AVF,  "), LIMB)
        self.assertEqual(_leads(" , I --AVL,  "), {"I", "II", "III", "AVR", "AVL"})
        self.assertEqual(_leads(" , I-V1,  "), LIMB | {"V1"})
        self.assertEqual(_leads("V2 - V4,  "), {"V2", "V3", "V4"})
        self.assertEqual(_leads(" , II, V1 - V6"), {"II", "V1", "V2", "V3", "V4", "V5", "V6"})
        self.assertEqual(_leads("v1-6"), {"V1", "V2", "V3", "V4", "V5", "V6"})
        self.assertEqual(_leads("v2-3"), {"V2", "V3"})

    def test_reversed_range(self) -> None:
        self.assertEqual(_leads(" , avl-iii, Stark,  "), {"III", "AVR", "AVL"})

    def test_digit_continuation_after_v(self) -> None:
        self.assertEqual(_leads(" , V5,6"), {"V5", "V6"})
        self.assertEqual(_leads(" , v1, 4"), {"V1", "V4"})
        self.assertEqual(_leads(" , V1,3,4,6"), {"V1", "V3", "V4", "V6"})
        self.assertEqual(_leads(" , V4,5,V6"), {"V4", "V5", "V6"})

    def test_concatenated_and_split_names(self) -> None:
        self.assertEqual(_leads(" , V1V6"), {"V1", "V6"})
        self.assertEqual(_leads(" , V 4"), {"V4"})

    def test_separators(self) -> None:
        self.assertEqual(_leads("I.II"), {"I", "II"})
        self.assertEqual(_leads("III.AVF"), {"III", "AVF"})
        self.assertEqual(_leads("AVF;V6"), {"AVF", "V6"})

    def test_keyboard_typos(self) -> None:
        self.assertEqual(_leads(" , V1,V2,V&,  "), {"V1", "V2", "V6"})
        self.assertEqual(_leads(" , I-V!,V5,V6,  "), LIMB | {"V1", "V5", "V6"})
        self.assertEqual(_leads(" , I-ALF,  "), LIMB)

    def test_descriptive_words_ignored(self) -> None:
        self.assertEqual(_leads(" , mittel I,  "), {"I"})
        self.assertEqual(_leads("I stark,  ,  "), {"I"})
        self.assertEqual(_leads(" , v2 mittel,  "), {"V2"})
        self.assertEqual(_leads("stufen v5,  "), {"V5"})

    def test_uncertainty_marks(self) -> None:
        parsed = parse_noise_annotation("Kontaktprobleme aVL ???")
        self.assertTrue(parsed.uncertain)
        self.assertTrue(parsed.resolved)
        self.assertEqual(_leads("Kontaktprobleme aVL ???"), {"AVL"})
        self.assertEqual(_leads("V1???"), {"V1"})

    def test_unresolvable_records_are_flagged_not_guessed(self) -> None:
        for value in (" , 3ES,  ", " , 2,  ", " , 1", " , mittel,  ", " , noisy recording,", "Elektroden vertauscht???", "pace", "ja", "napf,  "):
            parsed = parse_noise_annotation(value)
            self.assertTrue(parsed.flagged, value)
            self.assertFalse(parsed.resolved, value)
            self.assertFalse(any(parsed.leads), value)

    def test_non_standard_lead_ignored(self) -> None:
        parsed = parse_noise_annotation(" , V7")
        self.assertTrue(parsed.flagged)
        self.assertFalse(parsed.resolved)


class TestBuildNoiseLabelTable(unittest.TestCase):
    def test_union_and_flags(self) -> None:
        meta = pd.DataFrame(
            {
                "static_noise": [" , I-AVR,  ", None, None],
                "baseline_drift": [" , V6", None, " , 2"],
                "burst_noise": [None, None, None],
                "electrodes_problems": [None, None, None],
                "pacemaker": [None, "ja, pacemaker", None],
            },
            index=pd.Index([1, 2, 3], name="ecg_id"),
        )
        table = build_noise_label_table(meta)
        self.assertTrue(bool(table.loc[1, "any_noise_flag"]))
        self.assertTrue(bool(table.loc[1, "any_noise_V6"]))
        self.assertTrue(bool(table.loc[1, "any_noise_I"]))
        self.assertFalse(bool(table.loc[1, "any_noise_V1"]))
        self.assertTrue(bool(table.loc[1, "lead_labels_resolved"]))
        self.assertFalse(bool(table.loc[2, "any_noise_flag"]))
        self.assertTrue(bool(table.loc[2, "pacemaker"]))
        self.assertTrue(bool(table.loc[3, "any_noise_flag"]))
        self.assertFalse(bool(table.loc[3, "lead_labels_resolved"]))


if __name__ == "__main__":
    unittest.main()
