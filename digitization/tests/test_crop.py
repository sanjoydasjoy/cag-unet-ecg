"""Sheet detection on synthetic photos: corners survive shadows and background leaks, warp output size, flags."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ecgdig.crop import find_sheet, order_corners, upright, warp_sheet  # noqa: E402

CORNERS = np.array([[500, 300], [3500, 380], [3440, 2500], [460, 2440]], dtype=np.float32)  # slightly skewed sheet


def photo(shadow: bool = False, strip: bool = False) -> np.ndarray:
    img = np.zeros((3024, 4032, 3), np.uint8)
    img[:] = (150, 80, 100)  # pink cloth
    cv2.fillConvexPoly(img, CORNERS.astype(np.int32), (235, 235, 232))
    for y in range(600, 2300, 400):  # dark traces inside the sheet
        cv2.line(img, (700, y), (3300, y + 40), (30, 30, 30), 5)
    if shadow:  # grey shadow over the right part of the sheet, reaching the corner
        mask = np.zeros(img.shape[:2], np.uint8)
        cv2.fillConvexPoly(mask, CORNERS.astype(np.int32), 255)
        region = (mask > 0) & (np.arange(4032)[None, :] > 3000)
        img[region] = (img[region] * 0.7).astype(np.uint8)
    if strip:  # white object touching the sheet's edge over part of its length
        cv2.rectangle(img, (800, 2400), (1300, 3024), (235, 235, 232), -1)
    return img


class FindSheetTest(unittest.TestCase):
    def assert_close(self, quad, tol: float = 20.0) -> None:
        self.assertLess(float(np.abs(quad.corners - order_corners(CORNERS)).max()), tol)

    def test_plain_sheet(self) -> None:
        quad = find_sheet(photo())
        self.assert_close(quad)
        self.assertEqual(quad.flags, [])

    def test_shadow_over_a_whole_edge_is_never_silent(self) -> None:
        quad = find_sheet(photo(shadow=True))  # the deep shadow reads as background, so the sheet may be cut: it must then be flagged
        cut = float(np.abs(quad.corners - order_corners(CORNERS)).max()) > 20.0
        self.assertTrue(not cut or "ODD_ASPECT" in quad.flags)

    def test_object_touching_one_edge_does_not_move_it(self) -> None:
        self.assert_close(find_sheet(photo(strip=True)))

    def test_photo_without_visible_edges_is_flagged(self) -> None:
        cloth = np.zeros((1000, 1400, 3), np.uint8)
        cloth[:] = (150, 80, 100)
        self.assertIn("FILLS_PHOTO", find_sheet(cloth).flags)

    def test_white_balance_does_not_matter(self) -> None:
        cool = photo().astype(np.int16)
        cool[..., 0] -= 40  # paper now tinted, cloth nearly colourless
        cool[..., 2] += 15
        self.assert_close(find_sheet(np.clip(cool, 0, 255).astype(np.uint8)))


class WarpTest(unittest.TestCase):
    def test_long_side_and_flat_output(self) -> None:
        sheet, factor = warp_sheet(photo(), find_sheet(photo()), 3200)
        self.assertEqual(max(sheet.shape[:2]), 3200)
        self.assertGreater(factor, 0.9)
        self.assertGreater(sheet[sheet.shape[0] // 2, 50:150].mean(), 200)  # paper reaches the edge, no cloth inside

    def test_portrait_is_turned_to_landscape(self) -> None:
        turned, flags = upright(np.zeros((300, 200, 3), np.uint8))
        self.assertEqual(turned.shape[:2], (200, 300))
        self.assertEqual(flags, ["ROTATED_90"])


if __name__ == "__main__":
    unittest.main()
