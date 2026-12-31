"""Phase 10 tests: auto-locate game window by OCR of top-left title text (冒险岛怀旧服)."""
from __future__ import annotations

import unittest
from types import SimpleNamespace

import numpy as np

from vision.window_locator import GameWindowLocator


def make_window_frame(w=800, h=600):
    """Blue desktop with a white title bar band and a grey game client below it."""
    frame = np.zeros((h, w, 3), dtype=np.uint8)
    frame[:] = (180, 80, 20)              # BGR blue desktop
    frame[10:35, 40:600] = (250, 250, 250)  # white title bar band
    frame[20:26, 55:250] = (40, 40, 40)     # dark title text glyphs
    frame[35:320, 40:600] = (100, 100, 100)  # game content
    return frame


class TestGameWindowLocator(unittest.TestCase):
    def test_locate_synthetic_window(self):
        seen = {}

        def fake_ocr(img):
            seen["shape"] = img.shape
            return SimpleNamespace(txts=["冒险岛怀旧服"], scores=[0.91], boxes=[None])

        loc = GameWindowLocator(ocr_fn=fake_ocr)
        res = loc.locate(make_window_frame())
        self.assertTrue(res.ok, res.reason)
        self.assertEqual(res.text, "冒险岛怀旧服")
        self.assertGreaterEqual(res.score, 0.9)
        self.assertIn("shape", seen)
        x0, y0, x1, y1 = res.crop_norm
        self.assertAlmostEqual(x0, 38 / 800, places=3)
        self.assertAlmostEqual(y0, 9 / 600, places=3)
        self.assertAlmostEqual(x1, 607 / 800, places=3)
        self.assertAlmostEqual(y1, 321 / 600, places=2)
        self.assertIsNotNone(res.rect_px)

    def test_wrong_title_text_rejected(self):
        loc = GameWindowLocator(ocr_fn=lambda img: SimpleNamespace(
            txts=["记事本"], scores=[0.95], boxes=[None]))
        res = loc.locate(make_window_frame())
        self.assertFalse(res.ok)
        self.assertEqual(res.reason, "title_text_not_matched")

    def test_low_score_rejected(self):
        loc = GameWindowLocator(ocr_fn=lambda img: SimpleNamespace(
            txts=["冒险岛怀旧服"], scores=[0.2], boxes=[None]))
        res = loc.locate(make_window_frame())
        self.assertFalse(res.ok)
        self.assertEqual(res.reason, "title_text_not_matched")

    def test_no_title_bar(self):
        frame = np.zeros((600, 800, 3), dtype=np.uint8)
        frame[:] = (180, 80, 20)
        loc = GameWindowLocator(ocr_fn=lambda img: None)
        res = loc.locate(frame)
        self.assertFalse(res.ok)
        self.assertEqual(res.reason, "title_bar_not_found")

    def test_default_keywords_and_roi(self):
        loc = GameWindowLocator()
        self.assertIn("冒险岛怀旧服", loc.keywords)
        self.assertEqual(len(loc.search_roi), 4)


if __name__ == "__main__":
    unittest.main()
