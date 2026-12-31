"""Phase 13 tests: custom box-selected character feature anchor + no-yellow-dot fallback."""
from __future__ import annotations

import os
import tempfile
import unittest

import cv2
import numpy as np

from tests.test_phase7_web import EngineHarness
from vision.character_anchor import CharacterAnchor


def _scene(seed=1, shape=(120, 220)):
    rng = np.random.default_rng(seed)
    frame = rng.integers(30, 220, size=(shape[0], shape[1], 3), dtype=np.uint8)
    return frame


class TestCharacterAnchor(unittest.TestCase):
    def setUp(self):
        self.td = tempfile.TemporaryDirectory()
        self.tpl = os.path.join(self.td.name, "ca.png")
        self.meta = os.path.join(self.td.name, "ca.json")

    def tearDown(self):
        self.td.cleanup()

    def test_calibrate_detect_and_clear(self):
        frame = _scene()
        anchor = CharacterAnchor(self.tpl, self.meta, threshold=0.80, runner_margin=0.06)
        self.assertFalse(anchor.configured)
        status = anchor.calibrate(frame, (100, 50, 24, 16))
        self.assertTrue(status["configured"])
        self.assertEqual(status["template_size"], [24, 16])
        self.assertEqual(status["frame_size"], [120, 220])
        res = anchor.detect(frame)
        self.assertIsNotNone(res)
        self.assertEqual(res["bbox"][:2], [100, 50])
        self.assertGreaterEqual(res["score"], 0.99)
        # feet default = bottom center of box
        self.assertAlmostEqual(res["screen"][0], 112.0, places=3)
        self.assertAlmostEqual(res["screen"][1], 65.0, places=3)
        # wrong frame size -> rejected
        small = frame[:80, :180]
        self.assertIsNone(anchor.detect(small))
        # clear removes files and configuration
        anchor.clear()
        self.assertFalse(anchor.configured)
        self.assertFalse(os.path.exists(self.tpl))
        self.assertFalse(os.path.exists(self.meta))

    def test_rejects_flat_patch_and_too_small(self):
        frame = np.full((80, 80, 3), 128, dtype=np.uint8)
        anchor = CharacterAnchor(self.tpl, self.meta)
        with self.assertRaises(ValueError):
            anchor.calibrate(frame, (10, 10, 3, 3))
        with self.assertRaises(ValueError):
            anchor.calibrate(frame, (10, 10, 20, 20))

    def test_exclusion_rect_blocks_match(self):
        frame = _scene(seed=5, shape=(120, 220))
        anchor = CharacterAnchor(self.tpl, self.meta, threshold=0.80, runner_margin=0.06)
        anchor.calibrate(frame, (10, 10, 24, 16))
        res = anchor.detect(frame, exclude_rects_norm=[[0.0, 0.0, 0.2, 0.3]])
        self.assertIsNone(res)


class TestEngineCharacterAnchor(EngineHarness):
    def test_save_detect_no_yellow_dot_fallback(self):
        eng = self._make()
        td = tempfile.TemporaryDirectory()
        try:
            eng.cfg["character_anchor"] = {
                "template_path": os.path.join(td.name, "ca.png"),
                "meta_path": os.path.join(td.name, "ca.json"),
                "threshold": 0.8, "runner_margin": 0.06, "detect_hz": 100.0,
                "exclude_rects_norm": [[0.0, 0.0, 0.3, 0.3], [0.0, 0.88, 1.0, 1.0]],
            }
            eng._anchor = None
            self.grabber.frame = _scene(seed=9, shape=(72, 128))
            # save normalized box in preview -> template from game frame (no crop)
            r = eng.save_character_anchor([0.5, 0.45, 0.65, 0.65])
            self.assertTrue(r["ok"])
            self.assertTrue(r["status"]["configured"])
            self.assertTrue(eng.anchor_status()["configured"])
            st = eng.tick(1.0)
            ca = st["character_anchor"]
            self.assertTrue(ca["configured"])
            self.assertTrue(ca["detected"])
            self.assertTrue(ca["used"])
            self.assertFalse(st["tracker_found"])
            self.assertEqual(st["localization_source"], "character_anchor")
            self.assertEqual(len(ca["screen"]), 2)
            # cleared -> no longer configured / detected
            eng.clear_character_anchor()
            st2 = eng.tick(1.1)
            self.assertFalse(st2["character_anchor"]["configured"])
            self.assertFalse(st2["character_anchor"]["detected"])
            self.assertEqual(st2["localization_source"], "none")
        finally:
            td.cleanup()

    def test_invalid_rect_rejected(self):
        eng = self._make()
        self.grabber.frame = _scene(seed=2, shape=(72, 128))
        with self.assertRaises(ValueError):
            eng.save_character_anchor([0.5, 0.5, 0.51, 0.51])
        with self.assertRaises(ValueError):
            eng.save_character_anchor("bad")
        with self.assertRaises(ValueError):
            eng.save_character_anchor([0.5, 0.45, 0.65, 0.65], standard="unknown")

    def test_hd_snapshot_and_recognition_standard(self):
        eng = self._make()
        td = tempfile.TemporaryDirectory()
        try:
            eng.cfg["character_anchor"] = {
                "template_path": os.path.join(td.name, "ca.png"),
                "meta_path": os.path.join(td.name, "ca.json"),
                "threshold": 0.8, "runner_margin": 0.06, "detect_hz": 100.0,
            }
            eng._anchor = None
            eng._anchor_snapshot = None
            self.grabber.frame = _scene(seed=4, shape=(72, 128))
            snap = eng.capture_anchor_snapshot()
            self.assertTrue(snap["ok"])
            self.assertEqual((snap["width"], snap["height"]), (128, 72))
            self.assertIsNotNone(eng.anchor_snapshot_jpeg())
            r = eng.save_character_anchor([0.5, 0.45, 0.65, 0.65], standard="nameplate")
            self.assertTrue(r["ok"])
            self.assertEqual(r["standard"], "nameplate")
            self.assertEqual(r["status"]["standard"], "nameplate")
            self.assertIsNone(eng._anchor_snapshot)
            res = eng._get_anchor().detect(self.grabber.frame)
            self.assertIsNotNone(res)
            self.assertAlmostEqual(res["screen"][1], float(res["bbox"][1]), places=3)
            r2 = eng.save_character_anchor([0.5, 0.45, 0.65, 0.65], standard="fullbody")
            self.assertTrue(r2["ok"])
            self.assertEqual(r2["standard"], "fullbody")
            self.assertEqual(r2["status"]["standard"], "fullbody")
        finally:
            td.cleanup()


if __name__ == "__main__":
    unittest.main()
