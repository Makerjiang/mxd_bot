"""Doc 02 completeness tests: colour fingerprint, multi-part consensus, disambiguation, MainViewResult."""
from __future__ import annotations

import os
import tempfile
import unittest

import cv2
import numpy as np

from vision.character_anchor import CharacterAnchor, extract_color_fingerprint
from vision.main_view import MainViewResult


def _nameplate(color_bgr, text=True, w=60, h=16):
    img = np.zeros((h, w, 3), np.uint8)
    img[:, :] = color_bgr
    if text:
        cv2.putText(img, "TAG", (4, h - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    return img


class TestDoc02CharacterAnchor(unittest.TestCase):
    def setUp(self):
        self.td = tempfile.TemporaryDirectory()
        self.tpl = os.path.join(self.td.name, "ca.png")
        self.meta = os.path.join(self.td.name, "ca.json")

    def tearDown(self):
        self.td.cleanup()

    def _scene_with_plate(self, plate, at=(100, 60), shape=(120, 220), seed=3):
        rng = np.random.default_rng(seed)
        frame = rng.integers(60, 180, size=(shape[0], shape[1], 3), dtype=np.uint8)
        x, y = at
        h, w = plate.shape[:2]
        frame[y:y + h, x:x + w] = plate
        return frame

    def test_color_fingerprint_extracted_and_saved(self):
        blue = _nameplate((160, 90, 30))
        frame = self._scene_with_plate(blue)
        anchor = CharacterAnchor(self.tpl, self.meta)
        status = anchor.calibrate(frame, (100, 60, blue.shape[1], blue.shape[0]))
        fp = status["color_fingerprint"]
        self.assertIn("h", fp)
        self.assertGreaterEqual(fp["sat_min"], 25)
        self.assertGreaterEqual(fp["val_min"], 35)
        # blue-ish hue in OpenCV HSV ~ 100-115
        self.assertTrue(95 <= fp["h"] <= 125, fp)
        anchor2 = CharacterAnchor(self.tpl, self.meta)
        self.assertEqual(anchor2.color_fingerprint["h"], fp["h"])
        self.assertGreaterEqual(anchor2.status()["parts"], 4)

    def test_multipart_recovers_when_full_nameplate_occluded(self):
        plate = _nameplate((165, 95, 35))
        # make texture inside plate non-flat for sub-parts
        rng = np.random.default_rng(7)
        plate = np.clip(plate.astype(np.int16) + rng.integers(-12, 12, plate.shape), 0, 255).astype(np.uint8)
        frame = self._scene_with_plate(plate)
        anchor = CharacterAnchor(self.tpl, self.meta, threshold=0.80, part_min_score=0.55)
        anchor.calibrate(frame, (100, 60, plate.shape[1], plate.shape[0]))
        # occlude middle 25% of the nameplate (rope/damage digit), full template should fail
        fh, fw = frame.shape[:2]
        occluded = frame.copy()
        ph, pw = plate.shape[:2]
        ox = 100 + pw // 3
        cv2.rectangle(occluded, (ox, 56), (ox + pw // 4, 60 + ph + 4), (180, 180, 180), -1)
        res = anchor.detect(occluded)
        self.assertIsNotNone(res)
        self.assertEqual(res["source"], "character_anchor_parts")
        self.assertGreaterEqual(len(res["parts_used"]), 2)
        self.assertAlmostEqual(res["bbox"][0], 100, delta=3)
        self.assertAlmostEqual(res["bbox"][1], 60, delta=3)
        self.assertGreaterEqual(res["parts_used"].count("left"), 1)

    def test_disambiguation_prefers_matching_colour_and_centre(self):
        own = _nameplate((160, 90, 30), text=False)  # blue plate
        decoy = _nameplate((35, 35, 200), text=False)  # red plate, same shape
        # disambiguate requires full template matching shape; build textured plates
        rng = np.random.default_rng(11)
        own = np.clip(own.astype(np.int16) + rng.integers(-8, 8, own.shape), 0, 255).astype(np.uint8)
        # same luminance structure as own plate but red colour (same shape)
        grey2d = cv2.cvtColor(own, cv2.COLOR_BGR2GRAY)
        decoy_t = cv2.cvtColor(grey2d, cv2.COLOR_GRAY2BGR)
        decoy_t[..., 0] = 30
        decoy_t[..., 1] = 30
        decoy_t[..., 2] = 200
        frame = self._scene_with_plate(own, at=(80, 50))
        # place decoy far from centre as well
        dh, dw = decoy_t.shape[:2]
        frame[80:80 + dh, 10:10 + dw] = decoy_t
        anchor = CharacterAnchor(self.tpl, self.meta, threshold=0.70, runner_margin=0.02)
        anchor.calibrate(frame, (80, 50, own.shape[1], own.shape[0]))
        # corrupt own template match slightly? leave own exact; decoy can't match exact colour
        res = anchor.detect(frame)
        self.assertIsNotNone(res)
        self.assertEqual(res["bbox"][0], 80)
        self.assertTrue(res["source"].startswith("character_anchor"))
        self.assertLess(res["color_mismatch"], 0.8)

    def test_main_view_result_model(self):
        r = MainViewResult()
        self.assertFalse(r.player_found)
        self.assertIsNone(r.player_pos)
        self.assertEqual(r.facing_direction, "right")
        r2 = MainViewResult(player_found=True, player_pos=(10, 20), facing_direction="left",
                            attack_box=(0, 0, 10, 10))
        d = r2.to_dict()
        self.assertTrue(d["player_found"])
        self.assertEqual(d["player_pos"], (10, 20))
        self.assertEqual(d["attack_box"], (0, 0, 10, 10))


if __name__ == "__main__":
    unittest.main()
