"""Tests for doc 02 facing engine: visual hysteresis, hardware bypass, attack lock and boxes."""
import unittest

import numpy as np

from vision.attack_boxes import compute_attack_boxes
from vision.facing_detector import FacingDetector, FacingTemplateMatcher


class TestFacingVisualArbitration(unittest.TestCase):
    def test_immediate_switch_on_strong_scores(self):
        f = FacingDetector(hysteresis=2)
        self.assertEqual(f.facing, 1)
        # strong left evidence switches in a single frame
        self.assertEqual(f.apply_visual_scores(0.82, 0.55, now=1.0), -1)
        self.assertEqual(f.facing_name, "left")
        self.assertEqual(f.source, "visual_immediate")
        self.assertAlmostEqual(f.confidence, 0.82, places=3)

    def test_soft_evidence_requires_two_frames(self):
        f = FacingDetector(hysteresis=2)
        self.assertEqual(f.apply_visual_scores(0.66, 0.62, now=1.0), 1)  # margin .04 >= .025, < .10
        self.assertEqual(f.apply_visual_scores(0.66, 0.62, now=1.1), -1)
        self.assertEqual(f.source, "visual_hysteresis")

    def test_low_score_or_margin_ignored(self):
        f = FacingDetector(hysteresis=2)
        self.assertEqual(f.apply_visual_scores(0.55, 0.50, now=1.0), 1)
        self.assertEqual(f.apply_visual_scores(0.61, 0.60, now=1.1), 1)  # margin < .025
        self.assertEqual(f.facing_name, "right")

    def test_hardware_keys_bypass_all_channels(self):
        f = FacingDetector(hysteresis=2)
        f.facing = -1
        r = f.update_all(dx=5.0, hw_left=False, hw_right=True, now=1.0)
        self.assertEqual(r["facing"], 1)
        self.assertEqual(r["source"], "hardware")
        self.assertEqual(r["facing_name"], "right")
        self.assertEqual(r["confidence"], 1.0)
        # neither pressed -> falls through to motion
        r2 = f.update_all(dx=-5.0, hw_left=False, hw_right=False, now=1.1)
        self.assertEqual(r2["facing"], 1)
        r3 = f.update_all(dx=-5.0, hw_left=False, hw_right=False, now=1.2)
        self.assertEqual(r3["facing"], -1)
        self.assertEqual(r3["source"], "motion")

    def test_attack_lock_blocks_visual_and_motion(self):
        f = FacingDetector(hysteresis=2)
        f.lock_facing_during_attack("right", duration_sec=0.45, now=10.0)
        r = f.update_all(dx=-9.0, hw_left=True, hw_right=False, now=10.1,
                         frame=np.zeros((4, 4, 3), np.uint8),
                         scorer=lambda fr: (0.99, 0.10))
        self.assertEqual(r["facing"], 1)
        self.assertTrue(r["locked"])
        self.assertEqual(r["source"], "attack_lock")
        # after expiry, visual strong evidence can flip again
        r2 = f.update_all(dx=0.0, now=10.6, frame=np.zeros((4, 4, 3), np.uint8),
                          scorer=lambda fr: (0.95, 0.20))
        self.assertEqual(r2["facing"], -1)
        self.assertFalse(r2["locked"])

    def test_template_matcher_scores(self):
        left = np.tile((np.arange(10) * 25).astype(np.uint8), (10, 1))
        right = left[:, ::-1].copy()
        m = FacingTemplateMatcher(left, right)
        s_left, s_right = m.scores(right)
        self.assertGreater(s_right, 0.95)
        self.assertLess(s_left, 0.5)


class TestAttackBoxes(unittest.TestCase):
    def test_right_facing_boxes(self):
        b = compute_attack_boxes(500.0, 100.0, 1, reach_x=240, behind_x=40,
                                 reach_y_up=140, reach_y_down=140)
        self.assertEqual(b["attack_box"], (460, -40, 280, 280))
        self.assertEqual(b["rear_attack_box"], (260, -40, 280, 280))
        self.assertEqual(b["front_skirmish_box"], (500, 10, 60, 180))
        self.assertEqual(b["rear_skirmish_box"], (440, 10, 60, 180))

    def test_left_facing_boxes_mirror(self):
        b = compute_attack_boxes(500.0, 100.0, -1, reach_x=240, behind_x=40,
                                 reach_y_up=140, reach_y_down=140)
        self.assertEqual(b["attack_box"], (260, -40, 280, 280))
        self.assertEqual(b["rear_attack_box"], (460, -40, 280, 280))
        self.assertEqual(b["front_skirmish_box"], (440, 10, 60, 180))
        self.assertEqual(b["rear_skirmish_box"], (500, 10, 60, 180))


if __name__ == "__main__":
    unittest.main()
