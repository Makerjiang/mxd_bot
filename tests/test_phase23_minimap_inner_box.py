"""Phase 23: minimap inner-box detector must prefer pure-dark canvas over noisy outer window."""
from __future__ import annotations

import unittest

import cv2
import numpy as np

from map_data.minimap_tracker import find_minimap_inner_box


class TestMinimapInnerBox(unittest.TestCase):
    def test_picks_inner_canvas_not_larger_outer_window(self):
        frame = np.full((801, 1375, 3), 120, dtype=np.uint8)
        rng = np.random.default_rng(3)
        # outer window chrome: large mixed-brightness rect, dark fraction ~0.45
        outer = np.where(rng.random((60, 150, 1)) > 0.45, 45, 110).astype(np.uint8)
        frame[28:88, 5:155] = outer
        # inner pure dark minimap canvas (what the tracker actually needs)
        frame[150:268, 8:153] = 24
        box = find_minimap_inner_box(frame)
        self.assertIsNotNone(box)
        x, y, w, h = box
        self.assertLessEqual(abs(x - 8), 2)
        self.assertLessEqual(abs(y - 150), 2)
        self.assertLessEqual(abs(w - 145), 3)
        self.assertLessEqual(abs(h - 118), 3)

    def test_noisy_outer_only_is_rejected(self):
        frame = np.full((801, 1375, 3), 140, dtype=np.uint8)
        rng = np.random.default_rng(5)
        noisy = np.where(rng.random((250, 150, 1)) > 0.55, 40, 150).astype(np.uint8)
        frame[20:270, 5:155] = noisy
        self.assertIsNone(find_minimap_inner_box(frame))


if __name__ == "__main__":
    unittest.main()
