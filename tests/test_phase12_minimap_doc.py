"""Phase 12 tests: implementation of 01_小地图定位与世界坐标解算.md."""
from __future__ import annotations

import base64
import json
import os
import tempfile
import unittest

import cv2
import numpy as np

from map_data.map_loader import (Foothold, MapData, MiniMapMeta, Rope, load_map)
from map_data.minimap_tracker import (InputAwareHorizontalKalman, MiniMapLocalizer,
                                      MiniMapTracker, find_minimap_inner_box,
                                      snap_world_position)


class TestMinimapDoc(unittest.TestCase):
    def test_decode_base64_canvas_from_json(self):
        img = np.zeros((30, 20, 3), dtype=np.uint8)
        img[:] = (30, 30, 30)
        ok, buf = cv2.imencode(".png", img)
        self.assertTrue(ok)
        b64 = base64.b64encode(buf.tobytes()).decode("ascii")
        with tempfile.TemporaryDirectory() as td:
            with open(os.path.join(td, "777.json"), "w", encoding="utf-8") as fh:
                json.dump({
                    "mapId": 777, "footholds": {}, "ladderRopes": [], "portals": [], "mobs": [],
                    "miniMap": {"width": 200, "height": 300, "centerX": 10, "centerY": 20,
                                "magnification": 4, "canvas": "data:image/png;base64," + b64},
                }, fh)
            md = load_map(777, td, None)
            self.assertIsNotNone(md.canvas)
            self.assertEqual(md.canvas.shape[:2], (30, 20))

    def test_find_minimap_inner_box_synthetic(self):
        frame = np.zeros((600, 800, 3), dtype=np.uint8)
        frame[:] = (180, 80, 20)
        # white title band + silver panel + dark inner canvas
        cv2.rectangle(frame, (5, 60), (205, 205), (210, 210, 210), -1)
        cv2.rectangle(frame, (10, 70), (190, 190), (25, 25, 28), -1)
        for y in range(80, 190, 12):
            cv2.line(frame, (15, y), (185, y), (45, 45, 45), 1)
        box = find_minimap_inner_box(frame)
        self.assertIsNotNone(box)
        x, y, w, h = box
        self.assertLessEqual(x, 16)
        self.assertGreaterEqual(x, 4)
        self.assertLessEqual(y, 80)
        self.assertGreaterEqual(y, 62)
        self.assertGreater(w, 160)
        self.assertLess(w, 195)
        self.assertGreater(h, 100)
        self.assertLess(h, 130)

    def test_no_canvas_fallback_mapping(self):
        meta = MiniMapMeta(width=200, height=100, center_x=100.0, center_y=50.0, magnification=4)
        loc = MiniMapLocalizer(meta, None)
        roi = np.zeros((50, 100, 3), dtype=np.uint8)
        roi[:] = (40, 40, 40)
        cv2.circle(roi, (25, 10), 3, (0, 255, 255), -1)
        res = loc.locate(roi)
        self.assertTrue(res.found)
        self.assertFalse(res.template_used)
        # canvas_w = visible_w=100, canvas_h=visible_h=50
        self.assertAlmostEqual(res.wx, 25 * 200 / 100 - 100, delta=2.0)
        self.assertAlmostEqual(res.wy, 10 * 100 / 50 - 50, delta=2.0)

    def test_canvas_mapping_with_full_visible(self):
        canvas = np.zeros((50, 100, 3), dtype=np.uint8)
        canvas[:] = (40, 40, 40)
        meta = MiniMapMeta(width=200, height=100, center_x=100.0, center_y=50.0, magnification=4)
        loc = MiniMapLocalizer(meta, canvas)
        roi = canvas.copy()
        cv2.circle(roi, (30, 20), 3, (0, 255, 255), -1)
        res = loc.locate(roi)
        self.assertTrue(res.found)
        self.assertTrue(res.template_used)
        self.assertEqual(res.view_offset, (0, 0))
        self.assertAlmostEqual(res.wx, 30 * 200 / 100 - 100, delta=2.0)
        self.assertAlmostEqual(res.wy, 20 * 100 / 50 - 50, delta=2.0)
        self.assertGreater(res.measurement_step_x, 1.0)

    def test_red_players_and_portal_blue_extracted(self):
        canvas = np.zeros((50, 100, 3), dtype=np.uint8)
        canvas[:] = (40, 40, 40)
        meta = MiniMapMeta(width=100, height=50, center_x=0, center_y=0, magnification=4)
        loc = MiniMapLocalizer(meta, canvas)
        roi = canvas.copy()
        cv2.circle(roi, (30, 20), 3, (0, 255, 255), -1)    # yellow player
        cv2.circle(roi, (70, 30), 2, (0, 0, 255), -1)      # red other player (BGR)
        cv2.circle(roi, (80, 10), 3, (255, 180, 0), -1)    # blue portal (BGR)
        res = loc.locate(roi)
        self.assertTrue(res.found)
        self.assertTrue(res.other_players)
        self.assertTrue(any(abs(p[0] - 70) <= 2 and abs(p[1] - 30) <= 2 for p in res.other_players))
        self.assertTrue(res.portals)
        self.assertTrue(any(abs(p[0] - 80) <= 2 and abs(p[1] - 10) <= 2 for p in res.portals))

    def test_small_pale_yellow_dot_real_size(self):
        # real game minimap canvas is small: player dot core can be a 3x3 pale-yellow blob
        canvas = np.full((78, 95, 3), 45, dtype=np.uint8)
        meta = MiniMapMeta(width=950, height=780, center_x=0, center_y=0, magnification=4)
        loc = MiniMapLocalizer(meta, canvas)
        roi = canvas.copy()
        roi[54:57, 73:76] = (150, 225, 234)   # BGR pale yellow core, 3x3
        res = loc.locate(roi)
        self.assertTrue(res.found)
        self.assertEqual(res.pixel_pos, (74, 55))
        self.assertGreater(res.confidence, 0.5)

    def test_input_aware_kalman_quantized(self):
        k = InputAwareHorizontalKalman(v_max=125.0, measurement_step_px=32.0)
        k.reanchor(100.0)
        # inside interval -> no move
        k.update_quantized(108.0, now=1.0)
        self.assertAlmostEqual(k.x, 100.0, places=6)
        # prediction ahead of interval: corrected and projected to nearest edge
        k.x = 125.0
        k.update_quantized(100.0, now=1.05)
        self.assertAlmostEqual(k.x, 116.0, places=5)
        # huge innovation -> reanchor and clear velocity
        k.v = 50.0
        k.x = 220.0
        k.update_quantized(100.0, now=1.1)
        self.assertAlmostEqual(k.x, 100.0, places=6)
        self.assertEqual(k.v, 0.0)
        # push accelerates up to vmax; release drags; stable stop clears v after 150ms
        k.reanchor(0.0)
        k.predict(0.10, dir_cmd=1)
        self.assertGreater(k.v, 0.0)
        self.assertLessEqual(k.v, 125.0)
        self.assertGreater(k.x, 0.0)
        k.predict(0.2, dir_cmd=0)
        k.update_quantized(k.x, now=2.0, dir_cmd=0)
        k.v = 30.0
        k.update_quantized(k.x, now=2.2, dir_cmd=0)
        self.assertEqual(k.v, 0.0)

    def test_tracker_uses_raw_y_and_filtered_x(self):
        canvas = np.zeros((60, 80, 3), dtype=np.uint8)
        canvas[:] = (35, 35, 35)
        meta = MiniMapMeta(width=80, height=60, center_x=0, center_y=0, magnification=4)
        tr = MiniMapTracker(meta, canvas, walk_speed=125.0)
        roi = canvas.copy()
        cv2.circle(roi, (30, 20), 3, (0, 255, 255), -1)
        res = tr.observe(roi, now=1.0)
        self.assertTrue(res.found)
        st = tr.step(0.0, dir_cmd=0, now=1.0)
        self.assertTrue(st.found)
        self.assertAlmostEqual(st.wy, res.wy, places=6)
        self.assertAlmostEqual(st.wx, res.wx, places=6)

    def test_snap_platform_and_rope(self):
        md = MapData(map_id=1,
                     footholds=[Foothold(id=1, x1=0, y1=100, x2=200, y2=100)],
                     ropes=[Rope(id=7, x=60, y1=10, y2=120, is_ladder=True)])
        x, y, kind = snap_world_position(50.0, 50.0, md, feet_offset=45.0)
        self.assertEqual(kind, "platform")
        self.assertEqual(x, 50.0)        # X never snapped to platform center
        self.assertAlmostEqual(y, 55.0)  # 100 - 45
        x2, y2, kind2 = snap_world_position(62.0, 80.0, md, climbing=True, ladder_id=7)
        self.assertEqual(kind2, "rope")
        self.assertEqual(x2, 60.0)
        self.assertAlmostEqual(y2, 80.0)
        x3, y3, kind3 = snap_world_position(62.0, 200.0, md, climbing=True, ladder_id=7)
        self.assertEqual(kind3, "rope")
        self.assertAlmostEqual(y3, 120.0)


if __name__ == "__main__":
    unittest.main()
