"""Phase 2 tests: map loader, title OCR normalization/fuzzy match, minimap math & tracker."""
from __future__ import annotations

import json
import os
import tempfile
import unittest

import cv2
import numpy as np

from map_data.map_loader import (MiniMapMeta, list_maps, load_map)
from map_data.map_reader import (MapReader, clamp_title_roi, normalize_title)
from map_data.minimap_tracker import (Kalman1D, MiniMapLocalizer, MiniMapTracker,
                                      half_up, native_from_world, scaled_minimap_size,
                                      world_from_native)
from map_data.ocr_worker import OcrWorker

MAPS_DIR = r"e:/Po/mxd2/data/maps_json"
BASE_DIR = r"e:/Po/mxd2/data/map_base"
ALIASES = r"config/map_ocr_aliases.json"


def _yellow_canvas(w=64, h=64):
    img = np.full((h, w, 3), 40, dtype=np.uint8)
    cv2.rectangle(img, (2, 2), (14, 14), (0, 220, 220), -1)   # static yellow sandstone tile
    cv2.circle(img, (50, 50), 3, (0, 230, 230), -1)           # static NPC quest bulb
    return img


class TestMapLoader(unittest.TestCase):
    def test_load_real_maps(self):
        md = load_map(100010000, MAPS_DIR, BASE_DIR)
        self.assertEqual(md.map_id, 100010000)
        self.assertEqual(md.name, "射手村东部小山")
        self.assertGreater(len(md.footholds), 10)
        self.assertGreater(len(md.mobs), 0)
        self.assertGreater(len(md.portals), 0)
        self.assertIsNotNone(md.minimap)
        self.assertGreater(md.minimap.magnification, 0)
        # ropes sorted by top y then id
        tops = [(r.top_y, r.id) for r in md.ropes]
        self.assertEqual(tops, sorted(tops))

        md2 = load_map(102000000, MAPS_DIR, BASE_DIR)
        self.assertEqual(md2.name, "勇士部落")
        self.assertEqual(len(md2.footholds), 530)
        self.assertEqual((md2.minimap.width, md2.minimap.height, md2.minimap.magnification),
                         (3378, 3138, 4))
        self.assertTrue(md2.is_town)

    def test_list_maps_and_external_dirs(self):
        maps = list_maps(MAPS_DIR, BASE_DIR)
        self.assertEqual(maps[102000000], "勇士部落")
        with tempfile.TemporaryDirectory() as td:
            mdir = os.path.join(td, "maps")
            bdir = os.path.join(td, "base")
            os.makedirs(mdir)
            os.makedirs(os.path.join(bdir, "123456_测试地图"))
            with open(os.path.join(mdir, "123456.json"), "w", encoding="utf-8") as fh:
                json.dump({"mapId": 123456, "footholds": {"1": {"id": 1, "x1": 0, "y1": 0,
                                                                "x2": 10, "y2": 0}},
                           "ladderRopes": [], "portals": [], "mobs": []}, fh)
            md = load_map(123456, mdir, bdir)
            self.assertEqual(md.name, "测试地图")
            self.assertEqual(len(md.footholds), 1)
            self.assertIsNone(md.minimap)


class TestMapReader(unittest.TestCase):
    def test_roman_normalization_and_fuzzy(self):
        with open(ALIASES, "r", encoding="utf-8") as fh:
            cfg = json.load(fh)
        self.assertEqual(normalize_title("野猪的领土II", cfg), "野猪的领土2")
        self.assertEqual(normalize_title("野猪的领土Ⅱ", cfg), "野猪的领土2")
        self.assertEqual(normalize_title("射手村训练场l", cfg), "射手村训练场1")
        self.assertEqual(normalize_title("勇士部落  ", cfg), "勇士部落")
        # pure latin names unaffected by roman conversion
        self.assertEqual(normalize_title("Map I", {}), "MapI")

        reader = MapReader(MAPS_DIR, BASE_DIR, ALIASES)
        cands = reader.match_text("野猪的领土II")
        self.assertTrue(cands)
        self.assertEqual(cands[0].map_id, 101030001)
        cands2 = reader.match_text("勇士部洛")
        self.assertTrue(cands2)
        self.assertEqual(cands2[0].map_id, 102000000)
        self.assertGreater(cands2[0].score, 0.6)

    def test_alias_mapping(self):
        cfg = {"aliases": {"老地图别名": "勇者部落"}}
        self.assertEqual(normalize_title("老地图别名", cfg), "勇者部落")
        self.assertEqual(normalize_title("勇者部落", cfg), "勇者部落")

    def test_clamp_title_roi(self):
        self.assertEqual(clamp_title_roi((1080, 1920), (0.0, 0.0, 0.35, 0.06)), (0, 0, 672, 64))
        x1, y1, x2, y2 = clamp_title_roi((720, 1280), (0.9, 0.95, 1.4, 1.3))
        self.assertTrue(0 <= x1 < x2 <= 1280 and 0 <= y1 < y2 <= 720)
        x1, y1, x2, y2 = clamp_title_roi((720, 1280), (-50, -20, 200, 90))
        self.assertEqual((x1, y1, x2, y2), (0, 0, 200, 90))

    def test_identify_and_canvas_disambiguation(self):
        reader = MapReader(MAPS_DIR, BASE_DIR, ALIASES)
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        m = reader.identify(frame, ocr_fn=lambda crop: [{"text": "勇士部落", "score": 0.95}])
        self.assertIsNotNone(m)
        self.assertEqual(m.map_id, 102000000)

        with tempfile.TemporaryDirectory() as td:
            mdir = os.path.join(td, "maps")
            os.makedirs(mdir)
            for mid in (111, 222):
                with open(os.path.join(mdir, f"{mid}.json"), "w", encoding="utf-8") as fh:
                    json.dump({"mapId": mid, "footholds": {}, "ladderRopes": [],
                               "portals": [], "mobs": []}, fh)
            r = MapReader(mdir, None, None)
            r._names = {111: "试炼洞穴甲", 222: "试炼洞穴乙"}
            from map_data.map_reader import normalize_title as nt
            r._norm_names = {111: nt("试炼洞穴甲", {}), 222: nt("试炼洞穴乙", {})}
            m2 = r.identify_text("试炼洞穴", canvas_scorer=lambda mid: 0.9 if mid == 222 else 0.1)
            self.assertIsNotNone(m2)
            self.assertEqual(m2.map_id, 222)
            self.assertEqual(m2.method, "ocr+canvas")

    def test_read_title_picks_best_score(self):
        reader = MapReader(MAPS_DIR, BASE_DIR, ALIASES)
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        title = reader.read_title(frame, ocr_fn=lambda crop: [("噪声", 0.2), ("勇士部落", 0.9)])
        self.assertEqual(title, "勇士部落")


class TestOcrWorker(unittest.TestCase):
    def test_submit_poll_with_fake_engine(self):
        from map_data.ocr_worker import OcrItem
        worker = OcrWorker(engine_factory=lambda: (lambda img: [OcrItem("测试", 0.8)]),
                           max_pending=1).start()
        self.addCleanup(worker.stop)
        img = np.zeros((20, 60, 3), dtype=np.uint8)
        jid = worker.submit(img)
        self.assertIsNotNone(jid)
        deadline = __import__("time").monotonic() + 2.0
        res = None
        while __import__("time").monotonic() < deadline:
            res = worker.poll(jid)
            if res is not None:
                break
            __import__("time").sleep(0.01)
        self.assertIsNotNone(res)
        self.assertEqual(res[0].text, "测试")
        self.assertIsNone(worker.submit(None))


class TestMiniMapMath(unittest.TestCase):
    def test_half_up_scaling(self):
        self.assertEqual(half_up(2.5), 3)
        self.assertEqual(half_up(3.5), 4)
        self.assertEqual(half_up(10.5), 11)     # n % 4 == 3 canvas under 1.5x dpi (round() would give 10)
        self.assertNotEqual(half_up(10.5), round(10.5))
        meta = MiniMapMeta(width=7, height=11, center_x=0, center_y=0, magnification=0)
        self.assertEqual(scaled_minimap_size(meta, 1.5), (11, 17))

    def test_world_inversion_2_pow_mag(self):
        meta = MiniMapMeta(width=64, height=64, center_x=120.0, center_y=300.0, magnification=2)
        wx, wy = world_from_native(meta, 10.0, 20.0)
        self.assertAlmostEqual(wx, (10.0 + 0.5) * 4 - 120.0)
        self.assertAlmostEqual(wy, 20.0 * 4 - 300.0)
        nx, ny = native_from_world(meta, wx, wy)
        self.assertAlmostEqual(nx, 10.0, places=6)
        self.assertAlmostEqual(ny, 20.0, places=6)

    def test_kalman_smoothing(self):
        k = Kalman1D(x=0.0)
        k.update(10.0)
        self.assertLess(k.x, 10.0)
        self.assertGreater(k.x, 0.0)


class TestMiniMapLocalizer(unittest.TestCase):
    def _meta(self, w=64, h=64, mag=0):
        return MiniMapMeta(width=w, height=h, center_x=0.0, center_y=0.0, magnification=mag)

    def test_dot_located_and_static_yellow_rejected(self):
        canvas = _yellow_canvas()
        loc = MiniMapLocalizer(self._meta(), canvas, dpi_scale=1.0)
        # no dynamic dot: static yellow tile + NPC bulb rejected
        roi = canvas.copy()
        self.assertFalse(loc.locate(roi).found)
        # draw player yellow dot
        cv2.circle(roi, (30, 25), 3, (0, 255, 255), -1)
        res = loc.locate(roi)
        self.assertTrue(res.found)
        self.assertAlmostEqual(res.native_x, 30.0, delta=1.0)
        self.assertAlmostEqual(res.native_y, 25.0, delta=1.0)
        # doc mapping: world = (canvas_x + 0.5) * meta.width / canvas_w - centerX
        self.assertAlmostEqual(res.wx, (res.native_x + 0.5) * 64 / 64 - 0.0, places=4)
        self.assertGreater(res.confidence, 0.2)

    def test_mag2_world_coords(self):
        canvas = _yellow_canvas()
        meta = MiniMapMeta(width=64, height=64, center_x=120.0, center_y=300.0, magnification=2)
        loc = MiniMapLocalizer(meta, canvas, dpi_scale=1.0)
        roi = canvas.copy()
        cv2.circle(roi, (30, 25), 3, (0, 255, 255), -1)
        res = loc.locate(roi)
        self.assertTrue(res.found)
        # canvas_w=64, meta.width=64, centerX=120 -> wx = 30*64/64 - 120
        self.assertAlmostEqual(res.wx, 30.0 * 64 / 64 - 120.0, delta=4.5)
        self.assertAlmostEqual(res.wy, 25.0 * 64 / 64 - 300.0, delta=4.5)

    def test_border_frame_rejected(self):
        canvas = _yellow_canvas()
        loc = MiniMapLocalizer(self._meta(), canvas, dpi_scale=1.0)
        roi = canvas.copy()
        roi[0, :, :] = (0, 255, 255)      # bright antialiased frame touching border
        roi[-1, :, :] = (0, 255, 255)
        self.assertFalse(loc.locate(roi).found)

    def test_scroll_consensus(self):
        rng = np.random.default_rng(0)
        canvas = rng.integers(0, 120, (60, 80, 3), dtype=np.uint8)
        cv2.circle(canvas, (5, 5), 4, (0, 0, 0), -1)
        for y in range(0, 60, 6):
            canvas[y, :, :] = 200
        meta = MiniMapMeta(width=80, height=60, center_x=0.0, center_y=0.0, magnification=0)
        loc = MiniMapLocalizer(meta, canvas, dpi_scale=1.0, scroll_consensus_frames=3)
        vh, vw = 30, 40

        def view(ox, oy, dx, dy):
            v = canvas[oy:oy + vh, ox:ox + vw].copy()
            cv2.circle(v, (dx, dy), 3, (0, 255, 255), -1)
            return v

        r0 = loc.locate(view(0, 0, 20, 15))
        self.assertTrue(r0.found)
        self.assertEqual(r0.view_offset, (0, 0))
        self.assertFalse(r0.scrolled)
        # jump to offset (30, 20): first two frames stay at committed offset, third accepts
        r1 = loc.locate(view(30, 20, 20, 15))
        self.assertEqual(r1.view_offset, (0, 0))
        self.assertFalse(r1.scrolled)
        r2 = loc.locate(view(30, 20, 20, 15))
        self.assertEqual(r2.view_offset, (0, 0))
        r3 = loc.locate(view(30, 20, 20, 15))
        self.assertEqual(r3.view_offset, (30, 20))
        self.assertTrue(r3.scrolled)
        self.assertTrue(r3.found)


class TestMiniMapTracker(unittest.TestCase):
    def _meta(self):
        return MiniMapMeta(width=64, height=64, center_x=0.0, center_y=0.0, magnification=0)

    def _tracker(self):
        canvas = _yellow_canvas()
        return MiniMapTracker(self._meta(), canvas, walk_speed=125.0, dpi_scale=1.0)

    def _roi(self, canvas, x, y):
        roi = canvas.copy()
        cv2.circle(roi, (x, y), 3, (0, 255, 255), -1)
        return roi

    def test_observe_step_and_tap_impulse(self):
        canvas = _yellow_canvas()
        tr = self._tracker()
        t0 = 100.0
        res = tr.observe(self._roi(canvas, 10, 20), now=t0)
        self.assertTrue(res.found)
        st = tr.step(dt=0.0, dir_cmd=0, now=t0)
        self.assertAlmostEqual(st.wx, res.wx, places=6)
        x0 = st.wx
        st1 = tr.step(dt=0.05, dir_cmd=1, now=t0 + 2.0)     # observation stale -> pure prediction
        self.assertGreater(st1.vx, 0.0)
        self.assertGreater(st1.wx, x0)
        st2 = tr.step(dt=0.0, dir_cmd=1, tap_impulse_s=0.04, now=t0 + 2.0)
        self.assertAlmostEqual(st2.wx - st1.wx, 0.04 * 125.0, places=4)

    def test_rope_anchor(self):
        canvas = _yellow_canvas()
        tr = self._tracker()
        t0 = 50.0
        res = tr.observe(self._roi(canvas, 10, 20), now=t0)   # raw wx = 10.5 (half-cell centered)
        self.assertAlmostEqual(res.wx, 10.5, places=6)
        st = tr.step(dt=0.016, dir_cmd=0, exec_state="EXEC_CLIMB", ladder_id=7,
                     rope_x=10.0, now=t0)
        self.assertTrue(st.anchored_rope)
        self.assertEqual(st.wx, 10.0)
        self.assertEqual(st.vx, 0.0)
        # far rope -> no anchor
        tr2 = self._tracker()
        tr2.observe(self._roi(canvas, 10, 20), now=t0)
        st2 = tr2.step(dt=0.016, dir_cmd=0, exec_state="EXEC_CLIMB", ladder_id=7,
                       rope_x=40.0, now=t0)
        self.assertFalse(st2.anchored_rope)
        # not climbing -> no anchor
        tr3 = self._tracker()
        tr3.observe(self._roi(canvas, 10, 20), now=t0)
        st3 = tr3.step(dt=0.016, dir_cmd=1, exec_state="WALK", rope_x=10.0, now=t0)
        self.assertFalse(st3.anchored_rope)

    def test_reset_transient_on_resume(self):
        canvas = _yellow_canvas()
        tr = self._tracker()
        tr.observe(self._roi(canvas, 10, 20), now=1.0)
        tr.step(dt=0.05, dir_cmd=1, now=1.0)
        self.assertNotEqual(tr.kx.v, 0.0)
        tr.reset_transient_on_resume()
        self.assertEqual(tr.kx.v, 0.0)


if __name__ == "__main__":
    unittest.main()
