"""Phase 11 tests: map title OCR -> map auto-load -> town block + minimap tracker wiring."""
from __future__ import annotations

import json
import unittest
from types import SimpleNamespace

import numpy as np

from map_data.map_loader import MiniMapMeta, load_map
from map_data.map_reader import MapMatch, MapReader
from map_data.minimap_tracker import MiniMapLocalizer
from map_data.ocr_worker import OcrItem
from tests.test_phase7_web import EngineHarness


class FakeMapReader:
    def __init__(self):
        self.matches = {"射手村": [MapMatch(100000000, "射手村", 1.0, raw_title="射手村")]}

    def match_text(self, text):
        return list(self.matches.get(text.strip(), []))


class FakeOcrWorker:
    def __init__(self):
        self.submitted = 0
        self.ready = False
        self.last_img = None

    def submit(self, img):
        self.submitted += 1
        self.last_img = img
        return self.submitted

    def poll(self, job_id):
        if job_id == self.submitted and self.ready:
            return [OcrItem("金银岛", 0.9), OcrItem("射手村", 0.8)]
        return None


class TestMapReaderOverrides(unittest.TestCase):
    def test_name_overrides_enable_match(self):
        r = MapReader("e:/Po/mxd2/data/maps_json", "e:/Po/mxd2/data/map_base",
                      aliases_path="config/map_ocr_aliases.json",
                      name_overrides={100000000: "射手村"})
        hits = r.match_text("射手村")
        self.assertTrue(hits)
        self.assertEqual(hits[0].map_id, 100000000)
        self.assertGreaterEqual(hits[0].score, 0.9)


def _prod_map_cfg() -> dict:
    with open("config/bot_config.json", "r", encoding="utf-8-sig") as fh:
        return json.load(fh)["map_data"]


class TestMapTitleAliases(unittest.TestCase):
    def test_name_overrides_merge_with_map_base_names(self):
        md = load_map(100010000, "e:/Po/mxd2/data/maps_json", "e:/Po/mxd2/data/map_base",
                      name_overrides={100000000: "射手村"})
        self.assertEqual(md.name, "射手村东部小山")
        md2 = load_map(104040000, "e:/Po/mxd2/data/maps_json", "e:/Po/mxd2/data/map_base",
                       name_overrides={100000000: "射手村", 104040000: "射手训练场Ⅰ"})
        self.assertEqual(md2.name, "射手训练场Ⅰ")

    def test_real_ocr_title_variants_match_104040000_not_100010000(self):
        md_cfg = _prod_map_cfg()
        r = MapReader(md_cfg["maps_dir"], md_cfg["map_base_dir"],
                      aliases_path=md_cfg["ocr_aliases"],
                      name_overrides=md_cfg.get("name_overrides"),
                      names_csv=md_cfg.get("map_names_csv"))
        for text in ("射手训练场1", "射手训纺场1", "射手训练场I", "射手训练场 I", "射手训练场Ⅰ"):
            hits = r.match_text(text)
            self.assertTrue(hits, text)
            self.assertEqual(hits[0].map_id, 104040000, text)
            self.assertGreaterEqual(hits[0].score, 0.9)
            self.assertNotIn(100010000, [h.map_id for h in hits], text)
        # 东部小山是另一张图，不能被射手训练场标题匹配到
        east = r.match_text("射手村东部小山")
        self.assertTrue(east)
        self.assertEqual(east[0].map_id, 100010000)

    def test_csv_names_expand_map_name_coverage(self):
        md_cfg = _prod_map_cfg()
        r = MapReader(md_cfg["maps_dir"], md_cfg["map_base_dir"],
                      aliases_path=md_cfg["ocr_aliases"],
                      name_overrides=md_cfg.get("name_overrides"),
                      names_csv=md_cfg.get("map_names_csv"))
        named = sum(1 for v in r._names.values() if v)
        self.assertGreaterEqual(named, 300)
        self.assertEqual(r.match_text("勇士部落")[0].map_id, 102000000)
        self.assertEqual(r.match_text("金银岛"), [])


class TestMinimapCanvasAssets(unittest.TestCase):
    def _load(self):
        md_cfg = _prod_map_cfg()
        return load_map(104040000, md_cfg["maps_dir"], md_cfg["map_base_dir"],
                        name_overrides=md_cfg.get("name_overrides"),
                        minimap_dir=md_cfg.get("minimap_dir"))

    def test_load_canvas_from_mxd_minimap_dir(self):
        md = self._load()
        self.assertIsNotNone(md.minimap)
        self.assertIsNotNone(md.canvas)
        self.assertEqual(md.canvas.shape[:2], (118, 145))
        step = md.minimap.width / md.canvas.shape[1]
        self.assertAlmostEqual(step, 15.98, delta=0.2)

    def test_localize_full_visible_native_roi_uses_canvas_template(self):
        md = self._load()
        loc = MiniMapLocalizer(md.minimap, md.canvas)
        roi = md.canvas[:118, :144].copy()
        roi[80:83, 111:114] = (150, 225, 234)   # real-game pale yellow 3x3 dot at raw scale
        res = loc.locate(roi)
        self.assertTrue(res.found)
        self.assertTrue(res.template_used)
        self.assertFalse(res.scrolled)
        self.assertEqual(res.view_offset, (0, 0))
        exp_wx = (112.0 + 0.5) * md.minimap.width / 145.0 - md.minimap.center_x
        exp_wy = 81.0 * md.minimap.height / 118.0 - md.minimap.center_y
        self.assertAlmostEqual(res.wx, exp_wx, delta=1.0)
        self.assertAlmostEqual(res.wy, exp_wy, delta=1.0)

    def test_scroll_inverse_with_real_wide_map_canvas(self):
        md_cfg = _prod_map_cfg()
        md = load_map(100000000, md_cfg["maps_dir"], md_cfg["map_base_dir"],
                      name_overrides=md_cfg.get("name_overrides"),
                      minimap_dir=md_cfg.get("minimap_dir"),
                      names_csv=md_cfg.get("map_names_csv"))
        self.assertIsNotNone(md.canvas)
        ch, cw = md.canvas.shape[:2]
        vh, vw = ch, min(144, cw)
        self.assertGreater(cw, vw + 20)

        def frame(ox, dot_x):
            roi = md.canvas[0:vh, ox:ox + vw].copy()
            roi[50:53, dot_x:dot_x + 3] = (150, 225, 234)
            return roi

        loc = MiniMapLocalizer(md.minimap, md.canvas)
        r1 = loc.locate(frame(250, 60))
        self.assertTrue(r1.found)
        self.assertTrue(r1.template_used)
        self.assertEqual(r1.view_offset, (250, 0))
        loc.locate(frame(260, 50))
        loc.locate(frame(260, 50))
        r4 = loc.locate(frame(260, 50))
        self.assertTrue(r4.found)
        self.assertTrue(r4.scrolled)
        self.assertEqual(r4.view_offset, (260, 0))
        exp_wx = (260 + 51.0 + 0.5) * md.minimap.width / cw - md.minimap.center_x
        self.assertAlmostEqual(r4.wx, exp_wx, delta=2.0)


class TestRopeSnapInference(EngineHarness):
    def _eng_with_map(self):
        self._make()
        md_cfg = _prod_map_cfg()
        self.eng.map_data = load_map(104040000, md_cfg["maps_dir"], md_cfg["map_base_dir"],
                                     name_overrides=md_cfg.get("name_overrides"),
                                     minimap_dir=md_cfg.get("minimap_dir"),
                                     names_csv=md_cfg.get("map_names_csv"))
        return self.eng

    def test_on_platform_does_not_lock_rope(self):
        eng = self._eng_with_map()
        rope, ladder_id = eng._infer_climb_rope(1271.5, 44.4, 45.0)
        self.assertIsNone(rope)
        self.assertIsNone(ladder_id)

    def test_mid_rope_inferred_and_snap_locks_x(self):
        from map_data.minimap_tracker import snap_world_position
        eng = self._eng_with_map()
        rope, ladder_id = eng._infer_climb_rope(1280.0, -10.0, 45.0)
        self.assertIsNotNone(rope)
        self.assertEqual(ladder_id, 2)
        wx, wy, kind = snap_world_position(1280.0, -10.0, eng.map_data, feet_offset=45.0,
                                           climbing=rope is not None, ladder_id=ladder_id, rope=rope)
        self.assertEqual(kind, "rope")
        self.assertAlmostEqual(wx, 1280.0)
        self.assertAlmostEqual(wy, -10.0)


class TestRuntimeMapWiring(EngineHarness):
    def test_handle_items_real_reader_autoload_from_real_ocr(self):
        self._make()
        md_cfg = _prod_map_cfg()
        self.eng.cfg["map_data"]["name_overrides"] = md_cfg.get("name_overrides") or {}
        self.eng.map_reader = MapReader(md_cfg["maps_dir"], md_cfg["map_base_dir"],
                                        aliases_path=md_cfg["ocr_aliases"],
                                        name_overrides=md_cfg.get("name_overrides"),
                                        names_csv=md_cfg.get("map_names_csv"))
        m = self.eng.handle_map_ocr_items([OcrItem("小地图", 0.63),
                                           OcrItem("金银岛", 0.71),
                                           OcrItem("射手训纺场1", 0.64)])
        self.assertIsNotNone(m)
        self.assertEqual(m.map_id, 104040000)
        self.assertEqual(self.eng.map_id, 104040000)
        self.assertEqual(self.eng.map_name, "射手训练场Ⅰ")
        self.assertEqual(self.eng.map_ocr_source, "ocr")
        self.assertTrue(self.eng.map_tracker_available)
        self.assertIsNotNone(self.eng.tracker)

    def test_handle_items_loads_map_and_blocks_town(self):
        self._make()
        self.eng.cfg["map_data"]["name_overrides"] = {"100000000": "射手村"}
        self.eng.map_reader = FakeMapReader()
        m = self.eng.handle_map_ocr_items([OcrItem("金银岛", 0.9), OcrItem("射手村", 0.8)])
        self.assertIsNotNone(m)
        self.assertEqual(m.map_id, 100000000)
        self.assertEqual(self.eng.map_id, 100000000)
        self.assertEqual(self.eng.map_name, "射手村")
        self.assertEqual(self.eng.map_ocr_text, "射手村")
        self.assertEqual(self.eng.map_ocr_source, "ocr")
        self.assertTrue(self.eng.map_data.is_town)
        # no minimap canvas in external assets -> fallback viewport tracker still wired
        self.assertTrue(self.eng.map_tracker_available)
        self.assertIsNotNone(self.eng.tracker)
        self.assertIsNone(self.eng.map_data.canvas)
        # town gate now blocks targets based on real MapData.is_town
        st = self.eng.tick(1.0)
        self.assertTrue(st["is_town"])
        self.assertTrue(st["target_blocked"])
        self.assertEqual(st["target_block_reason"], "town")
        self.assertTrue(any("识别地图标题" in line for line in self.eng.logs()))

    def test_background_ocr_schedule_loads_map(self):
        self._make()
        self.eng.cfg["map_data"]["name_overrides"] = {"100000000": "射手村"}
        self.eng.cfg["map_data"]["ocr_interval_s"] = 5.0
        self.eng.map_reader = FakeMapReader()
        worker = FakeOcrWorker()
        self.eng.ocr_worker = worker
        self.eng._map_ocr_next = 0.0
        r1 = self.eng.tick(1.0)
        self.assertEqual(worker.submitted, 1)
        self.assertIsNotNone(worker.last_img)
        # crop was 3x upscaled ROI
        fh, fw = 72, 128
        exp_w = int((0.35 - 0.0) * fw) * 3
        self.assertEqual(worker.last_img.shape[1], exp_w)
        self.assertEqual(r1["map_id"], 0)
        # OCR finishes -> next tick consumes and loads map
        worker.ready = True
        r2 = self.eng.tick(1.1)
        self.assertEqual(r2["map_id"], 100000000)
        self.assertEqual(r2["map_source"], "ocr")
        self.assertEqual(worker.submitted, 1)
        # no resubmit before interval
        self.eng.tick(1.2)
        self.assertEqual(worker.submitted, 1)

    def test_tracker_setup_with_canvas_and_observe(self):
        self._make()
        meta = MiniMapMeta(width=20, height=20, center_x=0.0, center_y=0.0, magnification=3)
        canvas = np.zeros((20, 20, 3), dtype=np.uint8)
        md = SimpleNamespace(minimap=meta, canvas=canvas, name="测试地图", map_id=1)
        self.eng.cfg["minimap"] = {"rect_norm": [0.0, 0.0, 1.0, 1.0], "observe_hz": 10.0}
        self.eng._setup_tracker(md)
        self.assertTrue(self.eng.map_tracker_available)
        self.assertIsNotNone(self.eng.tracker)
        r = self.eng.tick(1.0)
        self.assertEqual(r["map_id"], 0)          # tracker setup alone doesn't change map fields
        self.assertFalse(r["tracker_found"])
        ov = r["minimap_overlay"]
        self.assertEqual(ov["box_norm"], [0.0, 0.0, 1.0, 1.0])
        self.assertFalse(ov["found"])
        self.assertIsInstance(ov["other_players"], list)
        self.assertIsInstance(ov["portals"], list)
        # real engine map fields reflect md loaded via apply_map_data normally; position is finite
        self.assertTrue(isinstance(r["position"], list))

    def test_no_match_keeps_map(self):
        self._make()
        self.eng.map_reader = FakeMapReader()
        self.assertIsNone(self.eng.handle_map_ocr_items([OcrItem("金银岛", 0.9)]))
        self.assertEqual(self.eng.map_id, 0)
        self.assertEqual(self.eng.map_ocr_text, "金银岛")


if __name__ == "__main__":
    unittest.main()
