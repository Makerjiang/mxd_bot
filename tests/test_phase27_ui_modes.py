import json
import random
import unittest
from pathlib import Path

import cv2

from combat.attack_skills import AttackSkill, select_skill, skill_to_config, skills_from_config
from combat.combat_engine import CombatEngine
from vision.character_anchor import CharacterAnchor


class _FakeActions:
    def __init__(self):
        self.keys = {"attack": "ctrl", "hp_pot": "end", "mp_pot": "pgdn", "skill_2": "shift", "skill_3": "e"}
        self.ops = []
        self.held = set()
        self.override_active = False

    def key_down(self, key, bypass=False):
        self.ops.append(("key_down", key))
        self.held.add(key)

    def key_up(self, key, bypass=False):
        self.ops.append(("key_up", key))
        self.held.discard(key)

    def tap_key(self, key, duration_s=0.05, bypass=False):
        self.ops.append(("tap_key", key, duration_s))

    def move_dir(self, direction, bypass=False):
        self.ops.append(("move_dir", direction))
        if direction:
            self.held.add(direction)
        else:
            self.held.discard("left")
            self.held.discard("right")

    def held_keys(self):
        return tuple(sorted(self.held))


class _Obj:
    def __init__(self, oid, cx, cy=300.0, y2=310.0, label="mob"):
        self.id = oid
        self.cx = cx
        self.cy = cy
        self.y2 = y2
        self.label = label
        self.is_fresh = True


class TestCharacterAnchorScaling(unittest.TestCase):
    def test_active_for_frame_scales_same_aspect_and_rejects_aspect_change(self):
        root = Path(__file__).resolve().parents[1]
        anc = CharacterAnchor(root / "data" / "character_anchor.png",
                              root / "data" / "character_anchor.json")
        if anc.template is None:
            self.skipTest("no anchor template configured")
        fh, fw = anc.meta.get("frame_size", [anc.template.shape[0], anc.template.shape[1]])
        same = anc._active_for_frame(int(fh), int(fw))
        self.assertIsNotNone(same)
        self.assertFalse(same["scaled"])
        # 同宽高比不同分辨率（例如本机窗口模式换电脑）应缩放模板而不是直接失效
        scaled = anc._active_for_frame(int(round(fh * 0.75)), int(round(fw * 0.75)))
        self.assertIsNotNone(scaled)
        self.assertTrue(scaled["scaled"])
        self.assertAlmostEqual(scaled["tpl"].shape[1], anc.template.shape[1] * 0.75, delta=2)
        # 宽高比明显变化的画幅必须拒绝，避免误匹配
        self.assertIsNone(anc._active_for_frame(180, 80))


class TestLocalCaptureCoordinateMapping(unittest.TestCase):
    def test_combat_world_objects_use_current_capture_resolution(self):
        import numpy as np
        from types import SimpleNamespace
        from web.runtime_engine import RuntimeEngine

        rt = RuntimeEngine.__new__(RuntimeEngine)
        rt.cfg = {"minimap": {"feet_offset": 56.0}, "combat": {}}
        rt.character_anchor_screen = (640.0, 360.0)
        rt.character_anchor_detected = True
        rt.wx, rt.wy = 0.0, 0.0
        rt.raw_capture_size = [1280, 720]
        rt.raw_size = [1280, 720]
        rt.crop_norm = None

        class _Anchor:
            meta = {"frame_size": [801, 1375], "standard": "nameplate"}

        rt._get_anchor = lambda: _Anchor()
        game_frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        obj = SimpleNamespace(id=1, cx=700.0, cy=380.0, y2=400.0, x1=690.0, x2=710.0,
                              width=20.0, height=40.0, conf=0.9, label="mob", age=0.0,
                              first_seen=0.0, source="yolo", is_fresh=True)
        out, py_feet = rt._combat_world_objects([obj], game_frame)
        self.assertEqual(len(out), 1)
        o = out[0]
        # 当前本机窗口宽 1280，角色锚点 x=640，怪物 x=700 => 世界相对距离就是 60px
        self.assertAlmostEqual((o.x1 + o.x2) / 2.0, 60.0, places=2)
        self.assertAlmostEqual(o.x2 - o.x1, 20.0, places=2)
        # 世界脚底基准 wy(0)+feet(56)=56；屏幕 y 差 400-360=40，换算后世界 dy=+40
        self.assertAlmostEqual(py_feet, 56.0, places=2)
        self.assertAlmostEqual(o.y2, 96.0, places=2)


class TestSkillListAndKinds(unittest.TestCase):
    def test_skill_list_roundtrip_and_kind_selection(self):
        cfg = {"skills": [
            {"name": "s1", "key": "attack", "kind": "single", "reach_x": 95},
            {"name": "g1", "key": "skill_2", "kind": "aoe", "reach_x": 170, "min_targets": 2, "priority": 10},
            {"name": "aux1", "key": "end", "kind": "support", "interval_s": 10},
            {"name": "aux2", "key": "pgdn", "kind": "support", "interval_s": 20},
        ]}
        skills = skills_from_config(cfg)
        self.assertEqual([s.kind for s in skills], ["single", "aoe", "support", "support"])
        self.assertEqual(len([s for s in skills if s.is_support]), 2)
        # 多怪触发群攻，单怪使用单体攻击
        two = select_skill(skills, [(40, 0), (60, 0)], facing=1)
        one = select_skill(skills, [(40, 0)], facing=1)
        self.assertEqual(two.name, "g1")
        self.assertEqual(one.name, "s1")
        # 序列化后保持类型与触发数量
        back = skills_from_config({"skills": [skill_to_config(s) for s in skills]})
        self.assertEqual([s.kind for s in back], ["single", "aoe", "support", "support"])
        self.assertEqual(back[1].min_targets, 2)

    def test_multiple_support_skills_independent_intervals(self):
        actions = _FakeActions()
        cfg = {"auto_combat": True, "skills": [
            {"name": "s1", "key": "attack", "kind": "single", "reach_x": 95, "cast_lock_ms": 100},
            {"name": "aux1", "key": "end", "kind": "support", "interval_s": 1.0, "cast_lock_ms": 100},
            {"name": "aux2", "key": "pgdn", "kind": "support", "interval_s": 2.0, "cast_lock_ms": 100},
        ]}
        eng = CombatEngine(actions, cfg, rng=random.Random(1))
        r1 = eng.tick(0.0, 100, 300, [])
        self.assertTrue(r1.get("support"))
        self.assertEqual(r1.get("skill"), "aux1")
        r2 = eng.tick(0.2, 100, 300, [])
        self.assertTrue(r2.get("support"))
        self.assertEqual(r2.get("skill"), "aux2")
        self.assertFalse(eng.tick(0.5, 100, 300, []).get("support"))
        r3 = eng.tick(1.1, 100, 300, [])
        self.assertTrue(r3.get("support"))
        self.assertEqual(r3.get("skill"), "aux1")
        r4 = eng.tick(2.2, 100, 300, [])
        self.assertTrue(r4.get("support"))
        self.assertEqual(r4.get("skill"), "aux1")
        r5 = eng.tick(2.4, 100, 300, [])
        self.assertTrue(r5.get("support"))
        self.assertEqual(r5.get("skill"), "aux2")

    def test_platform_bounds_blocks_walk_chase_at_edge(self):
        actions = _FakeActions()
        cfg = {"auto_combat": True, "sweeps": 0, "walk_chase": True, "skills": [
            {"name": "s1", "key": "attack", "kind": "single", "reach_x": 95},
        ]}
        eng = CombatEngine(actions, cfg, rng=random.Random(2))
        target = _Obj(1, 220, cy=300, y2=310)
        r = eng.tick(0.0, 95.0, 300.0, [target], facing=1, platform_bounds=(0.0, 100.0))
        self.assertTrue(r.get("edge_blocked"))
        self.assertNotIn("right", actions.held_keys())


class TestAutoMapAndPendingPatrol(unittest.TestCase):
    def _prod_map_cfg(self):
        with open("config/bot_config.json", "r", encoding="utf-8-sig") as fh:
            return json.load(fh)["map_data"]

    def _engine(self):
        from tests.test_phase7_web import EngineHarness
        h = EngineHarness()
        eng = h._make()
        md_cfg = self._prod_map_cfg()
        eng.cfg["map_data"] = md_cfg
        from map_data.map_reader import MapReader
        eng.map_reader = MapReader(md_cfg["maps_dir"], md_cfg["map_base_dir"],
                                   aliases_path=md_cfg.get("ocr_aliases"),
                                   name_overrides=md_cfg.get("name_overrides"),
                                   names_csv=md_cfg.get("map_names_csv"))
        return eng

    def test_canvas_disambiguation_picks_correct_suffix(self):
        from map_data.map_loader import load_map
        from map_data.ocr_worker import OcrItem
        eng = self._engine()
        md_cfg = self._prod_map_cfg()
        target = load_map(104040002, md_cfg["maps_dir"], md_cfg["map_base_dir"],
                          name_overrides=md_cfg.get("name_overrides"),
                          minimap_dir=md_cfg.get("minimap_dir"),
                          names_csv=md_cfg.get("map_names_csv"))
        self.assertIsNotNone(target.canvas)
        # 模拟其他电脑窗口缩放后的小地图 ROI（非原始尺寸），标题 OCR 丢失罗马数字后缀
        roi = cv2.resize(target.canvas, None, fx=0.7, fy=0.7, interpolation=cv2.INTER_AREA)
        eng._last_minimap_roi = roi
        m = eng.handle_map_ocr_items([OcrItem("射手训练场", 0.9)])
        self.assertIsNotNone(m)
        self.assertEqual(m.map_id, 104040002)
        self.assertEqual(m.method, "ocr+canvas")
        self.assertEqual(eng.map_id, 104040002)

    def test_full_map_patrol_waits_for_auto_map_then_starts(self):
        from map_data.map_reader import MapMatch
        from map_data.ocr_worker import OcrItem
        eng = self._engine()

        class _Reader:
            def match_text(self, text):
                if text == "测试图":
                    return [MapMatch(104040000, "射手训练场Ⅰ", 1.0, raw_title=text)]
                return []

        eng.map_reader = _Reader()
        eng.running = True
        calls = []
        eng.set_fsm_patrol = lambda enabled, **kw: (calls.append((enabled, kw)) or
                                                    {"ok": True, "fsm_patrol": {}})
        r = eng.set_patrol_mode("full_map")
        self.assertTrue(r.get("ok"))
        self.assertTrue(r.get("pending"))
        self.assertEqual(eng._pending_patrol_mode, "full_map")
        self.assertEqual(eng.patrol_mode, "off")
        self.assertTrue(any("挂起全图巡逻" in line for line in eng.logs()))
        m = eng.handle_map_ocr_items([OcrItem("测试图", 0.9)])
        self.assertIsNotNone(m)
        self.assertEqual(eng.map_id, 104040000)
        self.assertEqual(eng._pending_patrol_mode, "")
        self.assertEqual(eng.patrol_mode, "full_map")
        self.assertTrue(calls and calls[0][0] is True)
        st = eng.status()
        self.assertEqual(st["pending_patrol_mode"], "")
        self.assertEqual(st["patrol_mode"], "full_map")

    def test_ocr_engine_error_surfaces_in_logs_and_state(self):
        eng = self._engine()
        eng.cfg["map_data"]["ocr_interval_s"] = 5.0

        class _ErrWorker:
            last_error = "ModuleNotFoundError: No module named 'yaml'"

            def poll(self, job_id):
                return None

            def submit(self, img):
                return 1

        eng.ocr_worker = _ErrWorker()
        eng.tick(1.0)
        self.assertTrue(any("地图 OCR 引擎不可用" in line for line in eng.logs()))
        self.assertIn("yaml", eng.status()["map_ocr_error"])


if __name__ == "__main__":
    unittest.main()
