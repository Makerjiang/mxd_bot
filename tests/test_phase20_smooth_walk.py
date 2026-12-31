"""Phase 20: smooth continuous walking (no jump-hopping), combat screen->world coords."""
from __future__ import annotations

import unittest
from types import SimpleNamespace

from combat.combat_engine import CombatEngine
from kvm.character_actions import CharacterActions
from tests.test_phase5_combat import CombatHarness, KEYS, obj
from tests.test_phase7_web import EngineHarness
from vision.hybrid_pipeline import TrackedObject


class FakeHid:
    def __init__(self):
        self.ops = []

    def key_down(self, k):
        self.ops.append(("down", k))

    def key_up(self, k):
        self.ops.append(("up", k))

    def release_all(self):
        self.ops.append(("release_all", None))


class TestMoveDirIdempotent(unittest.TestCase):
    def test_hold_is_not_re_sent_and_switch_is_clean(self):
        hid = FakeHid()
        a = CharacterActions(hid, KEYS)
        self.assertTrue(a.move_dir("right"))
        self.assertEqual(hid.ops, [("down", "right")])
        self.assertTrue(a.move_dir("right"))
        self.assertTrue(a.move_dir("right"))
        self.assertEqual(hid.ops, [("down", "right")], "repeated hold must not spam key_down")
        self.assertTrue(a.move_dir("left"))
        self.assertEqual(hid.ops, [("down", "right"), ("up", "right"), ("down", "left")])
        self.assertTrue(a.move_dir("left"))
        self.assertEqual(len(hid.ops), 3)
        self.assertTrue(a.move_dir(None))
        self.assertEqual(hid.ops[-1], ("up", "left"))
        self.assertEqual(a.held_keys(), ())


class TestSmoothWalkCombat(CombatHarness):
    def test_walk_chase_holds_direction_without_jumping(self):
        eng = CombatEngine(self.actions, self._cfg(walk_chase=True))
        far = obj(7, 500, 300)
        r0 = eng.tick(0.0, 100, 300, [far])
        self.assertEqual(r0["mode"], "walk")
        self.assertEqual(r0["dir"], "right")
        self.assertEqual(self.actions.held_keys(), ("right",))
        self.assertEqual(len(self._ops("send_input")), 0, "no jump combos while walking")
        for t in (0.05, 0.12, 0.20, 0.30):
            r = eng.tick(t, 100 + t * 300, 300, [far])
            self.assertEqual(r["mode"], "walk")
            self.assertEqual(self.actions.held_keys(), ("right",))
        self.assertEqual(len([m for m in self._ops("key_down") if m["key"] == "right"]), 1)
        self.assertEqual(len(self._ops("send_input")), 0)

    def test_walk_stops_cleanly_when_target_in_reach(self):
        eng = CombatEngine(self.actions, self._cfg(walk_chase=True))
        target = obj(7, 500, 300)
        eng.tick(0.0, 100, 300, [target])
        self.assertEqual(self.actions.held_keys(), ("right",))
        # walked into reach (dx=70) -> release right, hold attack
        r = eng.tick(0.25, 430, 300, [target])
        self.assertEqual(r["mode"], "combat")
        self.assertEqual(r["skill"], "basic")
        self.assertEqual(self.actions.held_keys(), ("ctrl",))
        self.assertEqual(len([m for m in self._ops("key_up") if m["key"] == "right"]), 1)
        self.assertEqual(len(self._ops("send_input")), 0)

    def test_far_target_behind_walks_directly_left(self):
        eng = CombatEngine(self.actions, self._cfg(walk_chase=True))
        far_left = obj(7, 50 - 250, 300)  # dx=-300
        r0 = eng.tick(0.0, 100, 300, [far_left], facing=+1)
        self.assertEqual(r0["mode"], "walk")
        self.assertEqual(r0["dir"], "left")
        self.assertEqual(eng.facing, -1)
        self.assertEqual(self.actions.held_keys(), ("left",))
        left_downs = len([m for m in self._ops("key_down") if m["key"] == "left"])
        # runtime facing detector lags (+1) but walking direction must control facing cleanly
        r1 = eng.tick(0.05, 100, 300, [far_left], facing=+1)
        self.assertEqual(r1["mode"], "walk")
        self.assertEqual(r1["dir"], "left")
        self.assertEqual(eng.facing, -1)
        self.assertEqual(self.actions.held_keys(), ("left",))
        self.assertEqual(len([m for m in self._ops("key_down") if m["key"] == "left"]), left_downs)
        self.assertEqual(len(self._ops("send_input")), 0)

    def test_min_hold_prevents_left_right_jitter(self):
        eng = CombatEngine(self.actions, self._cfg(walk_chase=True, walk_min_hold_s=0.18))
        right = obj(1, 500, 300)
        left = obj(2, -200, 300)
        eng.tick(0.0, 100, 300, [right])
        self.assertEqual(self.actions.held_keys(), ("right",))
        # inside min-hold: target flips to left, keep right to finish stride
        r = eng.tick(0.08, 100, 300, [left])
        self.assertEqual(r["mode"], "walk")
        self.assertEqual(self.actions.held_keys(), ("right",))
        # after min-hold expires: switch cleanly to left
        r = eng.tick(0.25, 100, 300, [left])
        self.assertEqual(r["dir"], "left")
        self.assertEqual(self.actions.held_keys(), ("left",))

    def test_sweep_turn_switches_direction_without_pause(self):
        eng = CombatEngine(self.actions, self._cfg(sweeps=2, walk_chase=True))
        r = eng.tick(0.0, 150, 300, [], platform_bounds=(0.0, 300.0))
        self.assertEqual(r["mode"], "sweep")
        self.assertEqual(self.actions.held_keys(), ("right",))
        r = eng.tick(0.2, 305, 300, [], platform_bounds=(0.0, 300.0))
        self.assertEqual(r["mode"], "sweep")
        self.assertTrue(r.get("turning"))
        self.assertEqual(self.actions.held_keys(), ("left",), "direction switch must not leave a release gap")
        self.assertEqual(len([m for m in self._ops("key_down") if m["key"] == "left"]), 1)
        r = eng.tick(0.4, -5, 300, [], platform_bounds=(0.0, 300.0))
        self.assertTrue(r.get("done_sweeping"))
        self.assertEqual(self.actions.held_keys(), ())

    def test_different_level_target_ignored_by_default_and_optional_jump(self):
        eng = CombatEngine(self.actions, self._cfg(walk_chase=True, walk_y_tol_px=60))
        upper = obj(9, 500, 100)  # dy=-200 (different platform)
        r = eng.tick(0.0, 100, 300, [upper])
        self.assertEqual(r["mode"], "idle")
        self.assertTrue(r.get("no_reachable_target"))
        self.assertEqual(self.actions.held_keys(), ())
        self.assertEqual(len(self._ops("send_input")), 0)
        # legacy jump fallback remains opt-in
        eng2 = CombatEngine(self.actions, self._cfg(walk_chase=True, chase_jump_other_level=True))
        r2 = eng2.tick(0.0, 100, 300, [upper])
        self.assertEqual(r2["mode"], "chase")
        self.assertTrue(r2.get("jumped"))


class TestCombatWorldConversion(EngineHarness):
    def test_screen_objects_converted_to_world_relative_to_player(self):
        eng = self._make()
        eng.wx, eng.wy = 498.0, 170.0
        eng.character_anchor_detected = True
        eng.character_anchor_screen = [657.5, 499.0]  # native 1375x801 coords
        eng._get_anchor = lambda: SimpleNamespace(
            meta={"frame_size": [801, 1375], "standard": "nameplate"})
        import numpy as np
        game_frame = np.zeros((534, 917, 3), dtype=np.uint8)
        ground = TrackedObject(id=1, x1=480, y1=300, x2=520, y2=332, conf=0.9, label="蓝蜗牛")
        upper = TrackedObject(id=2, x1=290, y1=100, x2=330, y2=132, conf=0.9, label="绿水灵")
        out, py = eng._combat_world_objects([ground, upper], game_frame)
        self.assertAlmostEqual(py, 226.0, places=2)
        # ground monster: feet world y ~215, dx uses 1.5x native/work scale
        self.assertAlmostEqual(out[0].cx, 498.0 + (500 - 657.5 / 1.4995) * 1.4995, places=1)
        self.assertLess(abs(out[0].y2 - py), 8.0)
        # upper platform monster: clearly above by world scale (~-340)
        self.assertLess(out[1].y2 - py, -250.0)
        self.assertEqual(eng._combat_world_objects([], game_frame), ([], 170.0 + 56.0))


if __name__ == "__main__":
    unittest.main()
