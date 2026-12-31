"""Phase 5 tests: skill model + combat engine (hold/grace, facing, cast lock, chase budget, sweeps)."""
from __future__ import annotations

import json
import random
import unittest

from combat.attack_skills import AttackSkill, select_skill, skills_from_config
from combat.combat_engine import CombatEngine
from kvm.character_actions import CharacterActions
from kvm.hid_client import KvmHidClient
from tests.helpers import MockHidGateway
from vision.hybrid_pipeline import TrackedObject

KEYS = {"left": "left", "right": "right", "up": "up", "down": "down", "jump": "alt",
        "attack": "ctrl", "skill_1": "ctrl", "skill_2": "shift", "teleport": "d",
        "pickup": "z", "hp_pot": "end", "mp_pot": "pgdn"}


def obj(oid, cx, cy, w=40, h=40):
    return TrackedObject(id=oid, x1=cx - w / 2, y1=cy - h / 2, x2=cx + w / 2, y2=cy + h / 2, conf=0.9)


class CombatHarness(unittest.TestCase):
    def setUp(self):
        self.gw = MockHidGateway().start()
        self.addCleanup(self.gw.stop)
        self.hid = KvmHidClient("127.0.0.1", self.gw.port, timeout_s=1.0)
        self.addCleanup(self.hid.close)
        self.actions = CharacterActions(self.hid, KEYS)

    def _cfg(self, **over):
        cfg = {
            "mode": "coexist", "sweeps": 0, "auto_combat": True,
            "attack_hold_grace_ms": 100, "cast_lock_ms": 380,
            "teleport_settle_s": 0.39, "chase_lock_ttl_sec": 1.2,
            "chase_budget_sec": 1.5, "chase_abort_cooldown_sec": 0.8,
            "skill": {"name": "basic", "key": "attack", "reach_x": 95, "behind_x": 65,
                      "reach_y_up": 40, "reach_y_down": 70, "cast_lock_ms": 380},
            "aoe": {"name": "aoe_1", "key": "shift", "reach_x": 170, "behind_x": 60,
                    "reach_y_up": 50, "reach_y_down": 90, "cast_lock_ms": 560, "min_targets": 2},
        }
        cfg.update(over)
        return cfg

    def _ops(self, op=None):
        return [m for m in self.gw.received if op is None or m.get("op") == op]


class TestSkillSelection(unittest.TestCase):
    def test_config_and_selection(self):
        with open("config/bot_config.json", "r", encoding="utf-8") as fh:
            cfg = json.load(fh)["combat"]
        skills = skills_from_config(cfg)
        self.assertEqual([s.name for s in skills], ["basic", "aoe_1", "support_1"])
        basic = skills[0]
        aoe = skills[1]
        support = skills[2]
        self.assertTrue(support.is_support)
        self.assertEqual(support.interval_s, 60.0)
        self.assertEqual(cfg.get("random_ms"), 40)
        # support skill is never selected as a target attack skill
        self.assertIsNone(select_skill([support], [(60, 10)], +1))
        # config keys include skill_3 & logical attack binding
        with open("config/bot_config.json", "r", encoding="utf-8") as fh:
            keys = json.load(fh)["keys"]
        self.assertIn("skill_3", keys)
        self.assertIn("attack", keys)
        # single target in front -> basic (aoe needs 2 targets)
        self.assertEqual(select_skill(skills, [(60, 10)], +1).name, "basic")
        # two targets within aoe reach -> aoe (higher priority)
        self.assertEqual(select_skill(skills, [(60, 10), (130, 5)], +1).name, "aoe_1")
        # target out of reach for all -> None
        self.assertIsNone(select_skill(skills, [(400, 0)], +1))
        # behind reach honored
        self.assertTrue(basic.can_hit(-50, 0, +1))
        self.assertFalse(basic.can_hit(-70, 0, +1))
        self.assertTrue(basic.can_hit(60, -35, +1))
        self.assertFalse(basic.can_hit(60, -60, +1))


class TestCombatEngine(CombatHarness):
    def test_hold_attack_and_grace_release(self):
        eng = CombatEngine(self.actions, self._cfg())
        r = eng.tick(0.0, 100, 300, [obj(1, 160, 300)])
        self.assertEqual(r["mode"], "combat")
        self.assertEqual(r["skill"], "basic")
        downs = [m for m in self._ops("key_down") if m["key"] == "ctrl"]
        self.assertEqual(len(downs), 1)
        # repeated tick keeps holding without re-pressing
        r = eng.tick(0.05, 100, 300, [obj(1, 165, 300)])
        self.assertEqual(len([m for m in self._ops("key_down") if m["key"] == "ctrl"]), 1)
        # target vanished: within grace (0.1s of last seen) still held
        r = eng.tick(0.09, 100, 300, [])
        self.assertTrue(r.get("grace"))
        self.assertEqual(self.actions.held_keys(), ("ctrl",))
        # after grace expires: released
        r = eng.tick(0.25, 100, 300, [])
        self.assertEqual(r["mode"], "idle")
        self.assertEqual(self.actions.held_keys(), ())
        self.assertEqual(len([m for m in self._ops("key_up") if m["key"] == "ctrl"]), 1)

    def test_facing_turn_before_attack(self):
        eng = CombatEngine(self.actions, self._cfg())
        # target behind on the left while facing right
        r = eng.tick(0.0, 100, 300, [obj(1, 50, 300)], facing=+1)
        self.assertTrue(r.get("turning"))
        self.assertIsNone(r["skill"])
        self.assertIn(("left"), [m["key"] for m in self._ops("key_down")])
        self.assertEqual(eng.facing, -1)
        # next tick: facing aligned -> attacks
        r = eng.tick(0.05, 100, 300, [obj(1, 50, 300)])
        self.assertEqual(r["skill"], "basic")
        self.assertIn(("ctrl"), [m["key"] for m in self._ops("key_down")])

    def test_aoe_cast_lock(self):
        eng = CombatEngine(self.actions, self._cfg())
        r = eng.tick(0.0, 100, 300, [obj(1, 160, 300), obj(2, 230, 300)])
        self.assertEqual(r["skill"], "aoe_1")
        self.assertTrue(r.get("cast"))
        downs = [m for m in self._ops("key_down") if m["key"] == "shift"]
        self.assertEqual(len(downs), 1)
        # inside cast lock: no new cast
        r = eng.tick(0.1, 100, 300, [obj(1, 160, 300), obj(2, 230, 300)])
        self.assertTrue(r["lockout"])
        self.assertEqual(len([m for m in self._ops("key_down") if m["key"] == "shift"]), 1)
        # after lock expires: casts again
        r = eng.tick(0.6, 100, 300, [obj(1, 160, 300), obj(2, 230, 300)])
        self.assertTrue(r.get("cast"))
        self.assertEqual(len([m for m in self._ops("key_down") if m["key"] == "shift"]), 2)

    def test_chase_lockout_budget_and_cooldown(self):
        eng = CombatEngine(self.actions, self._cfg(walk_chase=False))
        far = obj(7, 500, 300)
        r = eng.tick(0.0, 100, 300, [far])
        self.assertEqual(r["mode"], "chase")
        self.assertTrue(r.get("jumped"))
        self.assertEqual(len(self._ops("send_input")), 1)
        # settle lockout: no new jump
        r = eng.tick(0.1, 100, 300, [far])
        self.assertTrue(r.get("lockout"))
        self.assertEqual(len(self._ops("send_input")), 1)
        # after settle: jump again (still within 1.5s budget)
        r = eng.tick(0.45, 100, 300, [far])
        self.assertTrue(r.get("jumped"))
        self.assertEqual(len(self._ops("send_input")), 2)
        r = eng.tick(0.9, 100, 300, [far])
        r = eng.tick(1.4, 100, 300, [far])
        self.assertEqual(len(self._ops("send_input")), 4)
        # still in settle lockout just after last jump (until 1.79s)
        r = eng.tick(1.6, 100, 300, [far])
        self.assertTrue(r.get("lockout"))
        # budget exceeded -> abort, no jump
        r = eng.tick(1.8, 100, 300, [far])
        self.assertEqual(r["mode"], "chase_abort")
        self.assertEqual(len(self._ops("send_input")), 4)
        # cooldown window: no jump
        r = eng.tick(2.0, 100, 300, [far])
        self.assertEqual(r["mode"], "chase_cooldown")
        self.assertEqual(len(self._ops("send_input")), 4)
        # after cooldown (abort+0.8=2.6): fresh chase attempt
        r = eng.tick(2.7, 100, 300, [far])
        self.assertEqual(r["mode"], "chase")
        self.assertTrue(r.get("jumped"))
        self.assertEqual(len(self._ops("send_input")), 5)

    def test_sweeps(self):
        eng = CombatEngine(self.actions, self._cfg(sweeps=1))
        r = eng.tick(0.0, 150, 300, [], platform_bounds=(0.0, 300.0))
        self.assertEqual(r["mode"], "sweep")
        self.assertEqual(self.actions.held_keys(), ("right",))
        r = eng.tick(0.2, 305, 300, [], platform_bounds=(0.0, 300.0))
        self.assertEqual(r["mode"], "idle")
        self.assertTrue(r.get("done_sweeping"))
        self.assertEqual(self.actions.held_keys(), ())

    def test_support_skill_casts_on_interval_with_jitter_bounds(self):
        cfg = self._cfg(random_ms=40, support={
            "name": "support_1", "key": "skill_2", "cast_lock_ms": 300,
            "interval_s": 2.0, "tap_ms": 50, "jitter_ms": 40})
        eng = CombatEngine(self.actions, cfg, rng=random.Random(123))
        r = eng.tick(0.0, 100, 300, [])
        self.assertTrue(r.get("support"))
        self.assertTrue(r.get("cast"))
        self.assertEqual(r["skill"], "support_1")
        # cast lock jittered within 300 +/- 40 ms
        self.assertGreaterEqual(eng._cast_until, 0.26)
        self.assertLessEqual(eng._cast_until, 0.34)
        # interval jittered within 2.0 +/- 0.04 s
        self.assertGreaterEqual(eng._support_next, 1.96)
        self.assertLessEqual(eng._support_next, 2.04)
        # within lockout: no new cast
        r = eng.tick(0.1, 100, 300, [])
        self.assertFalse(r.get("support"))
        self.assertEqual(r["mode"], "idle")
        # after interval: recasts
        r = eng.tick(2.3, 100, 300, [])
        self.assertTrue(r.get("support"))

    def test_attack_skill_cast_lock_jitter(self):
        cfg = self._cfg(random_ms=60, aoe={
            "name": "aoe_1", "key": "shift", "reach_x": 170, "behind_x": 60,
            "reach_y_up": 50, "reach_y_down": 90, "cast_lock_ms": 560,
            "min_targets": 2, "jitter_ms": 60, "tap_ms": 50})
        eng = CombatEngine(self.actions, cfg, rng=random.Random(5))
        r = eng.tick(0.0, 100, 300, [obj(1, 160, 300), obj(2, 230, 300)])
        self.assertTrue(r.get("cast"))
        self.assertGreaterEqual(eng._cast_until, 0.50)
        self.assertLessEqual(eng._cast_until, 0.62)
        # zero jitter stays deterministic
        cfg0 = self._cfg(aoe={
            "name": "aoe_1", "key": "shift", "reach_x": 170, "behind_x": 60,
            "reach_y_up": 50, "reach_y_down": 90, "cast_lock_ms": 560,
            "min_targets": 2, "jitter_ms": 0, "tap_ms": 50})
        eng0 = CombatEngine(self.actions, cfg0, rng=random.Random(5))
        eng0.tick(0.0, 100, 300, [obj(1, 160, 300), obj(2, 230, 300)])
        self.assertAlmostEqual(eng0._cast_until, 0.56, places=6)

    def test_override_pause_and_reset(self):
        eng = CombatEngine(self.actions, self._cfg())
        eng.tick(0.0, 100, 300, [obj(1, 160, 300)])
        self.assertEqual(self.actions.held_keys(), ("ctrl",))
        self.actions.enter_override()
        r = eng.tick(0.1, 100, 300, [obj(1, 160, 300)])
        self.assertEqual(r["mode"], "paused")
        self.assertEqual(self.actions.held_keys(), ())
        self.actions.exit_override()
        eng.reset_transient_on_resume(0.2)
        r = eng.tick(0.3, 100, 300, [obj(1, 160, 300)])
        self.assertEqual(r["skill"], "basic")
        self.assertEqual(self.actions.held_keys(), ("ctrl",))


if __name__ == "__main__":
    unittest.main()
