"""Phase 22: CombatFSM independent worker thread wired into RuntimeEngine."""
from __future__ import annotations

import time
import unittest
from types import SimpleNamespace

from combat.attack_skills import skills_from_config
from combat.fsm_worker import CombatFSMWorker
from tests.test_phase7_web import EngineHarness
from tests.test_phase21_combat_fsm_doc05 import FakeActions


class FakeFacing:
    def __init__(self):
        self.facing = 1
        self.locks = []

    def lock_facing_during_attack(self, facing=None, duration_sec=None, now=None):
        self.facing = int(facing)
        self.locks.append((int(facing), float(duration_sec or 0.0)))


class FakeCombat:
    def __init__(self):
        self.auto_combat = True
        self.skills = skills_from_config({"skill": {"key": "attack", "is_hold": True}})
        self.resets = 0

    def reset_transient_on_resume(self, now):
        self.resets += 1


class FakeRuntime:
    def __init__(self, graph=None):
        self.actions = FakeActions()
        self.combat = FakeCombat()
        self.facing = FakeFacing()
        self.topology_entry = {"graph": graph} if graph is not None else None
        self.topology_service = None
        self.map_id = 1
        self.map_name = "test"
        self.logs = []

    def log(self, msg):
        self.logs.append(msg)


class TestCombatFSMWorker(unittest.TestCase):
    def _graph(self):
        node = SimpleNamespace(id=1, x_min=-200.0, x_max=200.0, y=200.0, layer=0,
                               surface_y_at=lambda x: 200.0)
        return SimpleNamespace(map_id=1, nodes=[node], edges=[], ladder_ropes=[],
                               node=lambda pid: node if int(pid) == 1 else None,
                               find_path=lambda a, b, allow_run_jump=False,
                               edge_penalty_fn=None: [])

    def test_worker_attacks_fresh_target_and_releases_on_stop(self):
        rt = FakeRuntime(self._graph())
        worker = CombatFSMWorker(rt, {"enabled": False, "poll_hz": 50.0,
                                      "attack_only": True, "patrol_enabled": False})
        worker.update_snapshot({
            "ts": time.monotonic(), "wx": 0.0, "wy": 100.0, "player_y": 145.0, "facing": 1,
            "map_id": 1, "paused": False,
            "targets": [{"id": 7, "x": 50.0, "y": 145.0, "is_fresh": True, "in_attack_box": True}],
        })
        res = worker.start()
        self.assertTrue(res["ok"])
        deadline = time.monotonic() + 1.5
        while time.monotonic() < deadline and worker.attacks < 1:
            time.sleep(0.02)
        self.assertGreaterEqual(worker.attacks, 1)
        snap = worker.snapshot()
        self.assertTrue(snap["running"])
        self.assertTrue(snap["thread_alive"])
        self.assertEqual(snap["fsm"]["state_key"], "ATTACKING")
        self.assertEqual(rt.combat.auto_combat, True)  # worker start itself doesn't mutate combat
        stop = worker.stop()
        self.assertTrue(stop["ok"])
        self.assertFalse(stop["running"])
        self.assertEqual(rt.actions.held_keys(), ())
        self.assertIn("FSM 巡逻线程停止", rt.logs[-1])

    def test_worker_releases_attack_when_snapshot_stale(self):
        rt = FakeRuntime(self._graph())
        worker = CombatFSMWorker(rt, {"poll_hz": 50.0, "attack_only": True, "patrol_enabled": False})
        worker.update_snapshot({
            "ts": time.monotonic(), "wx": 0.0, "wy": 100.0, "player_y": 145.0, "facing": 1,
            "map_id": 1, "paused": False,
            "targets": [{"id": 7, "x": 50.0, "y": 145.0, "is_fresh": True, "in_attack_box": True}],
        })
        worker.start()
        try:
            deadline = time.monotonic() + 1.0
            while time.monotonic() < deadline and not rt.actions.held_keys():
                time.sleep(0.01)
            self.assertIn("ctrl", rt.actions.held_keys())
            # stale snapshot (> STALE_SNAPSHOT_SEC) -> stop motion + release attack
            worker.update_snapshot({"ts": time.monotonic() - 5.0, "targets": []})
            deadline = time.monotonic() + 1.0
            while time.monotonic() < deadline and rt.actions.held_keys():
                time.sleep(0.01)
            self.assertEqual(rt.actions.held_keys(), ())
            self.assertIn("waiting_for_fresh_snapshot", worker.snapshot()["last_error"])
        finally:
            worker.stop()

    def test_worker_without_topology_keeps_retrying_thread(self):
        rt = FakeRuntime(graph=None)
        worker = CombatFSMWorker(rt, {"poll_hz": 50.0, "attack_only": True})
        worker.update_snapshot({"ts": time.monotonic(), "wx": 0.0, "wy": 100.0,
                                "player_y": 145.0, "map_id": 1, "targets": []})
        res = worker.start()
        self.assertTrue(res["ok"])
        time.sleep(0.15)
        snap = worker.snapshot()
        self.assertTrue(snap["thread_alive"])
        self.assertIn("topology graph not available", snap["last_error"])
        worker.stop()
        self.assertFalse(worker.snapshot()["running"])


class TestRuntimeWorkerIntegration(EngineHarness):
    def test_tick_publishes_snapshot_and_skips_combat_when_worker_running(self):
        eng = self._make()

        class FakeWorker:
            running = True

            def __init__(self):
                self.snaps = []

            def update_snapshot(self, s):
                self.snaps.append(s)

            def snapshot(self):
                return {"running": True, "thread_alive": True,
                        "fsm": {"state_key": "PATROLLING", "patrol_phase": "OBSERVE"}}

        fw = FakeWorker()
        eng._fsm_worker = fw
        st = eng.tick(1.0)
        self.assertEqual(self.combat.ticks, 0, "legacy CombatEngine must not fight the FSM worker")
        self.assertEqual(st["mode"], "fsm_patrol")
        self.assertTrue(st["fsm_patrol"]["running"])
        self.assertEqual(len(fw.snaps), 1)
        snap = fw.snaps[0]
        for key in ("ts", "wx", "wy", "player_y", "facing", "map_id", "targets", "paused"):
            self.assertIn(key, snap)
        self.assertEqual(st["fsm_patrol"]["fsm"]["state_key"], "PATROLLING")

    def test_set_fsm_patrol_requires_running_engine_and_stops_worker(self):
        eng = self._make()
        res = eng.set_fsm_patrol(True)
        self.assertFalse(res["ok"])
        self.assertIn("engine not running", res["error"])

        class FakeWorker:
            running = True

            def __init__(self):
                self.stop_calls = 0

            def stop(self):
                self.stop_calls += 1
                self.running = False
                return {"ok": True, "running": False, "state": {"running": False}}

            def snapshot(self):
                return {"running": self.running, "thread_alive": False, "fsm": {}}

        fw = FakeWorker()
        eng._fsm_worker = fw
        eng.running = True
        res = eng.set_fsm_patrol(False)
        self.assertTrue(res["ok"])
        self.assertEqual(fw.stop_calls, 1)
        self.assertEqual(self.actions.released, 1)
        st = eng.status()
        self.assertIn("fsm_patrol", st)
        self.assertFalse(st["fsm_patrol"]["running"])

    def test_set_fsm_patrol_start_disables_auto_combat(self):
        eng = self._make()
        eng.running = True
        self.combat.auto_combat = True
        # real worker starts in topology-less harness: thread is alive waiting for topology
        res = eng.set_fsm_patrol(True, route=[1])
        self.assertTrue(res["ok"])
        self.assertFalse(self.combat.auto_combat)
        self.assertGreaterEqual(self.combat.resets, 1)
        self.assertTrue(res["fsm_patrol"]["thread_alive"])
        stop = eng.set_fsm_patrol(False)
        self.assertTrue(stop["ok"])
        self.assertFalse(stop["fsm_patrol"]["running"])


if __name__ == "__main__":
    unittest.main()
