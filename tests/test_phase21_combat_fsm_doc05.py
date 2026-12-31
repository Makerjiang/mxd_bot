"""Doc 05 tests: BotState/PatrolPhase FSM, priority interrupt, motion primitives, unstuck."""
from __future__ import annotations

import unittest
from types import SimpleNamespace

from combat.combat_fsm import (
    BotState, CombatFSM, EdgeFailureTracker, MotionController, PatrolPhase, TargetView,
)


class VClock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now

    def sleep(self, dt):
        if dt > 0:
            self.now += dt


class FakeActions:
    def __init__(self, keys=None):
        self.keys = {
            "left": "left", "right": "right", "up": "up", "down": "down",
            "jump": "alt", "attack": "ctrl", "pickup": "z", "teleport": "t",
            "hp_pot": "1", "mp_pot": "2", "pickup_key": "z",
        }
        if keys:
            self.keys.update(keys)
        self.held = []
        self.ops = []
        self.down_time = {}
        self.clock = None

    def move_dir(self, direction, bypass=False):
        if direction in ("left", "right"):
            key = self.keys[direction]
            other = self.keys["right" if direction == "left" else "left"]
            if other in self.held:
                self.key_up(other, bypass)
            if key in self.held:
                return True
            return self.key_down(key, bypass)
        for k in (self.keys["left"], self.keys["right"]):
            if k in self.held:
                self.key_up(k, bypass)
        return True

    def key_down(self, key, bypass=False):
        if key not in self.held:
            self.held.append(key)
        self.down_time[key] = self.clock.now if self.clock is not None else 0.0
        self.ops.append(("down", key))
        return True

    def key_up(self, key, bypass=False):
        if key in self.held:
            self.held.remove(key)
        self.ops.append(("up", key))
        return True

    def tap_key(self, key, sec=0.06, stop_event=None):
        self.ops.append(("tap", key, round(float(sec), 4)))
        if self.clock is not None:
            self.clock.now += float(sec)
        return True

    def held_keys(self):
        return tuple(self.held)

    def release_all(self, bypass=False):
        for k in list(self.held):
            self.key_up(k, bypass)
        self.ops.append(("release_all", None))


def _make_motion(keys=None, cfg=None):
    clk = VClock()
    act = FakeActions(keys)
    act.clock = clk
    mot = MotionController(act, cfg or {}, clock=clk, sleeper=clk.sleep)
    return clk, act, mot


class FakeGraph:
    def __init__(self, nodes=None, path=None, ropes=None):
        self.nodes = list(nodes or [])
        self.path = path
        self.ladder_ropes = list(ropes or [])
        self.find_calls = []

    def node(self, pid):
        for n in self.nodes:
            if n.id == int(pid):
                return n
        return None

    def find_path(self, a, b, allow_run_jump=False, edge_penalty_fn=None):
        self.find_calls.append((a, b, edge_penalty_fn(self.path[0]) if (edge_penalty_fn and self.path) else 0.0))
        return list(self.path or [])


class TestEdgeFailureTracker(unittest.TestCase):
    def test_penalty_grows_and_clears(self):
        tr = EdgeFailureTracker(50.0)
        edge = SimpleNamespace(from_id=1, to_id=2, action="JUMP_RIGHT", ladder_id=None)
        self.assertEqual(tr.penalty(edge), 0.0)
        self.assertEqual(tr.record_failure(edge), 1)
        self.assertEqual(tr.penalty(edge), 50.0)
        self.assertEqual(tr.record_failure(edge), 2)
        self.assertEqual(tr.penalty(edge), 100.0)
        self.assertEqual(tr.edge_penalty_fn(edge), 100.0)
        tr.clear(edge)
        self.assertEqual(tr.consecutive(edge), 0)
        self.assertEqual(tr.penalty(edge), 0.0)


class TestMotionController(unittest.TestCase):
    def test_walk_to_x_reaches_and_stops(self):
        clk, act, mot = _make_motion()
        ok = mot.walk_to_x(60, get_player_pos=lambda: (clk.now * 100.0, 100), tolerance=5,
                           timeout_sec=2.0)
        self.assertTrue(ok)
        self.assertEqual(act.held_keys(), ())
        self.assertAlmostEqual(clk.now, 0.60, delta=0.12)
        self.assertEqual(mot.last_direction, "right")

    def test_safe_margin_clamps_target_before_cliff(self):
        clk, act, mot = _make_motion()
        max_x = [0.0]

        def pos():
            x = clk.now * 50.0
            max_x[0] = max(max_x[0], x)
            return (x, 100)
        ok = mot.walk_to_x(500, get_player_pos=pos, tolerance=5, timeout_sec=3.0,
                           platform_bounds=(0.0, 100.0), safe_margin=20.0)
        self.assertTrue(ok)
        self.assertLessEqual(max_x[0], 86.0, "must brake before x_max - safe_margin")
        self.assertGreaterEqual(max_x[0], 70.0)

    def test_early_takeoff_keeps_direction_for_run_jump(self):
        clk, act, mot = _make_motion()
        ok = mot.walk_to_x(200, get_player_pos=lambda: (clk.now * 100.0, 100), tolerance=5,
                           timeout_sec=2.0, early_takeoff_x=45, preserve_direction_on_arrival=True)
        self.assertTrue(ok)
        self.assertEqual(act.held_keys(), ("right",))
        mot.stop()
        self.assertEqual(act.held_keys(), ())

    def test_priority_interrupt_stops_walk(self):
        clk, act, mot = _make_motion()
        hot = [False]
        mot.priority_interrupt_checker = lambda: clk.now >= 0.2
        ok = mot.walk_to_x(500, get_player_pos=lambda: (clk.now * 100.0, 100), tolerance=5,
                           timeout_sec=3.0)
        self.assertFalse(ok)
        self.assertTrue(mot.last_walk_priority_interrupted)
        self.assertEqual(act.held_keys(), ())
        self.assertLess(clk.now, 0.4)

    def test_walk_timeout_stops(self):
        clk, act, mot = _make_motion()
        ok = mot.walk_to_x(100, get_player_pos=lambda: (0.0, 100), tolerance=3,
                           timeout_sec=0.3)
        self.assertFalse(ok)
        self.assertFalse(mot.last_walk_priority_interrupted)
        self.assertEqual(act.held_keys(), ())
        self.assertGreaterEqual(clk.now, 0.3)

    def test_duty_cycle_micro_adjust(self):
        clk, act, mot = _make_motion()
        ok = mot.walk_to_x(100, get_player_pos=lambda: (0.0, 100), tolerance=3,
                           timeout_sec=0.16, speed_scale=0.4)
        self.assertFalse(ok)
        moves = [op for op in act.ops if op[0] in ("down", "up") and op[1] == "right"]
        self.assertGreaterEqual(len(moves), 2)
        # right is pressed then released repeatedly (pulse), not held continuously
        dirs = []
        for op in act.ops:
            if op[0] in ("down", "up") and op[1] == "right":
                dirs.append(op[0])
        self.assertEqual(dirs[0], "down")
        self.assertIn("up", dirs)

    def test_jump_step_run_and_stationary(self):
        clk, act, mot = _make_motion()
        self.assertTrue(mot.jump_step("right", hold_jump_ms=90, land_wait_ms=0))
        self.assertIn(("tap", "alt", 0.09), act.ops)
        self.assertEqual(act.held_keys(), ())
        act.ops.clear()
        self.assertTrue(mot.jump_step("left", stationary=True, land_wait_ms=0))
        self.assertIn(("down", "alt"), act.ops)
        self.assertIn(("up", "alt"), act.ops)
        self.assertTrue(any(op[0] == "tap" and op[1] == "left" for op in act.ops))

    def test_down_jump_retry_when_no_drop(self):
        cfg = {"down_jump_pre_neutral_ms": 1, "down_jump_down_prep_ms": 1,
               "down_jump_jump_hold_ms": 1, "down_jump_retry_jump_hold_ms": 1,
               "down_jump_post_down_hold_ms": 1, "down_jump_post_neutral_ms": 1,
               "down_jump_wait_land_ms": 1, "down_jump_retry_enabled": True}
        clk, act, mot = _make_motion(cfg=cfg)
        self.assertTrue(mot.down_jump(get_raw_pos=lambda: (0.0, 100.0)))
        jumps_down = [op for op in act.ops if op == ("down", "alt")]
        self.assertEqual(len(jumps_down), 2, "no Y drop -> retry jump")
        self.assertEqual(act.held_keys(), ())

    def test_down_jump_no_retry_after_confirmed_drop(self):
        cfg = {"down_jump_pre_neutral_ms": 1, "down_jump_down_prep_ms": 1,
               "down_jump_jump_hold_ms": 1, "down_jump_wait_land_ms": 1,
               "down_jump_retry_enabled": True, "down_jump_post_down_hold_ms": 1,
               "down_jump_post_neutral_ms": 1}
        clk, act, mot = _make_motion(cfg=cfg)
        seq = iter([(0.0, 100.0), (0.0, 130.0)])
        self.assertTrue(mot.down_jump(get_raw_pos=lambda: next(seq)))
        jumps_down = [op for op in act.ops if op == ("down", "alt")]
        self.assertEqual(len(jumps_down), 1)
        self.assertEqual(act.held_keys(), ())

    def test_climb_ladder_align_climb_top_exit(self):
        clk, act, mot = _make_motion()
        rope = SimpleNamespace(id=3, x=100.0, y1=0.0, y2=200.0)

        def pos():
            if "up" not in act.held:
                return (100.0, 200.0)
            dy = (clk.now - act.down_time.get("up", clk.now)) * 500.0
            return (100.0, max(0.0, 200.0 - dy))
        self.assertTrue(mot.climb_ladder(rope, "up", get_player_pos=pos,
                                         get_is_climbing=lambda: "up" in act.held,
                                         no_progress_sec=0.5))
        self.assertIn(("down", "up"), act.ops)
        self.assertIn(("down", "alt"), act.ops)
        self.assertIn(("tap", "right", 0.045), act.ops)
        self.assertEqual(act.held_keys(), ())
        self.assertEqual(mot.last_walk_priority_interrupted, False)

    def test_climb_ladder_no_progress_fails_and_releases(self):
        clk, act, mot = _make_motion()
        rope = SimpleNamespace(id=3, x=100.0, y1=0.0, y2=200.0)
        ok = mot.climb_ladder(rope, "up", get_player_pos=lambda: (100.0, 200.0),
                              get_is_climbing=lambda: True, no_progress_sec=0.2,
                              attach_timeout_sec=0.1)
        self.assertFalse(ok)
        self.assertEqual(act.held_keys(), (), "must release UP on failure")

    def test_climb_ladder_not_attached_fails(self):
        clk, act, mot = _make_motion()
        rope = SimpleNamespace(id=3, x=100.0, y1=0.0, y2=200.0)
        ok = mot.climb_ladder(rope, "up", get_player_pos=lambda: (100.0, 200.0),
                              get_is_climbing=lambda: False, attach_timeout_sec=0.1)
        self.assertFalse(ok)
        self.assertEqual(act.held_keys(), ())

    def test_escape_step_reverses_and_jumps(self):
        clk, act, mot = _make_motion()
        mot.last_direction = "right"
        self.assertTrue(mot.escape_step(None, duration_sec=0.05, jump=True))
        self.assertTrue(any(op[0] == "down" and op[1] == "left" for op in act.ops))
        self.assertTrue(any(op[0] == "tap" and op[1] == "alt" for op in act.ops))
        self.assertEqual(act.held_keys(), ())


class TestCombatFSM(unittest.TestCase):
    def _make_fsm(self, cfg=None, path=None, nodes=None, ropes=None,
                  targets=None, loot=None, locator=None):
        clk, act, mot = _make_motion()
        graph = FakeGraph(nodes=nodes or [], path=path or [], ropes=ropes or [])
        state = {"pos": [0.0, 100.0], "pid": 1, "targets": list(targets or []),
                 "loot": list(loot or [])}
        fsm = CombatFSM(
            mot, graph, cfg or {},
            get_targets=lambda: state["targets"],
            get_player_pos=lambda: tuple(state["pos"]),
            locate_platform=locator or (lambda pos: state["pid"]),
            attack_fn=lambda t: state.setdefault("attacked", []).append(t.id),
            get_loot_targets=lambda: state["loot"],
            get_raw_pos=lambda: tuple(state["pos"]),
            clock=clk, sleeper=clk.sleep)
        return clk, act, mot, graph, fsm, state

    def test_priority_attack_interrupt_has_highest_priority(self):
        t = TargetView(id=9, x=10, y=100, is_fresh=True, in_attack_box=True)
        cfg = {"patrol_route": [1], "patrol_enabled": True}
        clk, act, mot, graph, fsm, st = self._make_fsm(cfg=cfg, targets=[t])
        fsm.start()
        snap = fsm.tick(0.0)
        self.assertEqual(snap["state_key"], "ATTACKING")
        self.assertEqual(snap["last_attack_target_id"], 9)
        self.assertEqual(st["attacked"], [9])
        self.assertEqual(graph.find_calls, [], "attack must short-circuit patrol")

    def test_attack_only_wait_mode(self):
        cfg = {"attack_only": True, "patrol_enabled": False}
        clk, act, mot, graph, fsm, st = self._make_fsm(cfg=cfg)
        fsm.start()
        self.assertEqual(fsm.tick(0.0)["state_key"], "ATTACK_ONLY_WAIT")
        st["targets"].append(TargetView(id=4, x=5, y=100, is_fresh=True, in_attack_box=True))
        self.assertEqual(fsm.tick(0.2)["state_key"], "ATTACKING")
        self.assertEqual(st["attacked"], [4])

    def test_patrol_full_cycle_success_dwell_and_next(self):
        node1 = SimpleNamespace(id=1, x_min=0.0, x_max=200.0, y=200.0)
        node2 = SimpleNamespace(id=2, x_min=0.0, x_max=200.0, y=100.0)
        edge = SimpleNamespace(from_id=1, to_id=2, action="JUMP_RIGHT", ladder_id=None,
                               trigger_x=None, takeoff_x=None, target_y=100.0)
        cfg = {"patrol_route": [2], "dwell_sec": 4.0, "position_tolerance": 30.0}
        clk, act, mot, graph, fsm, st = self._make_fsm(cfg=cfg, path=[edge], nodes=[node1, node2])
        calls = []
        fsm._execute_edge = lambda e, pos: (calls.append(e.to_id), st.__setitem__("pid", 2), True)[-1]
        st["pos"] = [100.0, 100.0]
        fsm.start()
        snaps = []
        for i in range(8):
            snaps.append(fsm.tick(float(i) * 0.2))
        phases = [s["patrol_phase"] for s in snaps]
        self.assertEqual(phases[0], "PLAN")       # tick0 OBSERVE->PLAN
        self.assertIn("EXECUTE", phases)
        self.assertIn("VERIFY", phases)
        self.assertIn("ARRIVED", phases)
        self.assertIn("POSITIONING", phases)
        self.assertIn("DWELLING", phases)
        self.assertEqual(calls, [2])
        # current platform equals target now; after arrival index wraps to same [2] and dwells
        self.assertEqual(fsm.target_platform_id, 2)
        # dwell expires 4s later -> back to PLAN/loop
        far = fsm.tick(float(snaps[-1]["dwell_until"]) + 1.0)
        self.assertIn(far["patrol_phase"], ("OBSERVE", "PLAN", "POSITIONING", "DWELLING"))
        self.assertEqual(fsm.patrol_index, 0)

    def test_patrol_failure_penalty_and_second_failure_triggers_unstuck(self):
        edge = SimpleNamespace(from_id=1, to_id=2, action="JUMP_RIGHT", ladder_id=None,
                               trigger_x=None, takeoff_x=None, target_y=100.0)
        cfg = {"patrol_route": [2], "patrol_enabled": True,
               "edge_failure_stuck_threshold": 2}
        clk, act, mot, graph, fsm, st = self._make_fsm(cfg=cfg, path=[edge])
        fsm._execute_edge = lambda e, pos: False
        fsm.start()
        for i in range(6):
            fsm.tick(float(i) * 0.2)
        # after 6 ticks: failure recorded once, phase RECOVER/next observe
        self.assertEqual(fsm.edge_failures.consecutive(edge), 1)
        self.assertEqual(fsm.edge_failures.penalty(edge), 50.0)
        self.assertIn(fsm.patrol_phase, (PatrolPhase.OBSERVE, PatrolPhase.PLAN, PatrolPhase.EXECUTE, PatrolPhase.VERIFY, PatrolPhase.RECOVER))
        # drive until second failure -> UNSTUCK level 1
        for i in range(6, 16):
            snap = fsm.tick(float(i) * 0.2)
            if snap["state_key"] == "UNSTUCK":
                break
        self.assertEqual(snap["state_key"], "UNSTUCK")
        self.assertEqual(fsm.edge_failures.consecutive(edge), 2)
        self.assertGreaterEqual(fsm.edge_failures.penalty(edge), 100.0)
        self.assertTrue(fsm.last_recovery.startswith("unstuck_level"))

    def test_edge_dispatch_actions(self):
        rope = SimpleNamespace(id=7, x=120.0, y1=0.0, y2=200.0)
        clk, act, mot, graph, fsm, st = self._make_fsm(ropes=[rope])
        calls = {}
        mot.walk_to_x = lambda *a, **k: calls.setdefault("walk", []).append(k.get("tolerance") or a[0] if a else k.get("tolerance")) or True
        mot.jump_step = lambda direction=None, **k: calls.setdefault("jump", []).append(direction) or True
        mot.down_jump = lambda **k: calls.setdefault("down_jump", True)
        mot.climb_ladder = lambda rope, direction="up", **k: calls.setdefault("climb", []).append((rope.id, direction)) or True
        up = SimpleNamespace(from_id=1, to_id=2, action="CLIMB_UP", ladder_id=7)
        self.assertTrue(fsm._execute_edge(up, (0, 100)))
        self.assertEqual(calls["climb"], [(7, "up")])
        down = SimpleNamespace(from_id=1, to_id=3, action="CLIMB_DOWN", ladder_id=7)
        self.assertTrue(fsm._execute_edge(down, (0, 100)))
        self.assertEqual(calls["climb"][-1], (7, "down"))
        self.assertTrue(fsm._execute_edge(SimpleNamespace(from_id=1, to_id=2, action="DOWN_JUMP", trigger_x=50), (0, 100)))
        self.assertTrue(calls.get("down_jump"))
        self.assertTrue(fsm._execute_edge(SimpleNamespace(from_id=1, to_id=2, action="JUMP_LEFT", takeoff_x=50), (0, 100)))
        self.assertEqual(calls["jump"], ["left"])
        self.assertTrue(fsm._execute_edge(SimpleNamespace(from_id=1, to_id=2, action="WALK_RIGHT_DROP", trigger_x=180, landing_x=200), (0, 100)))
        self.assertIn("walk", calls)
        self.assertFalse(fsm._execute_edge(SimpleNamespace(from_id=1, to_id=2, action="CLIMB_UP", ladder_id=99), (0, 100)))
        self.assertFalse(fsm._execute_edge(SimpleNamespace(from_id=1, to_id=2, action="UNKNOWN"), (0, 100)))

    def test_priority_interrupt_during_edge_execute_does_not_count_failure(self):
        edge = SimpleNamespace(from_id=1, to_id=2, action="JUMP_RIGHT", ladder_id=None, takeoff_x=10)
        cfg = {"patrol_route": [2], "patrol_enabled": True}
        clk, act, mot, graph, fsm, st = self._make_fsm(cfg=cfg, path=[edge])

        def fake_exec(e, pos):
            mot.last_walk_priority_interrupted = True
            return False
        fsm._execute_edge = fake_exec
        fsm.start()
        fsm.tick(0.0)   # observe->plan
        fsm.tick(0.2)   # plan->execute
        snap = fsm.tick(0.4)  # execute interrupted
        self.assertEqual(snap["patrol_phase"], "OBSERVE")
        self.assertEqual(fsm.edge_failures.consecutive(edge), 0)
        st["targets"].append(TargetView(id=5, x=5, y=100, is_fresh=True, in_attack_box=True))
        snap2 = fsm.tick(0.6)
        self.assertEqual(snap2["state_key"], "ATTACKING")
        self.assertEqual(st["attacked"], [5])

    def test_loot_transition_and_pickup(self):
        cfg = {"patrol_enabled": True, "loot_enabled": True, "patrol_route": [1]}
        clk, act, mot, graph, fsm, st = self._make_fsm(cfg=cfg)
        fsm.state = BotState.ATTACKING
        st["loot"] = [TargetView(id=77, x=100, y=100, is_fresh=True)]
        mot.walk_to_x = lambda *a, **k: True
        snap = fsm.tick(1.0)
        self.assertEqual(snap["state_key"], "LOOTING")
        snap2 = fsm.tick(1.2)
        self.assertEqual(snap2["state_key"], "PATROLLING")
        self.assertTrue(any(op[0] == "tap" and op[1] == "z" for op in act.ops))
        self.assertEqual(snap2["last_action"], "looted")

    def test_stagnation_enters_unstuck_and_escape_recovers(self):
        node = SimpleNamespace(id=1, x_min=-50.0, x_max=50.0, y=200.0)
        cfg = {"patrol_route": [1], "dwell_sec": 100.0, "stuck_timeout_sec": 3.5}
        clk, act, mot, graph, fsm, st = self._make_fsm(cfg=cfg, nodes=[node])
        st["pos"] = [0.0, 100.0]
        fsm.start()
        fsm.tick(0.0)
        fsm.tick(0.2)
        fsm.tick(0.4)
        self.assertEqual(fsm.patrol_phase, PatrolPhase.DWELLING)
        # 驻留观察期间原地不动是预期行为，不应误判卡死
        snap = fsm.tick(4.0)
        self.assertEqual(snap["state_key"], "PATROLLING")
        self.assertEqual(fsm.patrol_phase, PatrolPhase.DWELLING)
        # 在非驻留阶段持续不动才进入卡死脱困
        fsm.patrol_phase = PatrolPhase.EXECUTE
        fsm.pending_edge = None
        fsm._stuck_anchor = (0.0, 100.0)
        fsm._stuck_since = 4.0
        snap = fsm.tick(7.6)
        self.assertEqual(snap["state_key"], "UNSTUCK")
        self.assertIn("stagnation", snap["last_recovery"])
        # level1 escape runs, then moved position -> recovery
        snap = fsm.tick(4.1)
        self.assertEqual(snap["state_key"], "UNSTUCK")
        st["pos"] = [30.0, 100.0]
        snap = fsm.tick(4.2)
        self.assertEqual(snap["state_key"], "PATROLLING")
        self.assertEqual(snap["last_recovery"], "recovered")

    def test_unstuck_level2_replan_and_level3_downjump(self):
        edge = SimpleNamespace(from_id=1, to_id=2, action="JUMP_RIGHT", ladder_id=None)
        cfg = {"patrol_route": [2]}
        clk, act, mot, graph, fsm, st = self._make_fsm(cfg=cfg)
        fsm.start()
        fsm.pending_edge = edge
        fsm._enter_unstuck("stagnation", 0.0, (0.0, 100.0))
        self.assertEqual(fsm._unstuck_level, 1)
        fsm.tick(0.1)  # level1 escape done
        snap = fsm.tick(0.2)  # still same pos -> escalate to level2
        self.assertEqual(snap["unstuck_level"], 2)
        snap = fsm.tick(0.3)  # level2 -> penalize pending edge + replan
        self.assertEqual(snap["state_key"], "PATROLLING")
        self.assertEqual(snap["patrol_phase"], "PLAN")
        self.assertEqual(fsm.edge_failures.penalty(edge), 50.0)
        self.assertEqual(snap["last_recovery"], "unstuck_level2:topology_replan")
        # level 3 forced down jump
        called = []
        mot.down_jump = lambda **k: called.append(True) or True
        fsm._enter_unstuck("stuck", 1.0, (0.0, 100.0))
        fsm._unstuck_level = 3
        snap = fsm.tick(1.1)
        self.assertEqual(called, [True])
        self.assertEqual(snap["state_key"], "PATROLLING")
        self.assertEqual(snap["last_recovery"], "forced_downjump")

    def test_unknown_location_enters_unstuck(self):
        cfg = {"patrol_route": [2], "patrol_enabled": True}
        clk, act, mot, graph, fsm, st = self._make_fsm(cfg=cfg)
        fsm.locate_platform = lambda pos: None
        fsm.start()
        fsm.tick(0.0)  # observe
        snap = fsm.tick(0.2)  # plan: unknown -> unstuck
        self.assertEqual(snap["state_key"], "UNSTUCK")
        self.assertIn("unknown_location", snap["last_recovery"])


if __name__ == "__main__":
    unittest.main()
