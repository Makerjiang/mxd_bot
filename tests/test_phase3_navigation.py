"""Phase 3 tests: physics, platform graph, Dijkstra planner, navigator FSM, world graph & world nav."""
from __future__ import annotations

import unittest

import numpy as np

from kvm.character_actions import CharacterActions
from kvm.hid_client import KvmHidClient
from map_data.map_loader import parse_map_dict
from navigation.navigator import NavConfig, PlatformNavigator
from navigation.path_planner import NavPath, PathStep, plan_path
from navigation.physics import PhysicsProfile
from navigation.platform_graph import Edge, Platform, PlatformGraph, build_platform_graph, merge_footholds
from navigation.world_graph import WorldGraph
from navigation.world_navigator import TourStop, WorldNavigator
from tests.helpers import MockHidGateway

KEYS = {"left": "left", "right": "right", "up": "up", "down": "down", "jump": "alt",
        "attack": "ctrl", "skill_1": "ctrl", "skill_2": "shift", "teleport": "d",
        "pickup": "z", "hp_pot": "end", "mp_pot": "pgdn"}


def make_map(map_id=1, footholds=(), ropes=(), portals=()):
    data = {
        "mapId": map_id,
        "footholds": {str(f["id"]): {"id": f["id"], "x1": f["x1"], "y1": f["y1"],
                                     "x2": f["x2"], "y2": f["y2"],
                                     "prev": f.get("prev", 0), "next": f.get("next", 0),
                                     "layerId": f.get("layerId", 1),
                                     "groupId": f.get("groupId", 0)}
                      for f in footholds},
        "ladderRopes": [{"id": r["id"], "x": r["x"], "y1": r["y1"], "y2": r["y2"],
                         "isLadder": r.get("isLadder", False)} for r in ropes],
        "portals": [{"index": p.get("index", 0), "portalName": p.get("portalName", ""),
                     "toName": p.get("toName", ""), "type": p.get("type", 2),
                     "toMap": p.get("toMap", 999999999), "x": p["x"], "y": p["y"]}
                    for p in portals],
        "mobs": [],
    }
    return parse_map_dict(data)


def base_physics() -> PhysicsProfile:
    return PhysicsProfile.from_json("config/physics_profile.json")


class TestPhysics(unittest.TestCase):
    def test_profile_load_and_scaling(self):
        p = base_physics()
        self.assertAlmostEqual(p.walk_speed, 125.0)
        self.assertAlmostEqual(p.air_time_flat(), 2 * 555.0 / 2000.0, places=6)
        self.assertAlmostEqual(p.jump_height(), 555.0 ** 2 / 4000.0, places=3)
        self.assertAlmostEqual(p.jump_distance(100), 125.0 * p.air_time_flat(), places=4)
        self.assertAlmostEqual(p.walk_speed_at(50), 62.5)
        self.assertAlmostEqual(p.walk_speed_at(300), 250.0)     # clamped at 200%
        self.assertAlmostEqual(p.teleport_dx_at(100), 180.0)
        self.assertAlmostEqual(p.teleport_dx_at(200), 360.0)

    def test_reachability(self):
        p = base_physics()
        self.assertTrue(p.can_jump_to(70.0, 0.0))
        self.assertFalse(p.can_jump_to(130.0, 0.0))
        self.assertTrue(p.can_jump_to(15.0, -60.0))         # up is possible
        self.assertFalse(p.can_jump_to(0.0, -p.jump_height() * 1.05))
        self.assertTrue(abs(p.jump_horizontal_reach(100.0) - 125.0 * p.time_to_land(100.0)) < 1e-6)
        self.assertIsNone(p.time_to_land(-p.jump_height() - 10))
        self.assertGreater(p.walk_drop_reach(100.0), 0.0)
        self.assertAlmostEqual(p.eff_wx(100.0, 125.0), 100.0 + 125.0 * 0.115)


class TestPlatformGraph(unittest.TestCase):
    def _sample_map(self):
        fhs = [
            {"id": 1, "x1": 0, "y1": 300, "x2": 400, "y2": 300, "next": 2},
            {"id": 2, "x1": 400, "y1": 300, "x2": 800, "y2": 300, "prev": 1},
            {"id": 3, "x1": 300, "y1": 240, "x2": 360, "y2": 240, "layerId": 2},   # narrow (60), 60px up
            {"id": 4, "x1": 300, "y1": 420, "x2": 380, "y2": 420, "layerId": 3},   # below A
            {"id": 5, "x1": 960, "y1": 300, "x2": 1200, "y2": 300, "layerId": 1},  # far right
            {"id": 6, "x1": 100, "y1": 250, "x2": 200, "y2": 280, "layerId": 4},   # sloped
        ]
        ropes = [{"id": 11, "x": 340, "y1": 240, "y2": 300, "isLadder": True}]
        portals = [
            {"index": 1, "portalName": "p_in", "toName": "p_out", "type": 2,
             "toMap": 1, "x": 100, "y": 300},
            {"index": 2, "portalName": "p_out", "toName": "", "type": 2,
             "toMap": 1, "x": 1100, "y": 300},
        ]
        return make_map(1, fhs, ropes, portals)

    def test_merge_and_slope(self):
        md = self._sample_map()
        plats = merge_footholds(md.footholds)
        self.assertEqual(len(plats), 5)                     # 1+2 merged
        merged = [p for p in plats if 1 in [s.id for s in p.segments]][0]
        self.assertEqual(merged.min_x, 0)
        self.assertEqual(merged.max_x, 800)
        # sloped platform y interpolation
        sloped = md.footholds[5]
        self.assertAlmostEqual(sloped.y_at(150), 265.0, places=3)
        self.assertIsNone(sloped.y_at(250))

    def test_edges_built(self):
        md = self._sample_map()
        p = base_physics()
        g = build_platform_graph(md, p, narrow_width_px=70)
        pid_a = g.platform_at(100, 300)
        pid_b = g.platform_at(330, 240)
        pid_c = g.platform_at(340, 420)
        pid_d = g.platform_at(1100, 300)
        self.assertEqual(len({pid_a, pid_b, pid_c, pid_d}), 4)

        kinds_from = lambda pid: {(e.kind, e.to_pid) for e in g.edges_from(pid)}
        self.assertIn(("JUMP_UP", pid_b), kinds_from(pid_a))
        self.assertIn(("JUMP_DROP", pid_c), kinds_from(pid_a))
        self.assertTrue(any(e.kind == "CLIMB" and e.to_pid == pid_b and e.rope_id == 11
                            for e in g.edges_from(pid_a)))
        self.assertTrue(any(e.kind == "CLIMB" and e.to_pid == pid_a and e.rope_id == 11
                            for e in g.edges_from(pid_b)))
        self.assertTrue(any(e.kind == "TELEPORT_X" and e.to_pid == pid_d
                            for e in g.edges_from(pid_a)))
        self.assertTrue(any(e.kind == "PORTAL" and e.to_pid == pid_d
                            for e in g.edges_from(pid_a)))
        # narrow detection
        self.assertTrue(g.platform(pid_b).is_narrow(70))
        self.assertFalse(g.platform(pid_a).is_narrow(70))
        # cliff clamp
        pa = g.platform(pid_a)
        self.assertEqual(pa.clamp_x(999, 10.0), 790.0)

    def test_planner_routes_and_position_cost(self):
        md = self._sample_map()
        p = base_physics()
        g = build_platform_graph(md, p)
        pid_a = g.platform_at(100, 300)
        pid_b = g.platform_at(330, 240)
        pid_c = g.platform_at(340, 420)
        pid_d = g.platform_at(1100, 300)

        path = plan_path(g, p, 50, 300, 330, goal_pid=pid_b)
        self.assertIsNotNone(path)
        self.assertEqual(path.steps[-1].to_pid, pid_b)
        self.assertEqual(path.steps[0].from_pid, pid_a)

        path_d = plan_path(g, p, 50, 300, 1100, goal_pid=pid_d)
        self.assertIsNotNone(path_d)
        # PORTAL is far cheaper than walking+TELEPORT_X
        self.assertEqual(path_d.steps[0].edge.kind, "PORTAL")
        self.assertLess(path_d.total_cost, 2.0)

        # walking cost matters: starting near the takeoff is cheaper
        near = plan_path(g, p, 780, 300, 1100, goal_pid=pid_d)
        self.assertIsNotNone(near)
        # C (lower pit) has no way out -> None
        self.assertIsNone(plan_path(g, p, 340, 420, 1100, goal_pid=pid_d))
        # same platform: zero steps, pure walk cost
        same = plan_path(g, p, 50, 300, 150, goal_pid=pid_a)
        self.assertEqual(same.steps, [])
        self.assertAlmostEqual(same.total_cost, 100 / 125.0, places=3)


class NavHarness(unittest.TestCase):
    def setUp(self):
        self.gw = MockHidGateway().start()
        self.addCleanup(self.gw.stop)
        self.hid = KvmHidClient("127.0.0.1", self.gw.port, timeout_s=1.0)
        self.addCleanup(self.hid.close)
        self.actions = CharacterActions(self.hid, KEYS)
        self.physics = base_physics()

    def _graph(self, p_x=0, p_w=300, q_x=300, q_w=300, p_y=300, q_y=300, rope=None):
        fhs = [
            {"id": 1, "x1": p_x, "y1": p_y, "x2": p_x + p_w, "y2": p_y, "layerId": 1},
            {"id": 2, "x1": q_x, "y1": q_y, "x2": q_x + q_w, "y2": q_y, "layerId": 2},
        ]
        ropes = [rope] if rope else []
        md = make_map(1, fhs, ropes, [])
        return build_platform_graph(md, self.physics, narrow_width_px=70)

    def _nav(self, g, **cfg):
        return PlatformNavigator(self.actions, g, self.physics, NavConfig(**cfg))

    @staticmethod
    def _one_edge_path(g, edge, goal_x, goal_pid=None):
        goal_pid = goal_pid if goal_pid is not None else edge.to_pid
        return NavPath(steps=[PathStep(edge, edge.from_pid, edge.to_pid)], total_cost=0.5,
                       start_pid=edge.from_pid, goal_pid=goal_pid, goal_x=goal_x)

    def _ops(self):
        return [(m["op"], m.get("key")) for m in self.gw.received]


class TestNavigatorFSM(NavHarness):
    def test_wide_walk_align_jump_settle_final_walk_done(self):
        g = self._graph()
        edge = Edge(1, 2, "JUMP_SIDE", takeoff_x=250.0, land_x=330.0, cost=0.4)
        nav = self._nav(g)
        nav.follow(self._one_edge_path(g, edge, goal_x=330.0))
        self.assertEqual(nav.state, "ALIGN")

        r = nav.tick(0.0, wx=100.0, wy=300.0)
        self.assertEqual(r["state"], "ALIGN")
        self.assertEqual(self.actions.held_keys(), ("right",))
        self.assertIn(("key_down", "right"), self._ops())

        # reaches takeoff zone -> releases, commits jump combo
        r = nav.tick(0.5, wx=252.0, wy=300.0)
        self.assertEqual(nav.state, "EXEC_JUMP")
        self.assertEqual(self.actions.held_keys(), ())
        self.assertIn(("key_up", "right"), self._ops())
        combos = [m for m in self.gw.received if m["op"] == "send_input"]
        self.assertTrue(combos)
        ev = combos[-1]["events"]
        self.assertIn({"op": "key_down", "key": "alt"}, ev)

        r = nav.tick(0.6, wx=255.0, wy=300.0)
        self.assertEqual(nav.state, "SETTLE")
        # landed on Q
        r = nav.tick(0.85, wx=330.0, wy=300.0, on_platform=2)
        self.assertEqual(nav.state, "FINAL_WALK")
        # reach goal x
        r = nav.tick(0.9, wx=318.0, wy=300.0, on_platform=2)
        self.assertEqual(nav.state, "FINAL_WALK")
        r = nav.tick(1.0, wx=331.0, wy=300.0, on_platform=2)
        self.assertEqual(r["state"], "DONE")
        self.assertTrue(r["done"])
        self.assertEqual(self.actions.held_keys(), ())

    def test_narrow_to_narrow_uses_micro_taps(self):
        g = self._graph(p_x=0, p_w=60, q_x=100, q_w=60, q_y=300)
        edge = Edge(1, 2, "JUMP_SIDE", takeoff_x=30.0, land_x=110.0, cost=0.4)
        nav = self._nav(g)
        nav.follow(self._one_edge_path(g, edge, goal_x=115.0))
        nav.tick(0.0, wx=10.0, wy=300.0)
        self.assertEqual(nav.state, "ALIGN_TAP")
        self.assertEqual(self.actions.held_keys(), ())     # no continuous hold on narrow ledges
        first_taps = len([m for m in self.gw.received if m["op"] == "key_down" and m["key"] == "right"])
        self.assertEqual(first_taps, 1)
        # inside settle window: no new tap
        nav.tick(0.05, wx=12.0, wy=300.0)
        self.assertEqual(len([m for m in self.gw.received if m["op"] == "key_down" and m["key"] == "right"]),
                         first_taps)
        # after settle window: another tap
        nav.tick(0.2, wx=14.0, wy=300.0)
        self.assertGreater(len([m for m in self.gw.received if m["op"] == "key_down" and m["key"] == "right"]),
                           first_taps)
        # near takeoff -> commits jump
        nav.tick(0.45, wx=29.0, wy=300.0)
        self.assertEqual(nav.state, "EXEC_JUMP")

    def test_rope_grab_lag_compensated_and_climb(self):
        g = self._graph(p_x=0, p_w=300, q_x=200, q_w=120, q_y=210,
                        rope={"id": 5, "x": 250, "y1": 210, "y2": 300, "isLadder": True})
        edge = Edge(1, 2, "ROPE_TRANSFER", takeoff_x=230.0, land_x=250.0, cost=0.4, rope_id=5)
        nav = self._nav(g)
        nav.follow(self._one_edge_path(g, edge, goal_x=250.0))
        nav.tick(0.0, wx=230.0, wy=300.0)                  # aligned at takeoff -> jump
        self.assertEqual(nav.state, "ROPE_GRAB")
        exec_ts = nav._exec_ts
        # before lockout (150ms): nothing pressed
        nav.tick(exec_ts + 0.05, wx=250.0, wy=260.0)
        self.assertEqual(nav.state, "ROPE_GRAB")
        self.assertNotIn(("key_down", "up"), self._ops())
        # after lockout, lag-compensated eff_x within grab tolerance -> hold up
        nav.tick(exec_ts + 0.2, wx=240.0, wy=255.0, vx=90.0)   # eff = 240+90*0.115=250.35
        self.assertEqual(nav.state, "EXEC_CLIMB")
        self.assertIn(("key_down", "up"), self._ops())
        # climbing toward platform 2 (y=210): still below, hold up
        nav.tick(exec_ts + 0.4, wx=250.0, wy=260.0)
        self.assertEqual(nav.state, "EXEC_CLIMB")
        # reached top platform
        r = nav.tick(exec_ts + 0.8, wx=250.0, wy=212.0, on_platform=2)
        self.assertEqual(nav.state, "SETTLE")
        self.assertIn(("key_up", "up"), self._ops())
        r = nav.tick(exec_ts + 0.95, wx=250.0, wy=210.0, on_platform=2)
        self.assertEqual(nav.state, "FINAL_WALK")
        r = nav.tick(exec_ts + 1.05, wx=250.0, wy=210.0, on_platform=2)
        self.assertTrue(r["done"])

    def test_miss_triggers_replan(self):
        g = self._graph()
        edge = Edge(1, 2, "JUMP_SIDE", takeoff_x=250.0, land_x=330.0, cost=0.4)
        nav = self._nav(g)
        nav.follow(self._one_edge_path(g, edge, goal_x=330.0))
        nav.tick(0.0, wx=250.0, wy=300.0)
        self.assertEqual(nav.state, "EXEC_JUMP")
        nav.tick(0.1, wx=250.0, wy=300.0)
        self.assertEqual(nav.state, "SETTLE")
        nav.tick(0.5, wx=260.0, wy=310.0, on_platform=1)
        self.assertEqual(nav.state, "SETTLE")
        r = nav.tick(2.2, wx=260.0, wy=310.0, on_platform=1)
        self.assertEqual(r["state"], "REPLAN")
        self.assertTrue(r["missed"])
        self.assertEqual(nav.misses, 1)

    def test_cliff_margin_prevents_edge_takeoff(self):
        g = self._graph()
        edge = Edge(1, 2, "JUMP_SIDE", takeoff_x=300.0, land_x=360.0, cost=0.4)
        nav = self._nav(g, cliff_margin_px=10.0)
        nav.follow(self._one_edge_path(g, edge, goal_x=380.0))
        r = nav.tick(0.0, wx=291.0, wy=300.0)      # clamped takeoff = 290 -> already aligned
        self.assertEqual(nav.state, "EXEC_JUMP")

    def test_override_pauses_and_reset_releases_keys(self):
        g = self._graph()
        edge = Edge(1, 2, "JUMP_SIDE", takeoff_x=250.0, land_x=330.0, cost=0.4)
        nav = self._nav(g)
        nav.follow(self._one_edge_path(g, edge, goal_x=330.0))
        nav.tick(0.0, wx=100.0, wy=300.0)
        self.assertEqual(self.actions.held_keys(), ("right",))
        self.actions.enter_override()
        r = nav.tick(0.1, wx=110.0, wy=300.0)
        self.assertEqual(r["state"], "PAUSED")
        self.assertIn(("release_all", None), self._ops())
        self.assertEqual(self.actions.held_keys(), ())
        self.actions.exit_override()
        nav.tick(0.2, wx=112.0, wy=300.0)
        self.assertEqual(self.actions.held_keys(), ("right",))
        nav.reset_transient_on_resume(0.3)
        self.assertEqual(nav.state, "IDLE")
        self.assertEqual(self.actions.held_keys(), ())


class TestWorldNav(unittest.TestCase):
    def _maps(self):
        m1 = make_map(1, [{"id": 1, "x1": 0, "y1": 100, "x2": 500, "y2": 100}],
                      [], [{"index": 1, "portalName": "go12", "toName": "in2", "toMap": 2,
                            "x": 420, "y": 100}])
        m2 = make_map(2, [{"id": 1, "x1": 0, "y1": 100, "x2": 500, "y2": 100}], [],
                      [{"index": 0, "portalName": "in2", "toName": "", "toMap": 1, "x": 30, "y": 100},
                       {"index": 1, "portalName": "go23", "toName": "in3", "toMap": 3,
                        "x": 460, "y": 100}])
        m3 = make_map(3, [{"id": 1, "x1": 0, "y1": 100, "x2": 500, "y2": 100}], [],
                      [{"index": 0, "portalName": "in3", "toName": "", "toMap": 2, "x": 20, "y": 100},
                       {"index": 1, "portalName": "go34", "toName": "in4", "toMap": 4,
                        "x": 480, "y": 100}])
        m4 = make_map(4, [{"id": 1, "x1": 0, "y1": 100, "x2": 500, "y2": 100}], [], [])
        return [m1, m2, m3, m4]

    def test_world_graph_and_routes(self):
        wg = WorldGraph.build_from_maps(self._maps())
        self.assertEqual(wg.shortest_route(1, 4), [1, 2, 3, 4])
        edges = wg.route_edges(1, 4)
        self.assertEqual([e.portal_name for e in edges], ["go12", "go23", "go34"])
        self.assertEqual(edges[0].x, 420.0)
        self.assertIsNone(wg.shortest_route(4, 1))
        self.assertEqual(wg.shortest_route(3, 3), [3])
        self.assertEqual(wg.route_edges(3, 3), [])

    def test_world_navigator_tour_and_ocr_checks(self):
        wg = WorldGraph.build_from_maps(self._maps())
        wn = WorldNavigator(wg)
        wn.set_tour([TourStop(map_id=2, goal_x=100), TourStop(map_id=4, goal_x=250)])
        now = 0.0
        r = wn.tick(now, map_id=1, wx=100, wy=100)
        self.assertEqual(r["state"], "TRANSIT")
        self.assertEqual(r["target"]["portal_name"], "go12")
        wn.notify_portal_entered(now)
        r = wn.tick(now + 0.5, map_id=1, wx=420, wy=100)      # still map1 -> wait
        self.assertEqual(r["state"], "ENTER_PORTAL")
        # portal timeout -> retry
        r = wn.tick(now + 4.0, map_id=1, wx=420, wy=100)
        self.assertEqual(r["state"], "TRANSIT")
        wn.notify_portal_entered(now + 4.1)
        # map changed to 2 -> fast OCR check triggered, arrive waypoint 2
        r = wn.tick(now + 4.5, map_id=2, wx=30, wy=100)
        self.assertTrue(r["needs_map_ocr_check"])
        self.assertTrue(r["arrived_waypoint"])
        self.assertEqual(r["state"], "AT_WAYPOINT")
        # next tick advances toward stop 2 (map 4)
        r = wn.tick(now + 4.6, map_id=2, wx=100, wy=100)
        self.assertIn(r["state"], ("TRANSIT", "IDLE"))
        r = wn.tick(now + 4.7, map_id=2, wx=100, wy=100)
        self.assertEqual(r["state"], "TRANSIT")
        self.assertEqual(r["target"]["portal_name"], "go23")
        wn.notify_portal_entered(now + 4.8)
        r = wn.tick(now + 5.0, map_id=3, wx=20, wy=100)
        self.assertTrue(r["needs_map_ocr_check"])
        self.assertEqual(r["target"]["portal_name"], "go34")
        wn.notify_portal_entered(now + 5.1)
        r = wn.tick(now + 5.4, map_id=4, wx=20, wy=100)
        self.assertTrue(r["needs_map_ocr_check"])
        self.assertTrue(r["arrived_waypoint"])
        # final stop done
        r = wn.tick(now + 5.5, map_id=4, wx=250, wy=100)
        self.assertEqual(r["state"], "DONE")
        self.assertTrue(r["done"])

    def test_world_navigator_loop_wraps(self):
        wg = WorldGraph.build_from_maps(self._maps())
        wn = WorldNavigator(wg, loop=True)
        wn.set_tour([TourStop(map_id=2)], loop=True)
        r = wn.tick(0.0, 1, 100, 100)
        wn.notify_portal_entered(0.1)
        r = wn.tick(0.2, 2, 30, 100)
        self.assertTrue(r["arrived_waypoint"])
        r = wn.tick(0.3, 2, 30, 100)              # wrap to stop 0, already on map 2
        r = wn.tick(0.4, 2, 30, 100)
        self.assertTrue(r["arrived_waypoint"] or r["state"] == "AT_WAYPOINT")


if __name__ == "__main__":
    unittest.main()

