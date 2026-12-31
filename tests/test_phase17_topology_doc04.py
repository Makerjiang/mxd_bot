"""Phase 17 tests: doc 04 topology builder/edges/A*/patrol/world route/waypoints/cache."""
from __future__ import annotations

import json
import os
import tempfile
import time
import unittest

from navigation.topology_doc04 import (
    PlatformEdge, PlatformGraph, PlatformGraphBuilder, PlatformNode, PlatformPatrolFSM,
    WaypointManager, WorldRoutePlanner, jump_landing_x, load_topology_cache,
    natural_fall_time, save_topology_cache, topology_source_signature,
)


def _fo(fid, x1, y1, x2, y2, prev=0, nxt=0):
    return {"id": fid, "x1": x1, "y1": y1, "x2": x2, "y2": y2, "prev": prev, "next": nxt}


class TestPlatformBuilder(unittest.TestCase):
    def _map(self, **kw):
        md = {"id": 104040000, "name": "射手训练场Ⅰ",
              "footholds": [
                  _fo(1, -200, 120, -50, 120, 0, 2),
                  _fo(2, -50, 120, 100, 150, 1, 0),
                  _fo(3, 115, 125, 260, 125),
                  _fo(4, 300, 110, 301, 200),
              ],
              "ladderRopes": [], "portals": []}
        md.update(kw)
        return md

    def test_merge_slope_preserved_and_vertical_wall_excluded(self):
        g_raw = PlatformGraphBuilder.build_from_map_dict(self._map(), merge_short_platforms=False)
        self.assertEqual(len(g_raw.nodes), 2)
        self.assertEqual(set(g_raw.nodes[0].foothold_ids), {1, 2})
        g = PlatformGraphBuilder.build_from_map_dict(self._map(), merge_short_platforms=True)
        self.assertEqual(len(g.nodes), 1)
        node = g.nodes[0]
        self.assertEqual(node.foothold_ids, [1, 2, 3])
        self.assertEqual((node.x_min, node.x_max), (-200, 260))
        # slope must be interpolated from raw_lines, not flattened to average y
        self.assertAlmostEqual(node.surface_y_at(-100), 120.0, places=3)
        self.assertAlmostEqual(node.surface_y_at(0), 130.0, places=3)
        self.assertGreater(node.layer, 0)
        # all raw footholds kept in index even the vertical wall
        self.assertIn(4, g.foothold_lines_by_id)

    def test_ladder_binding_and_climb_edges(self):
        md = {"id": 1, "name": "climb", "footholds": [
            _fo(1, 0, 300, 200, 300), _fo(2, 0, 100, 200, 100)],
            "ladderRopes": [
                {"id": 10, "x": 100, "y1": 100, "y2": 300, "is_ladder": False},
                {"id": 11, "x": 150, "y1": 80, "y2": 305, "is_ladder": True},
            ], "portals": []}
        g = PlatformGraphBuilder.build_from_map_dict(md)
        top = next(n for n in g.nodes if n.y == 100)
        bot = next(n for n in g.nodes if n.y == 300)
        rope = next(r for r in g.ladder_ropes if r.id == 10)
        self.assertEqual((rope.top_platform_id, rope.bottom_platform_id), (top.id, bot.id))
        up = [e for e in g.edges if e.action == "CLIMB_UP" and e.ladder_id == 10][0]
        down = [e for e in g.edges if e.action == "CLIMB_DOWN" and e.ladder_id == 10][0]
        self.assertEqual((up.from_id, up.to_id), (bot.id, top.id))
        self.assertEqual((down.from_id, down.to_id), (top.id, bot.id))
        self.assertAlmostEqual(up.cost, 2.0 + 200 / 80.0, places=3)
        self.assertAlmostEqual(down.cost, 1.5 + 200 / 100.0, places=3)
        self.assertEqual(up.trigger_x, 100)
        self.assertTrue(up.is_rope)
        ladder = next(r for r in g.ladder_ropes if r.id == 11)
        self.assertTrue(ladder.is_ladder)
        self.assertIsNotNone(ladder.top_platform_id)
        self.assertIsNotNone(ladder.bottom_platform_id)

    def test_down_jump_generation_and_obstruction_filter(self):
        md = {"id": 2, "name": "down", "footholds": [
            _fo(1, 0, 100, 300, 100),
            _fo(2, 150, 200, 300, 200),
            _fo(3, 0, 400, 300, 400),
        ], "ladderRopes": [], "portals": []}
        g = PlatformGraphBuilder.build_from_map_dict(md)
        upper = next(n for n in g.nodes if n.y == 100)
        near = next(n for n in g.nodes if n.y == 200)
        deep = next(n for n in g.nodes if n.y == 400)
        downs = [e for e in g.edges if e.from_id == upper.id and e.action == "DOWN_JUMP"]
        self.assertEqual([e.to_id for e in downs], [near.id])
        e = downs[0]
        self.assertAlmostEqual(e.cost, 0.18 + 100 / 1000.0, places=3)
        self.assertEqual(e.trigger_x, 225)
        self.assertEqual(e.trigger_x_range, (160, 290))
        self.assertNotIn(deep.id, [x.to_id for x in downs])

    def test_jump_physics_and_side_jump_edges(self):
        self.assertAlmostEqual(jump_landing_x(100, 200, 200, "right"), 162.5, places=3)
        up = jump_landing_x(100, 200, 140, "left")
        self.assertIsNotNone(up)
        self.assertLess(up, 100.0)
        self.assertIsNone(jump_landing_x(100, 200, 100, "right"))
        self.assertAlmostEqual(natural_fall_time(100), (0.1) ** 0.5, places=4)
        self.assertAlmostEqual(natural_fall_time(1000), 670 / 2000 + (1000 - 112.225) / 670, places=3)

        md = {"id": 3, "name": "jump", "footholds": [
            _fo(1, 0, 200, 100, 200), _fo(2, 130, 200, 230, 200)],
            "ladderRopes": [], "portals": []}
        g = PlatformGraphBuilder.build_from_map_dict(md)
        a = next(n for n in g.nodes if n.x_min == 0)
        b = next(n for n in g.nodes if n.x_min == 130)
        jr = [e for e in g.edges if e.from_id == a.id and e.to_id == b.id and e.action == "JUMP_RIGHT"]
        jl = [e for e in g.edges if e.from_id == b.id and e.to_id == a.id and e.action == "JUMP_LEFT"]
        self.assertTrue(jr)
        self.assertTrue(jl)
        self.assertAlmostEqual(jr[0].trigger_x, 80.0, places=1)
        self.assertAlmostEqual(jr[0].landing_x, 142.5, places=1)
        self.assertAlmostEqual(jl[0].trigger_x, 150.0, places=1)
        self.assertAlmostEqual(jl[0].landing_x, 87.5, places=1)
        # jumping up/down impossible here, so no DOWN_JUMP/WALK_DROP for equal height
        self.assertFalse([e for e in g.edges if e.action == "DOWN_JUMP"])


class TestPathfindingAndPatrol(unittest.TestCase):
    def _graph(self):
        g = PlatformGraph(map_id=1, map_name="test")
        for i, (x, y) in enumerate([(0, 100), (100, 100), (200, 100), (300, 100)], start=1):
            g.add_node(PlatformNode(id=i, x_min=x, x_max=x + 80, y=y, length=80))
        g.edges = [
            PlatformEdge(from_id=1, to_id=2, action="CLIMB_UP", cost=2.0, ladder_id=10),
            PlatformEdge(from_id=1, to_id=3, action="JUMP_RIGHT", cost=1.0),
            PlatformEdge(from_id=3, to_id=2, action="WALK_RIGHT_DROP", cost=0.99),
            PlatformEdge(from_id=1, to_id=4, action="JUMP_RIGHT", cost=1.0),
            PlatformEdge(from_id=4, to_id=2, action="WALK_LEFT_DROP", cost=1.0),
        ]
        g.register_edges()
        return g

    def test_lexicographic_metric_and_penalty_reroute(self):
        g = self._graph()
        path = g.find_path(1, 2)
        self.assertEqual([(e.from_id, e.to_id) for e in path], [(1, 3), (3, 2)])
        # penalty on the 1->3 edge makes the 2.0-cost rope-free route (1->4->2) win the tie
        pen = lambda e: 5.0 if (e.from_id == 1 and e.to_id == 3) else 0.0
        path2 = g.find_path(1, 2, edge_penalty_fn=pen)
        self.assertEqual([(e.from_id, e.to_id) for e in path2], [(1, 4), (4, 2)])
        # allow_run_jump=False removes JUMP edges from the first hop, leaving direct CLIMB_UP
        path3 = g.find_path(1, 2, allow_run_jump=False, edge_penalty_fn=pen)
        self.assertEqual([(e.from_id, e.to_id) for e in path3], [(1, 2)])
        self.assertEqual(path3[0].action, "CLIMB_UP")
        self.assertEqual(g.find_path(1, 1), [])

    def test_patrol_route_and_fsm_cycle(self):
        g = self._graph()
        g.edges += [
            PlatformEdge(from_id=2, to_id=3, action="PORTAL", cost=1.0),
            PlatformEdge(from_id=3, to_id=4, action="PORTAL", cost=1.0),
            PlatformEdge(from_id=4, to_id=1, action="PORTAL", cost=1.0),
        ]
        g.register_edges()
        route = g.build_patrol_route([1, 3, 4])
        self.assertIsNotNone(route)
        # 1->3 = [1->3], 3->4 = [3->4], 4->1 = [4->1]
        self.assertEqual([(e.from_id, e.to_id) for e in route], [(1, 3), (3, 4), (4, 1)])
        fsm = PlatformPatrolFSM(route)
        self.assertEqual((fsm.current_edge.from_id, fsm.current_edge.to_id), (1, 3))
        fsm.advance()
        self.assertEqual((fsm.current_edge.from_id, fsm.current_edge.to_id), (3, 4))
        fsm.advance()
        fsm.advance()
        self.assertEqual((fsm.current_edge.from_id, fsm.current_edge.to_id), (1, 3))
        self.assertEqual(g.build_patrol_route([1]), [])


class TestWorldRouteAndWaypoints(unittest.TestCase):
    def test_world_route_planner_filters_portal_types(self):
        g = PlatformGraphBuilder.build_from_map_dict({
            "id": 100, "name": "town",
            "footholds": [_fo(1, 0, 100, 400, 100)],
            "ladderRopes": [],
            "portals": [
                {"name": "east", "type": 2, "pt": 2, "x": 380, "y": 95, "tm": 200, "tn": "west"},
                {"name": "secret", "type": 1, "pt": 1, "x": 100, "y": 95, "tm": 300, "tn": "in"},
                {"name": "spawn", "type": 2, "pt": 2, "x": 10, "y": 95, "tm": 999999999, "tn": ""},
                {"name": "same", "type": 2, "pt": 2, "x": 200, "y": 95, "tm": 100, "tn": "back"},
                {"name": "back", "type": 2, "pt": 2, "x": 220, "y": 95, "tm": 100, "tn": "same"},
            ]})
        g2 = PlatformGraphBuilder.build_from_map_dict({
            "id": 200, "name": "field",
            "footholds": [_fo(1, 0, 100, 400, 100)],
            "ladderRopes": [],
            "portals": [
                {"name": "west", "type": 2, "pt": 2, "x": 20, "y": 95, "tm": 100, "tn": "east"},
                {"name": "to300", "type": 2, "pt": 2, "x": 370, "y": 95, "tm": 300, "tn": "in"},
            ]})
        planner = WorldRoutePlanner()
        planner.add_from_graph(g)
        planner.add_from_graph(g2)
        targets = sorted(e["target_map"] for e in planner.edges_by_map.get(100, []))
        self.assertEqual(targets, [200])   # hidden type=1, spawn and self-map excluded
        self.assertEqual(planner.route_maps(100, 300), [100, 200, 300])
        edges = planner.route_edges(100, 300)
        self.assertEqual(len(edges), 2)
        self.assertEqual(edges[0]["source_portal"]["name"], "east")
        self.assertEqual(edges[0]["source_platform_id"], g.nodes[0].id)
        self.assertIsNone(planner.route_edges(300, 100))
        self.assertEqual(planner.route_maps(100, 100), [100])

    def test_waypoint_sparse_sampling_marks_and_roundtrip(self):
        mgr = WaypointManager(104040000)
        self.assertTrue(mgr.record(0, 0))
        self.assertFalse(mgr.record(79, 39))
        self.assertTrue(mgr.record(80, 39))
        self.assertTrue(mgr.record(80, 79))
        self.assertTrue(mgr.record(80, 79, action="WAIT"))
        self.assertFalse(mgr.record(81, 80, action="WAIT"))
        mgr.add_mark(300, 100, "DOWN_JUMP")
        self.assertEqual(len(mgr.to_list()), 5)
        with tempfile.TemporaryDirectory() as td:
            path = mgr.save(os.path.join(td, "route_map_104040000.json"))
            self.assertTrue(path.endswith("route_map_104040000.json"))
            loaded = WaypointManager.load(104040000, path=path)
            self.assertEqual(loaded.to_list(), mgr.to_list())
            self.assertEqual(loaded.map_id, 104040000)


class TestTopologyCache(unittest.TestCase):
    def test_cache_roundtrip_signature_and_corruption(self):
        md = {"id": 77, "name": "cache", "footholds": [
            _fo(1, 0, 300, 200, 300), _fo(2, 0, 100, 200, 100)],
            "ladderRopes": [{"id": 10, "x": 100, "y1": 100, "y2": 300, "is_ladder": False}],
            "portals": [{"name": "g", "type": 2, "pt": 2, "x": 50, "y": 295, "tm": 88, "tn": "x"}]}
        g = PlatformGraphBuilder.build_from_map_dict(md)
        with tempfile.TemporaryDirectory() as td:
            src = os.path.join(td, "map.json")
            with open(src, "w", encoding="utf-8") as fh:
                fh.write("{}")
            cache = os.path.join(td, "77_merged.json")
            sig = topology_source_signature([src])
            save_topology_cache(g, cache, source_signature=sig, merge_short_platforms=True, teleport_mode="off")
            with open(cache, "r", encoding="utf-8") as fh:
                payload = json.load(fh)
            self.assertEqual(payload["cache_version"], 2)
            self.assertEqual(payload["graph"]["cache_schema"], 2)
            loaded = load_topology_cache(cache, source_signature=sig, merge_short_platforms=True, teleport_mode="off")
            self.assertIsNotNone(loaded)
            self.assertEqual(loaded.map_id, 77)
            self.assertEqual(len(loaded.nodes), len(g.nodes))
            self.assertEqual(len(loaded.edges), len(g.edges))
            self.assertEqual(len(loaded.ladder_ropes), 1)
            self.assertEqual(loaded.portals[0]["name"], "g")
            self.assertEqual(loaded.find_path(g.nodes[0].id, g.nodes[1].id)[0].action, "CLIMB_UP")
            self.assertIn("CLIMB_DOWN", [e.action for e in loaded.edges])
            # source changed -> signature mismatch -> cache skipped
            time.sleep(0.01)
            with open(src, "a", encoding="utf-8") as fh:
                fh.write(" ")
            new_sig = topology_source_signature([src])
            self.assertNotEqual(new_sig, sig)
            self.assertIsNone(load_topology_cache(cache, source_signature=new_sig))
            # mode mismatch
            self.assertIsNone(load_topology_cache(cache, source_signature=sig, merge_short_platforms=False))
            self.assertIsNone(load_topology_cache(cache, source_signature=sig, teleport_mode="on"))
            # corrupt file
            with open(cache, "w", encoding="utf-8") as fh:
                fh.write("{broken")
            self.assertIsNone(load_topology_cache(cache, source_signature=sig))


if __name__ == "__main__":
    unittest.main()
