"""Phase 18: doc04 topology against real map JSON schema + runtime service/cache/planner."""
from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

from navigation.topology_doc04 import PlatformGraphBuilder
from navigation.topology_service import TopologyService

ROOT = Path(__file__).resolve().parent.parent
MAPS_DIR = ROOT.parent / "mxd2" / "data" / "maps_json"
REAL_MAP = MAPS_DIR / "104040000.json"


class TestDoc04RealSchema(unittest.TestCase):
    def test_raw_map_json_schema_dict_footholds_and_portal_name(self):
        raw = {
            "mapId": 99001,
            "footholds": {
                "1": {"id": 1, "x1": 0, "y1": 100, "x2": 200, "y2": 100, "prev": 0, "next": 0},
                "2": {"id": 2, "x1": 0, "y1": 0, "x2": 200, "y2": 0, "prev": 0, "next": 0},
            },
            "ladderRopes": [{"id": 1, "x": 100, "y1": 0, "y2": 60, "isLadder": True}],
            "portals": [
                {"index": 0, "portalName": "sp", "type": 0, "toMap": 999999999, "x": 10, "y": 100},
                {"index": 1, "portalName": "out", "type": 2, "toMap": 99002, "toName": "in",
                 "x": 190, "y": 100},
            ],
        }
        g = PlatformGraphBuilder.build_from_map_dict(raw)
        self.assertEqual(g.map_id, 99001)
        self.assertEqual(len(g.nodes), 2)
        self.assertEqual(len(g.ladder_ropes), 1)
        self.assertEqual(g.ladder_ropes[0].top_platform_id, 2)
        self.assertEqual(g.ladder_ropes[0].bottom_platform_id, 1)
        self.assertEqual(g.portals[1].get("name"), "out")
        self.assertEqual(g.portals[1].get("toName"), "in")

    def test_rope_bottom_above_floor_binds_nearest_platform_below(self):
        raw = {
            "mapId": 99002,
            "footholds": {
                "1": {"id": 1, "x1": 0, "y1": 0, "x2": 200, "y2": 0, "prev": 0, "next": 0},
                "2": {"id": 2, "x1": 0, "y1": 100, "x2": 220, "y2": 100, "prev": 0, "next": 0},
                "3": {"id": 3, "x1": 0, "y1": 250, "x2": 240, "y2": 250, "prev": 0, "next": 0},
            },
            "ladderRopes": [{"id": 1, "x": 100, "y1": 0, "y2": 60, "isLadder": False}],
            "portals": [],
        }
        g = PlatformGraphBuilder.build_from_map_dict(raw)
        rope = g.ladder_ropes[0]
        self.assertEqual(rope.top_platform_id, 1)
        # WZ rope ends 40px above the floor; must still bind the nearest platform below (not ground).
        self.assertEqual(rope.bottom_platform_id, 2)

    def test_jump_edge_to_narrow_side_platform(self):
        raw = {
            "mapId": 99003,
            "footholds": {
                "1": {"id": 1, "x1": 0, "y1": 0, "x2": 500, "y2": 0, "prev": 0, "next": 0},
                "2": {"id": 2, "x1": 300, "y1": -65, "x2": 350, "y2": -65, "prev": 0, "next": 0},
            },
            "ladderRopes": [],
            "portals": [],
        }
        g = PlatformGraphBuilder.build_from_map_dict(raw, merge_short_platforms=False)
        jumps = [e for e in g.get_outgoing_edges(1) if e.to_id == 2 and e.action == "JUMP_RIGHT"]
        self.assertTrue(jumps, "narrow upper platform must get an analytic jump edge")
        self.assertTrue(300 <= jumps[0].landing_x <= 350)


@unittest.skipUnless(REAL_MAP.is_file(), "real map json not present")
class TestDoc04RealMapService(unittest.TestCase):
    def _cfg(self, cache_dir: str) -> dict:
        return {
            "map_data": {
                "maps_dir": str(MAPS_DIR),
                "map_base_dir": str(ROOT.parent / "mxd2" / "data" / "map_base"),
                "minimap_dir": r"E:\MXD\miniMap",
                "name_overrides": {104040000: "射手训练场Ⅰ"},
            },
            "navigation": {"merge_short_platforms": True, "enable_teleport": False,
                           "topology_cache_dir": cache_dir},
        }

    def test_real_map_build_cache_plan_and_world_route(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = self._cfg(td)
            svc = TopologyService(cfg, root=ROOT)
            entry = svc.get_graph(104040000)
            s = entry["summary"]
            self.assertFalse(entry["cache_hit"])
            self.assertEqual(s["map_id"], 104040000)
            self.assertEqual(s["platforms"], 23)
            self.assertEqual(s["ropes"], 8)
            self.assertEqual(s["ropes_bound"], 8)
            self.assertTrue(s["strongly_connected"])
            self.assertEqual(s["min_reach_nodes"], s["platforms"])
            self.assertTrue(os.path.isfile(entry["cache_path"]))

            # second service instance must hit cache and keep same topology
            svc2 = TopologyService(cfg, root=ROOT)
            entry2 = svc2.get_graph(104040000)
            self.assertTrue(entry2["cache_hit"])
            self.assertEqual(entry2["summary"]["edges"], s["edges"])
            g = entry2["graph"]

            here = svc2.platform_at(g, 0.0, 215.0)
            self.assertEqual(here["platform_id"], 1)
            self.assertTrue(here["on_platform"])

            plan = svc2.plan(g, 0.0, 215.0, goal_pid=14)
            self.assertTrue(plan["ok"], plan.get("error"))
            self.assertTrue(plan["steps"])
            self.assertGreater(plan["total_cost"], 0)
            self.assertEqual(plan["steps"][-1]["to_id"], 14)
            climbs = [st for st in plan["steps"] if st["action"] == "CLIMB_UP"]
            self.assertTrue(climbs, "path to top-right rope platform should climb")
            self.assertTrue(any(st["ladder_id"] == 8 for st in climbs))

            world = svc2.world_route(104040000, 100000000)
            self.assertTrue(world["ok"], world.get("error"))
            self.assertEqual(world["route_maps"], [104040000, 100000000])
            self.assertTrue(world["edges"])


if __name__ == "__main__":
    unittest.main()
