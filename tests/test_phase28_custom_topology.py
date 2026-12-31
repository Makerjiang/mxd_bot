"""自定义拓扑编辑器：数据规范化、自动串联、边缘点划分、运行时 API 与 HTTP 集成。"""
from __future__ import annotations

import http.client
import json
import shutil
import tempfile
import unittest
from pathlib import Path

from navigation.custom_topology import (
    CustomTopologyStore, build_custom_graph, normalize_doc,
    payload_from_graph, route_key,
)
from tests.test_phase7_web import EngineHarness
from web.server import BotWebServer

ROOT = Path(__file__).resolve().parent.parent


def _sample_doc(map_id=104040000, name="自定义测试图"):
    return {
        "map_id": map_id,
        "map_name": name,
        "platforms": [
            {"id": 1, "x1": 0, "x2": 220, "y": 200},
            {"id": 2, "x1": 40, "x2": 260, "y": 100},
            {"id": 3, "x1": 0, "x2": 120, "y": -20},
            {"id": 4, "x1": 300, "x2": 420, "y": -20},
        ],
        "ropes": [
            {"id": 1, "x": 80, "y1": -20, "y2": 100},
            {"id": 2, "x": 180, "y1": 100, "y2": 200},
        ],
        "manual_routes": [
            {"from_id": 3, "to_id": 4, "action": "JUMP_RIGHT",
             "takeoff_x": 100, "landing_x": 360},
            {"from_id": 3, "to_id": 1, "action": "DOWN_JUMP",
             "takeoff_x": 40, "landing_x": 120},
        ],
        "blocked_routes": [],
        "auto_connect": True,
    }


class TestCustomTopologyModel(unittest.TestCase):
    def test_normalize_assigns_ids_and_rejects_invalid(self):
        doc = normalize_doc({
            "map_id": 5,
            "map_name": " 测试 ",
            "platforms": [
                {"x1": 100, "x2": 0, "y": 50},
                {"id": 1, "x1": 0, "x2": 100, "y": 20},
            ],
            "ropes": [{"x": 30, "y1": 10, "y2": 60}],
            "blocked_routes": ["1>1:JUMP_LEFT:0", "bad-key", "1>1:UNKNOWN:0"],
            "auto_connect": False,
        })
        self.assertEqual(doc["map_id"], 5)
        self.assertEqual(doc["map_name"], "测试")
        self.assertEqual(len(doc["platforms"]), 2)
        xs = sorted((p["x1"], p["x2"]) for p in doc["platforms"])
        self.assertEqual(xs[0], (0, 100))
        self.assertEqual(len({p["id"] for p in doc["platforms"]}), 2)
        self.assertTrue(all(r["y1"] < r["y2"] for r in doc["ropes"]))
        self.assertEqual(doc["blocked_routes"], [])
        self.assertFalse(doc["auto_connect"])
        with self.assertRaises(ValueError):
            normalize_doc({"map_id": 5, "platforms": [{"x1": 0, "x2": 0, "y": 0}]})
        with self.assertRaises(ValueError):
            normalize_doc({"map_id": -1, "platforms": []})

    def test_build_graph_auto_connect_rope_binding_and_edge_points(self):
        doc = normalize_doc(_sample_doc())
        graph = build_custom_graph(doc)
        self.assertEqual(len(graph.nodes), 4)
        self.assertEqual(len(graph.ladder_ropes), 2)
        for r in graph.ladder_ropes:
            self.assertIsNotNone(r.top_platform_id)
            self.assertIsNotNone(r.bottom_platform_id)
        keys = {route_key(e.from_id, e.to_id, e.action, e.ladder_id) for e in graph.edges}
        self.assertIn(route_key(1, 2, "CLIMB_UP", 2), keys)
        self.assertIn(route_key(2, 1, "CLIMB_DOWN", 2), keys)
        self.assertIn(route_key(3, 4, "JUMP_RIGHT", None), keys)
        self.assertIn(route_key(3, 1, "DOWN_JUMP", None), keys)
        payload = payload_from_graph(
            graph, doc, {"platforms": 4, "ropes": 2, "ropes_bound": 2,
                         "edges": len(graph.edges), "strongly_connected": True},
            exists=True, active=True, source="saved", cliff_margin=12.0)
        pts = payload["edge_points"]
        kinds = {p["kind"] for p in pts}
        self.assertTrue({"edge", "safe", "rope", "takeoff", "landing"} <= kinds)
        # 每个平台都被自动划分为左右边缘 + 安全区边界
        for pid in (1, 2, 3, 4):
            self.assertTrue(any(p["platform_id"] == pid and p["kind"] == "edge" for p in pts))
            self.assertTrue(any(p["platform_id"] == pid and p["kind"] == "safe" for p in pts))
            self.assertEqual(len(payload["safe_ranges"][pid]), 2)
        routes = {r["key"]: r for r in payload["routes"]}
        self.assertTrue(routes[route_key(3, 4, "JUMP_RIGHT", None)]["manual"])
        self.assertTrue(routes[route_key(1, 2, "CLIMB_UP", 2)]["auto"])

    def test_blocked_route_removed_and_manual_overrides(self):
        doc = _sample_doc()
        doc["manual_routes"] = []
        doc["blocked_routes"] = [route_key(3, 4, "JUMP_RIGHT", None)]
        graph = build_custom_graph(normalize_doc(doc))
        keys = {route_key(e.from_id, e.to_id, e.action, e.ladder_id) for e in graph.edges}
        self.assertNotIn(route_key(3, 4, "JUMP_RIGHT", None), keys)
        # 手动航线优先于删除标记（用户重新添加时恢复）
        graph2 = build_custom_graph(normalize_doc(dict(
            doc, blocked_routes=[route_key(3, 4, "JUMP_RIGHT", None)],
            manual_routes=[{"from_id": 3, "to_id": 4, "action": "JUMP_RIGHT",
                            "takeoff_x": 90, "landing_x": 350}])))
        keys2 = {route_key(e.from_id, e.to_id, e.action, e.ladder_id) for e in graph2.edges}
        self.assertIn(route_key(3, 4, "JUMP_RIGHT", None), keys2)

    def test_store_roundtrip_and_delete(self):
        tmp = tempfile.mkdtemp(prefix="mxd_custom_store_")
        self.addCleanup(shutil.rmtree, tmp, True)
        store = CustomTopologyStore(tmp, "custom")
        doc = normalize_doc(_sample_doc(777, "存储测试"))
        fp = store.save(doc)
        self.assertTrue(Path(fp).is_file())
        loaded = store.load(777)
        self.assertEqual(loaded["map_name"], "存储测试")
        self.assertEqual(len(loaded["platforms"]), 4)
        self.assertTrue(store.exists(777))
        self.assertTrue(store.delete(777))
        self.assertIsNone(store.load(777))


class TestCustomTopologyRuntime(EngineHarness):
    def _engine(self):
        eng = self._make()
        eng.running = True
        tmp = tempfile.mkdtemp(prefix="mxd_custom_rt_")
        self.addCleanup(shutil.rmtree, tmp, True)
        nav = dict(eng.cfg.get("navigation") or {})
        nav["custom_topology_dir"] = tmp
        eng.cfg["navigation"] = nav
        return eng

    def test_get_save_activate_uses_custom_graph_for_full_map(self):
        eng = self._engine()
        draft = eng.get_custom_topology(104040000)
        self.assertTrue(draft["ok"])
        self.assertEqual(draft["source"], "auto_map")
        self.assertGreater(len(draft["platforms"]), 0)
        saved = eng.save_custom_topology(_sample_doc(104040000, "手动绘制图"))
        self.assertTrue(saved["ok"])
        self.assertTrue(saved["saved"])
        self.assertTrue(saved["exists"])
        self.assertEqual(len(saved["platforms"]), 4)
        act = eng.activate_custom_topology(104040000)
        self.assertTrue(act["ok"])
        self.assertTrue(act["activated"])
        self.assertTrue(act["map_loaded"])
        self.assertEqual(eng.map_id, 104040000)
        self.assertEqual(eng.map_name, "手动绘制图")
        self.assertTrue(eng.topology_entry.get("custom"))
        self.assertEqual(len(eng.topology_entry["graph"].nodes), 4)
        self.assertTrue(act["active"])
        # 自定义拓扑全图巡逻可以直接启动（不依赖原图拓扑）
        calls = []
        eng.set_fsm_patrol = lambda enabled, **kw: (calls.append((enabled, kw)) or
                                                    {"ok": True, "fsm_patrol": {}})
        res = eng.set_patrol_mode("full_map")
        self.assertTrue(res.get("ok"))
        self.assertEqual(res.get("patrol_mode"), "full_map")
        self.assertTrue(calls and calls[0][0] is True)
        # 视图数据也切换到自定义拓扑
        topo = eng._topology_payload()
        self.assertTrue(topo["custom"])
        self.assertEqual(topo["platforms"], 4)
        self.assertEqual(topo["edges"], len(eng.topology_entry["graph"].edges))

    def test_http_custom_topology_flow_and_delete(self):
        eng = self._engine()
        eng.set_fsm_patrol = lambda enabled, **kw: {"ok": True, "fsm_patrol": {}}
        srv = BotWebServer(eng, "127.0.0.1", 0).start()
        self.addCleanup(srv.stop)

        def req(method, path, body=None):
            conn = http.client.HTTPConnection("127.0.0.1", srv.port, timeout=4)
            try:
                payload = None
                hdrs = {"Sec-Fetch-Site": "same-origin"}
                if body is not None:
                    payload = json.dumps(body).encode("utf-8")
                    hdrs["Content-Type"] = "application/json"
                conn.request(method, path, body=payload, headers=hdrs)
                resp = conn.getresponse()
                raw = resp.read()
                return resp.status, (json.loads(raw.decode("utf-8")) if raw else {})
            finally:
                conn.close()

        st, r = req("POST", "/api/command", dict(_sample_doc(104040000, "HTTP图"),
                                                 action="custom_topology_get", map_id=104040000))
        self.assertEqual(st, 200)
        self.assertTrue(r["ok"])
        self.assertEqual(r["map_id"], 104040000)
        st, r = req("POST", "/api/command", dict(_sample_doc(104040000, "HTTP图"),
                                                 action="custom_topology_save", activate=True))
        self.assertEqual(st, 200)
        self.assertTrue(r["ok"], r)
        self.assertTrue(r["saved"])
        self.assertTrue(r["activated"])
        self.assertTrue(r["active"])
        st, topo = req("GET", "/api/topology")
        self.assertEqual(st, 200)
        self.assertTrue(topo.get("custom"))
        self.assertEqual(len(topo.get("platforms", [])), 4)
        st, r2 = req("POST", "/api/command", {"action": "set_patrol_mode", "mode": "full_map"})
        self.assertEqual(st, 200)
        self.assertTrue(r2.get("ok"))
        self.assertEqual(r2.get("patrol_mode"), "full_map")
        st, r3 = req("POST", "/api/command",
                     {"action": "custom_topology_delete", "map_id": 104040000})
        self.assertEqual(st, 200)
        self.assertTrue(r3["ok"])
        self.assertTrue(r3["deleted"])
        self.assertFalse(eng.topology_entry.get("custom") if eng.topology_entry else False)
        st, topo2 = req("GET", "/api/topology")
        self.assertFalse(topo2.get("custom", False))


if __name__ == "__main__":
    unittest.main()
