"""Doc 04 topology runtime service: build/cache/inspect real map topology, plan platform routes."""
from __future__ import annotations

import os
import time
from collections import Counter
from pathlib import Path
from typing import Optional

from navigation.topology_doc04 import (
    PlatformGraph, PlatformGraphBuilder, WorldRoutePlanner,
    load_topology_cache, save_topology_cache, topology_source_signature,
)

ROOT = Path(__file__).resolve().parents[1]


class TopologyService:
    def __init__(self, cfg: dict | None = None, root: str | Path | None = None):
        cfg = cfg or {}
        md = cfg.get("map_data") or {}
        nav = cfg.get("navigation") or {}
        self.root = Path(root) if root else ROOT
        self.maps_dir = str(md.get("maps_dir") or "")
        self.map_base_dir = md.get("map_base_dir")
        self.minimap_dir = md.get("minimap_dir")
        self.map_names_csv = md.get("map_names_csv")
        self.name_overrides = md.get("name_overrides") or {}
        self.match_log = md.get("map_names_csv")
        self.merge_short_platforms = bool(nav.get("merge_short_platforms", True))
        self.enable_teleport = bool(nav.get("enable_teleport", False))
        self.teleport_distance_px = float(nav.get("teleport_distance_px", 150.0))
        cache_dir = nav.get("topology_cache_dir") or "assets/topology_cache"
        p = Path(cache_dir)
        self.cache_dir = p if p.is_absolute() else (self.root / p)
        from navigation.custom_topology import CustomTopologyStore, build_custom_graph
        self.custom_store = CustomTopologyStore(
            self.root, nav.get("custom_topology_dir") or "assets/custom_topology")
        self._build_custom_graph = build_custom_graph
        self.memory: dict[tuple, dict] = {}
        self.last_error = ""
        self._world_planner: Optional[WorldRoutePlanner] = None

    def invalidate(self, map_id: int) -> None:
        """清除指定地图的拓扑内存缓存（自定义拓扑保存/删除后调用）。"""
        mid = int(map_id)
        for k in list(self.memory.keys()):
            if isinstance(k, tuple) and k and k[0] == mid:
                self.memory.pop(k, None)

    def _teleport_mode(self) -> str:
        return ("tp%d" % int(round(self.teleport_distance_px))) if self.enable_teleport else "off"

    def _cache_path(self, map_id: int) -> str:
        mode = "merged" if self.merge_short_platforms else "raw"
        suffix = "_" + mode
        if self.enable_teleport:
            suffix += "_" + self._teleport_mode()
        return str(self.cache_dir / ("%d%s.json" % (int(map_id), suffix)))

    def _source_signature(self, map_id: int) -> dict:
        paths = []
        if self.maps_dir:
            paths.append(str(Path(self.maps_dir) / ("%d.json" % int(map_id))))
        calib = self.root / "assets" / "minimap_x_calibrations.json"
        if calib.is_file():
            paths.append(str(calib))
        return topology_source_signature(paths)

    def get_graph(self, map_id: int, map_name: str = "") -> dict:
        map_id = int(map_id)
        # 自定义拓扑优先于自动构建/缓存拓扑
        custom_doc = self.custom_store.load(map_id)
        if custom_doc is not None:
            cpath = self.custom_store.path(map_id)
            try:
                st = os.stat(cpath)
                custom_sig = (int(st.st_mtime_ns), int(st.st_size))
            except OSError:
                custom_sig = (0, 0)
            ckey = (map_id, "custom", custom_sig)
            if ckey in self.memory:
                return self.memory[ckey]
            graph = self._build_custom_graph(custom_doc)
            if not graph.map_name and map_name:
                graph.map_name = str(map_name)
            summary = self._build_summary(graph)
            entry = {
                "graph": graph,
                "summary": summary,
                "cache_hit": False,
                "custom": True,
                "cache_path": cpath,
                "source_signature": {"custom": {"mtime_ns": custom_sig[0], "size": custom_sig[1]}},
                "built_ts": time.time(),
                "error": "",
            }
            self.memory[ckey] = entry
            self.last_error = ""
            return entry
        key = (map_id, self.merge_short_platforms, self.enable_teleport,
               round(self.teleport_distance_px, 2))
        if key in self.memory:
            return self.memory[key]
        if not self.maps_dir:
            raise ValueError("map_data.maps_dir not configured")
        sig = self._source_signature(map_id)
        cache_path = self._cache_path(map_id)
        tele_mode = self._teleport_mode()
        graph = load_topology_cache(cache_path, source_signature=sig,
                                    merge_short_platforms=self.merge_short_platforms,
                                    teleport_mode=tele_mode)
        cache_hit = graph is not None
        error = ""
        if graph is None:
            from map_data.map_loader import load_map
            md = load_map(map_id, self.maps_dir, self.map_base_dir,
                          name_overrides=self.name_overrides or None,
                          minimap_dir=self.minimap_dir,
                          names_csv=self.map_names_csv)
            graph = PlatformGraphBuilder.build_from_map_dict(
                md, merge_short_platforms=self.merge_short_platforms,
                enable_teleport=self.enable_teleport,
                teleport_distance_px=self.teleport_distance_px)
            try:
                save_topology_cache(graph, cache_path, source_signature=sig,
                                    merge_short_platforms=self.merge_short_platforms,
                                    teleport_mode=tele_mode)
            except Exception as exc:  # noqa: BLE001
                error = "cache_write_failed: %r" % (exc,)
        if not graph.map_name and map_name:
            graph.map_name = str(map_name)
        summary = self._build_summary(graph)
        entry = {
            "graph": graph,
            "summary": summary,
            "cache_hit": cache_hit,
            "cache_path": cache_path,
            "source_signature": sig,
            "built_ts": time.time(),
            "error": error,
        }
        self.memory[key] = entry
        self.last_error = error
        return entry

    @staticmethod
    def _build_summary(graph: PlatformGraph) -> dict:
        n = len(graph.nodes)
        reach = {}
        min_reach = n
        for node in graph.nodes:
            seen = {node.id}
            stack = [node.id]
            while stack:
                u = stack.pop()
                for e in graph.get_outgoing_edges(u):
                    if e.to_id not in seen:
                        seen.add(e.to_id)
                        stack.append(e.to_id)
            reach[node.id] = len(seen)
            min_reach = min(min_reach, len(seen))
        action_counts = Counter(e.action for e in graph.edges)
        bound = sum(1 for r in graph.ladder_ropes
                    if r.top_platform_id is not None and r.bottom_platform_id is not None)
        portal_types = Counter(str(int(p.get("type", p.get("pt", -1)))) for p in graph.portals)
        return {
            "map_id": int(graph.map_id),
            "map_name": graph.map_name,
            "platforms": n,
            "ropes": len(graph.ladder_ropes),
            "ropes_bound": bound,
            "edges": len(graph.edges),
            "actions": dict(action_counts),
            "portals": len(graph.portals),
            "portals_by_type": dict(portal_types),
            "strongly_connected": bool(n > 0 and min_reach == n),
            "min_reach_nodes": int(min_reach),
            "ladders": [
                {"id": r.id, "x": r.x, "y1": r.y1, "y2": r.y2, "is_ladder": bool(r.is_ladder),
                 "top_platform_id": r.top_platform_id, "bottom_platform_id": r.bottom_platform_id,
                 "length": round(float(r.length), 1)}
                for r in graph.ladder_ropes
            ],
        }

    @staticmethod
    def platform_at(graph: PlatformGraph, wx: float, wy: float | None = None,
                    x_tol: float = 12.0, y_tol: float = 130.0) -> dict:
        """Locate the platform matching a world position; returns best candidate with diagnostics."""
        best = None
        for n in graph.nodes:
            if not (n.x_min - x_tol <= wx <= n.x_max + x_tol):
                continue
            cx = min(max(float(wx), float(n.x_min)), float(n.x_max))
            sy = float(n.surface_y_at(cx))
            dy = None if wy is None else abs(float(wy) - sy)
            if wy is not None and dy is not None and dy > y_tol:
                continue
            score = dy if dy is not None else abs(cx - float(wx))
            if best is None or score < best[0]:
                best = (score, n, sy, dy)
        if best is None and wy is not None:
            # fall back to nearest platform by horizontal distance + vertical distance
            for n in graph.nodes:
                cx = min(max(float(wx), float(n.x_min)), float(n.x_max))
                sy = float(n.surface_y_at(cx))
                dx = abs(cx - float(wx))
                dy = abs(float(wy) - sy)
                score = dx * 2.0 + dy
                if best is None or score < best[0]:
                    best = (score, n, sy, dy)
        if best is None:
            return {"platform_id": None, "surface_y": None, "dy": None, "on_platform": False}
        _score, node, sy, dy = best
        dx_edge = 0.0 if node.x_min <= wx <= node.x_max else min(abs(wx - node.x_min), abs(wx - node.x_max))
        on_platform = bool(node.x_min <= wx <= node.x_max and (dy is None or dy <= 60.0))
        return {"platform_id": node.id, "surface_y": round(sy, 1),
                "dy": None if dy is None else round(float(dy), 1),
                "dx": round(float(dx_edge), 1), "on_platform": on_platform,
                "layer": node.layer}

    @staticmethod
    def _goal_platform(graph: PlatformGraph, goal_pid: int | None, goal_x: float | None,
                       goal_y: float | None) -> Optional[int]:
        if goal_pid is not None and graph.node(int(goal_pid)) is not None:
            return int(goal_pid)
        if goal_x is None:
            return None
        best = None
        for n in graph.nodes:
            if not (n.x_min - 12.0 <= goal_x <= n.x_max + 12.0):
                continue
            sy = float(n.surface_y_at(min(max(goal_x, n.x_min), n.x_max)))
            score = 0.0 if goal_y is None else abs(float(goal_y) - sy)
            if best is None or score < best[0]:
                best = (score, n.id)
        if best is None:
            # nearest by horizontal distance to goal_x
            for n in graph.nodes:
                cx = min(max(float(goal_x), float(n.x_min)), float(n.x_max))
                score = abs(cx - float(goal_x))
                if best is None or score < best[0]:
                    best = (score, n.id)
        return best[1] if best else None

    @staticmethod
    def serialize_edges(edges) -> list[dict]:
        out = []
        for e in edges or []:
            out.append({
                "from_id": e.from_id, "to_id": e.to_id, "action": e.action,
                "cost": round(float(e.cost), 3), "trigger_x": e.trigger_x,
                "trigger_x_range": list(e.trigger_x_range) if e.trigger_x_range else None,
                "landing_x": e.landing_x,
                "landing_x_range": list(e.landing_x_range) if e.landing_x_range else None,
                "target_y": e.target_y, "ladder_id": e.ladder_id,
                "is_rope": bool(e.is_rope), "description": e.description,
            })
        return out

    def plan(self, graph: PlatformGraph, wx: float, wy: float,
             goal_pid: int | None = None, goal_x: float | None = None,
             goal_y: float | None = None,
             edge_penalty_fn=None, allow_run_jump: bool = True) -> dict:
        start = self.platform_at(graph, wx, wy)
        start_pid = start.get("platform_id")
        goal_pid_resolved = self._goal_platform(graph, goal_pid, goal_x, goal_y)
        out = {"ok": False, "map_id": graph.map_id, "map_name": graph.map_name,
               "start": start, "goal_pid": goal_pid_resolved, "steps": [],
               "total_cost": None, "error": ""}
        if start_pid is None:
            out["error"] = "start platform not found"
            return out
        if goal_pid_resolved is None:
            out["error"] = "goal platform not found"
            return out
        edges = graph.find_path(int(start_pid), int(goal_pid_resolved),
                                allow_run_jump=allow_run_jump,
                                edge_penalty_fn=edge_penalty_fn)
        if edges is None:
            out["error"] = "no path %s -> %s" % (start_pid, goal_pid_resolved)
            return out
        out.update(ok=True, steps=self.serialize_edges(edges),
                   total_cost=round(sum(float(e.cost) for e in edges), 3),
                   start_pid=int(start_pid), goal_pid=int(goal_pid_resolved))
        return out

    def world_planner(self) -> WorldRoutePlanner:
        if self._world_planner is not None:
            return self._world_planner
        planner = WorldRoutePlanner()
        if not self.maps_dir:
            self._world_planner = planner
            return planner
        d = Path(self.maps_dir)
        if not d.is_dir():
            self._world_planner = planner
            return planner
        import json
        for p in d.glob("*.json"):
            if not p.stem.isdigit():
                continue
            try:
                with open(p, "r", encoding="utf-8-sig") as fh:
                    data = json.load(fh)
            except Exception:  # noqa: BLE001
                continue
            mid = int(data.get("mapId") or p.stem)
            portals = data.get("portals") or []
            if isinstance(portals, dict):
                portals = list(portals.values())
            for portal in portals:
                if not isinstance(portal, dict):
                    continue
                if int(portal.get("type", portal.get("pt", -1)) or -1) != 2:
                    continue
                tm = portal.get("toMap", portal.get("tm"))
                try:
                    tm_i = int(tm)
                except (TypeError, ValueError):
                    continue
                if tm_i in (0, 999999999) or tm_i == mid:
                    continue
                norm = dict(portal)
                if not norm.get("name"):
                    norm["name"] = norm.get("portalName", "")
                planner.add_edge(mid, tm_i, norm)
        self._world_planner = planner
        return planner

    def world_route(self, start_map: int, goal_map: int) -> dict:
        planner = self.world_planner()
        edges = planner.route_edges(int(start_map), int(goal_map))
        if edges is None:
            return {"ok": False, "start_map": int(start_map), "goal_map": int(goal_map),
                    "route_maps": None, "edges": [], "error": "no world route"}
        route_edges = []
        try:
            start_graph = self.get_graph(int(start_map))["graph"]
        except Exception:  # noqa: BLE001
            start_graph = None
        for e in edges:
            p = e.get("source_portal") or {}
            src_pid = e.get("source_platform_id")
            if src_pid is None and start_graph is not None and int(e["source_map"]) == int(start_map):
                try:
                    at = self.platform_at(start_graph, float(p.get("x")), float(p.get("y")))
                    src_pid = at.get("platform_id")
                except Exception:  # noqa: BLE001
                    src_pid = None
            route_edges.append({
                "source_map": int(e["source_map"]), "target_map": int(e["target_map"]),
                "portal_name": p.get("name") or p.get("portalName") or "",
                "portal_x": p.get("x"), "portal_y": p.get("y"),
                "source_platform_id": src_pid,
                "to_name": p.get("toName") or p.get("tn") or "",
            })
        return {"ok": True, "start_map": int(start_map), "goal_map": int(goal_map),
                "route_maps": planner.route_maps(int(start_map), int(goal_map)),
                "edges": route_edges, "error": ""}
