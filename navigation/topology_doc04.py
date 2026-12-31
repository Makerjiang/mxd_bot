"""Doc 04: topology modeling, action-edge generation, platform A*, patrol, world route, waypoints, cache."""
from __future__ import annotations

import heapq
import json
import math
import os
import time
from dataclasses import asdict, dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

GRAVITY = 2000.0
JUMP_VY0 = -555.0
JUMP_VX = 125.0
MAX_AIR_HORIZONTAL_SEC = 0.5
CACHE_VERSION = 2
CACHE_SCHEMA = 2


def _get(md, *names, default=None):
    if isinstance(md, dict):
        for n in names:
            if n in md and md[n] is not None:
                return md[n]
        return default
    for n in names:
        if hasattr(md, n):
            v = getattr(md, n)
            if v is not None:
                return v
    return default


def _norm_foothold(f) -> dict:
    if isinstance(f, dict):
        return {"id": int(_get(f, "id", default=0)), "x1": float(_get(f, "x1", default=0)),
                "y1": float(_get(f, "y1", default=0)), "x2": float(_get(f, "x2", default=0)),
                "y2": float(_get(f, "y2", default=0)), "prev": int(_get(f, "prev", default=0) or 0),
                "next": int(_get(f, "next", default=0) or 0)}
    return {"id": int(getattr(f, "id", 0)), "x1": float(f.x1), "y1": float(f.y1),
            "x2": float(f.x2), "y2": float(f.y2),
            "prev": int(getattr(f, "prev", 0) or 0), "next": int(getattr(f, "next", 0) or 0)}


def _iter_raw_footholds(md) -> List[dict]:
    raw = _get(md, "footholds", default=[]) or []
    if isinstance(raw, dict):
        raw = list(raw.values())
    return [_norm_foothold(f) for f in raw]


def _norm_rope(r) -> dict:
    if isinstance(r, dict):
        return {"id": int(_get(r, "id", default=0)), "x": float(_get(r, "x", default=0)),
                "y1": float(_get(r, "y1", "top_y", default=0)),
                "y2": float(_get(r, "y2", "bottom_y", default=0)),
                "is_ladder": bool(_get(r, "is_ladder", "isLadder", "ladder", default=False))}
    return {"id": int(getattr(r, "id", 0)), "x": float(r.x),
            "y1": float(getattr(r, "top_y", getattr(r, "y1", 0.0))),
            "y2": float(getattr(r, "bottom_y", getattr(r, "y2", 0.0))),
            "is_ladder": bool(getattr(r, "is_ladder", False))}


def _norm_portal(p) -> dict:
    if isinstance(p, dict):
        d = dict(p)
    else:
        d = {"type": getattr(p, "type", getattr(p, "pt", -1)),
             "pt": getattr(p, "pt", getattr(p, "type", -1)),
             "x": getattr(p, "x", 0), "y": getattr(p, "y", 0),
             "tm": getattr(p, "to_map", None), "toMap": getattr(p, "to_map", None),
             "tn": getattr(p, "to_name", ""), "toName": getattr(p, "to_name", ""),
             "name": getattr(p, "name", ""), "index": getattr(p, "index", 0)}
    if "toMap" not in d and "tm" in d:
        d["toMap"] = d.get("tm")
    if "tm" not in d and "toMap" in d:
        d["tm"] = d.get("toMap")
    if "toName" not in d and "tn" in d:
        d["toName"] = d.get("tn")
    if "tn" not in d and "toName" in d:
        d["tn"] = d.get("toName")
    if "type" not in d:
        d["type"] = d.get("pt", -1)
    if "pt" not in d:
        d["pt"] = d.get("type", -1)
    if not d.get("name") and d.get("portalName"):
        d["name"] = d.get("portalName")
    return d


@dataclass
class PlatformNode:
    id: int
    x_min: int
    x_max: int
    y: int
    length: int
    layer: int = 0
    foothold_ids: List[int] = field(default_factory=list)
    raw_lines: List[Dict[str, float]] = field(default_factory=list)
    # 轨迹自校准元数据（由 TopologyCalibrator 写回 topology.json）
    verified_min_x: Optional[float] = None
    verified_max_x: Optional[float] = None
    calibrated_count: int = 0
    confidence: float = 0.0
    fitted_lines: List[Dict[str, float]] = field(default_factory=list)

    def surface_y_at(self, x: float) -> float:
        candidates: List[float] = []
        # 已校准的分段线性拟合优先于初稿 raw_lines
        for line in (self.fitted_lines or []):
            x1, y1 = float(line["x1"]), float(line["y1"])
            x2, y2 = float(line["x2"]), float(line["y2"])
            dx = x2 - x1
            if abs(dx) < 1e-9:
                if abs(x - x1) <= 1.0:
                    candidates.append(y1)
                continue
            if min(x1, x2) - 1e-6 <= x <= max(x1, x2) + 1e-6:
                ratio = (x - x1) / dx
                candidates.append(y1 + ratio * (y2 - y1))
        for line in self.raw_lines:
            x1, y1 = float(line["x1"]), float(line["y1"])
            x2, y2 = float(line["x2"]), float(line["y2"])
            dx = x2 - x1
            if abs(dx) < 1e-9:
                continue
            if min(x1, x2) <= x <= max(x1, x2):
                ratio = (x - x1) / dx
                candidates.append(y1 + ratio * (y2 - y1))
        if candidates:
            return min(candidates, key=lambda v: abs(v - self.y))
        return float(self.y)

    @property
    def center_x(self) -> float:
        return (self.x_min + self.x_max) / 2.0


@dataclass
class LadderRopeNode:
    id: int
    x: int
    y1: int
    y2: int
    is_ladder: bool = False
    bottom_platform_id: Optional[int] = None
    top_platform_id: Optional[int] = None
    # 轨迹自校准元数据
    verified_x: Optional[float] = None
    verified_top_y: Optional[float] = None
    verified_bottom_y: Optional[float] = None
    calibrated_count: int = 0
    confidence: float = 0.0

    @property
    def length(self) -> float:
        return abs(float(self.y2) - float(self.y1))


@dataclass
class PlatformEdge:
    from_id: int
    to_id: int
    action: str
    cost: float
    trigger_x: Optional[int] = None
    trigger_x_range: Optional[Tuple[int, int]] = None
    landing_x: Optional[float] = None
    target_y: Optional[int] = None
    ladder_id: Optional[int] = None
    is_rope: bool = False
    description: str = ""
    takeoff_x: Optional[float] = None
    takeoff_x_range: Optional[Tuple[float, float]] = None
    landing_x_range: Optional[Tuple[float, float]] = None
    # 轨迹自校准元数据（跳边验证/回退/惩罚）
    calibrated_count: int = 0
    fail_count: int = 0
    confidence: float = 0.0
    takeoff_offset: float = 0.0
    penalty_weight: float = 0.0


def jump_landing_x(launch_x: float, source_y: float, target_y: float,
                   direction: str, vy0: float = JUMP_VY0, g: float = GRAVITY,
                   vx: float = JUMP_VX) -> Optional[float]:
    dy = float(target_y) - float(source_y)
    disc = vy0 * vy0 + 2.0 * g * dy
    if disc < 0:
        return None
    air_time = (-vy0 + math.sqrt(disc)) / g
    travel = vx * min(MAX_AIR_HORIZONTAL_SEC, air_time)
    return float(launch_x) + (travel if direction == "right" else -travel)


def natural_fall_time(drop_y: float, gravity: float = GRAVITY, terminal: float = 670.0) -> float:
    drop = max(0.0, float(drop_y))
    terminal_t = terminal / gravity
    terminal_y = 0.5 * gravity * terminal_t * terminal_t
    if drop <= terminal_y:
        return math.sqrt(2.0 * drop / gravity)
    return terminal_t + (drop - terminal_y) / terminal


class PlatformGraphBuilder:
    @staticmethod
    def build_from_map_dict(map_data, merge_short_platforms: bool = True,
                            enable_teleport: bool = False,
                            teleport_distance_px: float = 150.0) -> "PlatformGraph":
        map_id = int(_get(map_data, "id", "map_id", "mapId", default=0) or 0)
        map_info = _get(map_data, "mapInfo", default={}) or {}
        map_name = str(_get(map_data, "name", "map_name", "mapName", default="")
                       or (map_info.get("mapName") if isinstance(map_info, dict) else "") or "")
        raw_footholds = _iter_raw_footholds(map_data)
        raw_ropes = [_norm_rope(r) for r in (_get(map_data, "ladderRopes", "ropes", default=[]) or [])]
        portals = [_norm_portal(p) for p in (_get(map_data, "portals", default=[]) or [])]

        graph = PlatformGraph(map_id=map_id, map_name=map_name,
                              vr_bounds=_get(map_data, "vrBounds", "vr_bounds", default=None),
                              minimap_meta=_get(map_data, "miniMap", "minimap_meta", default=None),
                              portals=portals)
        foothold_lines_by_id: Dict[int, dict] = {f["id"]: f for f in raw_footholds}
        graph.foothold_lines_by_id = foothold_lines_by_id
        standable = [f for f in raw_footholds if abs(f["x2"] - f["x1"]) >= 2.0]

        nodes = _cluster_and_merge(standable, merge_short_platforms)
        _assign_layers(nodes)
        for n in nodes:
            graph.add_node(n)

        for r in raw_ropes:
            lr = LadderRopeNode(id=int(r["id"]), x=int(round(r["x"])),
                                y1=int(round(r["y1"])), y2=int(round(r["y2"])),
                                is_ladder=bool(r["is_ladder"]))
            lr.bottom_platform_id = _bind_endpoint(graph.nodes, lr.x, lr.y2, bottom=True)
            lr.top_platform_id = _bind_endpoint(graph.nodes, lr.x, lr.y1, bottom=False)
            graph.ladder_ropes.append(lr)

        _generate_climb_edges(graph)
        _generate_down_jump_edges(graph)
        _generate_jump_edges(graph)
        _generate_walk_drop_edges(graph)
        if enable_teleport and teleport_distance_px > 0:
            _generate_teleport_edges(graph, float(teleport_distance_px))
        _generate_same_map_portal_edges(graph)
        graph.register_edges()
        return graph


def _cluster_and_merge(standable: List[dict], merge_short_platforms: bool = True) -> List[PlatformNode]:
    if not standable:
        return []
    by_id = {f["id"]: f for f in standable}
    parent = {f["id"]: f["id"] for f in standable}

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for f in standable:
        if f.get("next") in by_id:
            union(f["id"], f["next"])
        if f.get("prev") in by_id:
            union(f["id"], f["prev"])

    chains: Dict[int, List[dict]] = {}
    for f in standable:
        chains.setdefault(find(f["id"]), []).append(f)
    chain_list = [sorted(v, key=lambda s: (min(s["x1"], s["x2"]), s["id"])) for v in chains.values()]

    if merge_short_platforms:
        merged = True
        while merged:
            merged = False
            for i in range(len(chain_list)):
                for j in range(i + 1, len(chain_list)):
                    a, b = chain_list[i], chain_list[j]
                    ay = sum((l["y1"] + l["y2"]) / 2.0 for l in a) / len(a)
                    by = sum((l["y1"] + l["y2"]) / 2.0 for l in b) / len(b)
                    if abs(ay - by) > 12.0:
                        continue
                    ax1 = min(min(l["x1"], l["x2"]) for l in a)
                    ax2 = max(max(l["x1"], l["x2"]) for l in a)
                    bx1 = min(min(l["x1"], l["x2"]) for l in b)
                    bx2 = max(max(l["x1"], l["x2"]) for l in b)
                    gap = max(ax1 - bx2, bx1 - ax2)
                    if gap <= 20.0:
                        chain_list[i] = sorted(a + b, key=lambda s: (min(s["x1"], s["x2"]), s["id"]))
                        chain_list.pop(j)
                        merged = True
                        break
                if merged:
                    break
    chain_list.sort(key=lambda ch: min(min(l["x1"], l["x2"]) for l in ch))
    nodes: List[PlatformNode] = []
    for idx, ch in enumerate(chain_list, start=1):
        x_min = int(round(min(min(l["x1"], l["x2"]) for l in ch)))
        x_max = int(round(max(max(l["x1"], l["x2"]) for l in ch)))
        ys = [(l["y1"] + l["y2"]) / 2.0 for l in ch]
        y = int(round(sum(ys) / len(ys)))
        nodes.append(PlatformNode(id=idx, x_min=x_min, x_max=x_max, y=y,
                                  length=x_max - x_min,
                                  foothold_ids=[l["id"] for l in ch],
                                  raw_lines=[{"x1": l["x1"], "y1": l["y1"], "x2": l["x2"], "y2": l["y2"]} for l in ch]))
    return nodes


def _assign_layers(nodes: List[PlatformNode]) -> None:
    ys = sorted({n.y for n in nodes}, reverse=True)
    layer_for = {y: i + 1 for i, y in enumerate(ys)}
    for n in nodes:
        n.layer = layer_for.get(n.y, 1)


# WZ ladder/rope bottom endpoints intentionally stop above the floor (character sprite height);
# real maps need up to ~72px (extreme edge ~110px) vertical tolerance to bind the landing platform.
BOTTOM_BIND_DIFF_MIN = -130.0
BOTTOM_BIND_DIFF_MAX = 35.0
TOP_BIND_DIFF_MIN = -20.0
TOP_BIND_DIFF_MAX = 40.0


def _bind_endpoint(nodes: List[PlatformNode], x: float, y: float, bottom: bool) -> Optional[int]:
    best = None
    for n in nodes:
        if not (n.x_min <= x <= n.x_max):
            continue
        diff = float(y) - float(n.y)
        if bottom:
            if not (BOTTOM_BIND_DIFF_MIN <= diff <= BOTTOM_BIND_DIFF_MAX):
                continue
            score = abs(diff)
        else:
            if not (TOP_BIND_DIFF_MIN <= diff <= TOP_BIND_DIFF_MAX):
                continue
            score = abs(diff + 5.0)
        if best is None or score < best[0]:
            best = (score, n.id)
    return best[1] if best else None


def _generate_climb_edges(graph: "PlatformGraph") -> None:
    for lr in graph.ladder_ropes:
        if lr.top_platform_id is None or lr.bottom_platform_id is None:
            continue
        if lr.top_platform_id == lr.bottom_platform_id:
            continue
        up_cost = 2.0 + lr.length / 80.0
        down_cost = 1.5 + lr.length / 100.0
        kind = "梯子" if lr.is_ladder else "绳索"
        graph.edges.append(PlatformEdge(
            from_id=lr.bottom_platform_id, to_id=lr.top_platform_id, action="CLIMB_UP",
            cost=round(up_cost, 3), trigger_x=lr.x, landing_x=float(lr.x),
            target_y=int(graph.node(lr.top_platform_id).y), ladder_id=lr.id,
            is_rope=not lr.is_ladder, description="%s#%d 向上攀爬到平台#%d" % (kind, lr.id, lr.top_platform_id)))
        graph.edges.append(PlatformEdge(
            from_id=lr.top_platform_id, to_id=lr.bottom_platform_id, action="CLIMB_DOWN",
            cost=round(down_cost, 3), trigger_x=lr.x, landing_x=float(lr.x),
            target_y=int(graph.node(lr.bottom_platform_id).y), ladder_id=lr.id,
            is_rope=not lr.is_ladder, description="%s#%d 向下攀爬到平台#%d" % (kind, lr.id, lr.bottom_platform_id)))


def _generate_down_jump_edges(graph: "PlatformGraph") -> None:
    for upper in graph.nodes:
        downs: List[PlatformEdge] = []
        for lower in graph.nodes:
            if lower.id == upper.id:
                continue
            drop = lower.y - upper.y
            if not (35 <= drop <= 320):
                continue
            lo = max(upper.x_min, lower.x_min)
            hi = min(upper.x_max, lower.x_max)
            if hi - lo < 50:
                continue
            safe_lo, safe_hi = lo + 10, hi - 10
            if safe_hi <= safe_lo:
                continue
            tx = lower.center_x if safe_lo <= lower.center_x <= safe_hi else (safe_lo + safe_hi) / 2.0
            downs.append(PlatformEdge(
                from_id=upper.id, to_id=lower.id, action="DOWN_JUMP",
                cost=round(0.18 + drop / 1000.0, 3), trigger_x=int(round(tx)),
                trigger_x_range=(int(round(safe_lo)), int(round(safe_hi))),
                landing_x=float(round(tx)), target_y=int(lower.y),
                description="下跳 平台#%d -> #%d (Δy=%d)" % (upper.id, lower.id, drop)))
        downs.sort(key=lambda e: abs(e.target_y - upper.y) if e.target_y is not None else 0)
        for idx, edge in enumerate(downs):
            if idx > 0 and edge.trigger_x is not None:
                blocked = False
                for other in graph.nodes:
                    if other.id in (upper.id, edge.to_id):
                        continue
                    if not (other.x_min <= edge.trigger_x <= other.x_max):
                        continue
                    if edge.target_y is not None and upper.y + 5 < other.y < edge.target_y - 5:
                        blocked = True
                        break
                if blocked:
                    continue
            graph.edges.append(edge)


def _trajectory_intercepted(graph: "PlatformGraph", launch_x: float, source_y: float, target_y: float,
                            direction: str, source_id: int, target_id: int) -> bool:
    dy = target_y - source_y
    disc = JUMP_VY0 * JUMP_VY0 + 2 * GRAVITY * dy
    if disc < 0:
        return True
    air = (-JUMP_VY0 + math.sqrt(disc)) / GRAVITY
    sign = 1.0 if direction == "right" else -1.0
    prev_y = source_y
    steps = max(4, int(air / 0.02))
    for i in range(1, steps + 1):
        t = air * i / steps
        x = launch_x + sign * JUMP_VX * min(MAX_AIR_HORIZONTAL_SEC, t)
        y = source_y + JUMP_VY0 * t + 0.5 * GRAVITY * t * t
        for n in graph.nodes:
            if n.id in (source_id, target_id):
                continue
            if not (n.x_min - 1 <= x <= n.x_max + 1):
                continue
            if prev_y <= n.y <= y and y >= n.y:
                return True
        prev_y = y
    return False


def _generate_jump_edges(graph: "PlatformGraph") -> None:
    for src in graph.nodes:
        for dst in graph.nodes:
            if src.id == dst.id:
                continue
            dy = dst.y - src.y
            disc = JUMP_VY0 * JUMP_VY0 + 2.0 * GRAVITY * dy
            if disc < 0:
                continue
            air = (-JUMP_VY0 + math.sqrt(disc)) / GRAVITY
            travel = JUMP_VX * min(MAX_AIR_HORIZONTAL_SEC, air)
            for direction in ("left", "right"):
                margin = 20.0
                if src.x_max - src.x_min <= 2 * margin:
                    safe_lo = safe_hi = src.center_x
                    launches = [src.center_x]
                else:
                    safe_lo, safe_hi = src.x_min + margin, src.x_max - margin
                    launches = [safe_lo + (safe_hi - safe_lo) * i / 4.0 for i in range(5)]
                # Analytic feasible launch interval for landing inside target safe span.
                land_lo, land_hi = dst.x_min + 8.0, dst.x_max - 8.0
                if land_hi >= land_lo:
                    if direction == "right":
                        f_lo, f_hi = land_lo - travel, land_hi - travel
                    else:
                        f_lo, f_hi = land_lo + travel, land_hi + travel
                    c_lo, c_hi = max(safe_lo, f_lo), min(safe_hi, f_hi)
                    if c_lo <= c_hi:
                        # add critical launch points so narrow side platforms are not skipped
                        launches.extend([c_lo, c_hi, (c_lo + c_hi) / 2.0])
                seen_launch = set()
                best = None
                safe = []
                for launch in launches:
                    key = round(float(launch), 3)
                    if key in seen_launch:
                        continue
                    seen_launch.add(key)
                    landing = jump_landing_x(launch, src.y, dst.y, direction)
                    if landing is None:
                        continue
                    if not (dst.x_min + 8 <= landing <= dst.x_max - 8):
                        continue
                    if _trajectory_intercepted(graph, launch, float(src.y), float(dst.y),
                                               direction, src.id, dst.id):
                        continue
                    if direction == "right" and launch >= dst.x_min and dst.x_max <= launch:
                        continue
                    if direction == "left" and launch <= dst.x_max and dst.x_min >= launch:
                        continue
                    gap = abs(landing - launch)
                    cost = round(air + gap / 125.0 + 0.1, 3)
                    safe.append(launch)
                    if best is None or cost < best[0]:
                        best = (cost, launch, float(landing), air)
                if best is None:
                    continue
                cost, launch, landing, _air = best
                action = "JUMP_RIGHT" if direction == "right" else "JUMP_LEFT"
                t_lo, t_hi = min(safe), max(safe)
                l_lo = min(jump_landing_x(x, src.y, dst.y, direction) or landing for x in safe)
                l_hi = max(jump_landing_x(x, src.y, dst.y, direction) or landing for x in safe)
                graph.edges.append(PlatformEdge(
                    from_id=src.id, to_id=dst.id, action=action, cost=cost,
                    trigger_x=int(round(launch)), takeoff_x=float(launch),
                    takeoff_x_range=(float(round(t_lo, 1)), float(round(t_hi, 1))),
                    landing_x=float(round(landing, 1)),
                    landing_x_range=(float(round(l_lo, 1)), float(round(l_hi, 1))),
                    target_y=int(dst.y),
                    description="%s跳跃 平台#%d -> #%d" % (direction, src.id, dst.id)))


def _generate_walk_drop_edges(graph: "PlatformGraph") -> None:
    for src in graph.nodes:
        for dst in graph.nodes:
            if src.id == dst.id:
                continue
            drop = dst.y - src.y
            if drop <= 35 or drop > 320:
                continue
            for direction in ("right", "left"):
                exit_x = src.x_max + 4 if direction == "right" else src.x_min - 4
                landing = None
                if dst.x_min + 8 <= exit_x <= dst.x_max - 8:
                    landing = exit_x
                elif direction == "right" and dst.x_min + 8 <= exit_x <= dst.x_max:
                    landing = max(exit_x, dst.x_min + 8)
                elif direction == "left" and dst.x_min <= exit_x <= dst.x_max - 8:
                    landing = min(exit_x, dst.x_max - 8)
                if landing is None:
                    continue
                fall = natural_fall_time(drop)
                drift = JUMP_VX * 0.0  # natural walk-off has little horizontal drift
                blocked = False
                for other in graph.nodes:
                    if other.id in (src.id, dst.id):
                        continue
                    if other.x_min <= exit_x <= other.x_max and src.y + 5 < other.y < dst.y - 5:
                        blocked = True
                        break
                if blocked:
                    continue
                action = "WALK_RIGHT_DROP" if direction == "right" else "WALK_LEFT_DROP"
                graph.edges.append(PlatformEdge(
                    from_id=src.id, to_id=dst.id, action=action,
                    cost=round(0.45 + drop / 900.0, 3), trigger_x=int(round(exit_x)),
                    landing_x=float(round(landing, 1)), target_y=int(dst.y),
                    description="边缘自然下落 平台#%d -> #%d" % (src.id, dst.id)))


def _generate_teleport_edges(graph: "PlatformGraph", teleport_distance_px: float) -> None:
    for p in graph.nodes:
        for q in graph.nodes:
            if p.id == q.id:
                continue
            if abs(p.y - q.y) <= 24:
                gap = max(0.0, q.x_min - p.x_max, p.x_min - q.x_max)
                if 0 < gap <= teleport_distance_px:
                    direction = "right" if q.center_x > p.center_x else "left"
                    action = "TP_RIGHT" if direction == "right" else "TP_LEFT"
                    graph.edges.append(PlatformEdge(
                        from_id=p.id, to_id=q.id, action=action, cost=round(0.25 + gap / 600.0, 3),
                        trigger_x=int(round(p.center_x)), landing_x=float(q.center_x),
                        target_y=int(q.y)))


def _generate_same_map_portal_edges(graph: "PlatformGraph") -> None:
    by_name = {}
    for pt in graph.portals:
        nm = pt.get("tn") or pt.get("toName") or ""
        if nm:
            by_name.setdefault(str(nm), pt)
    for pt in graph.portals:
        tm = pt.get("tm", pt.get("toMap"))
        if tm not in (None, 0, 999999999, graph.map_id):
            continue
        dest_name = str(pt.get("tn") or pt.get("toName") or "")
        dest = by_name.get(dest_name)
        if dest is None or dest is pt:
            continue
        src_id = _portal_platform(graph, pt)
        dst_id = _portal_platform(graph, dest)
        if src_id is None or dst_id is None or src_id == dst_id:
            continue
        graph.edges.append(PlatformEdge(
            from_id=src_id, to_id=dst_id, action="PORTAL", cost=0.10,
            trigger_x=int(round(float(pt.get("x", 0)))), landing_x=float(dest.get("x", 0)),
            target_y=int(round(float(dest.get("y", 0)))),
            description="同图传送门 %s -> %s" % (pt.get("name", ""), dest_name)))


def _portal_platform(graph: "PlatformGraph", portal: dict) -> Optional[int]:
    px, py = float(portal.get("x", 0)), float(portal.get("y", 0))
    best = None
    for n in graph.nodes:
        if not (n.x_min <= px <= n.x_max):
            continue
        diff = abs(py - n.surface_y_at(px))
        if diff <= 80 and (best is None or diff < best[0]):
            best = (diff, n.id)
    return best[1] if best else None


class PlatformGraph:
    def __init__(self, map_id: int = 0, map_name: str = "", vr_bounds=None, minimap_meta=None, portals=None):
        self.map_id = int(map_id)
        self.map_name = str(map_name)
        self.vr_bounds = vr_bounds
        self.minimap_meta = minimap_meta
        self.nodes: List[PlatformNode] = []
        self.edges: List[PlatformEdge] = []
        self.ladder_ropes: List[LadderRopeNode] = []
        self.portals: List[dict] = list(portals or [])
        self.foothold_lines_by_id: Dict[int, dict] = {}
        self._by_id: Dict[int, PlatformNode] = {}
        self._out: Dict[int, List[PlatformEdge]] = {}

    def add_node(self, node: PlatformNode) -> None:
        self.nodes.append(node)
        self._by_id[node.id] = node

    def register_edges(self) -> None:
        self._by_id = {n.id: n for n in self.nodes}
        self._out = {}
        for e in self.edges:
            self._out.setdefault(e.from_id, []).append(e)

    def node(self, pid: int) -> Optional[PlatformNode]:
        return self._by_id.get(pid)

    def get_outgoing_edges(self, pid: int) -> List[PlatformEdge]:
        return self._out.get(pid, [])

    def _heuristic_distance(self, a: int, b: int) -> float:
        na, nb = self.node(a), self.node(b)
        if na is None or nb is None:
            return 0.0
        return math.hypot(nb.center_x - na.center_x, nb.y - na.y)

    def find_path(self, start_pid: int, target_pid: int, allow_run_jump: bool = True,
                  edge_penalty_fn: Optional[Callable[[PlatformEdge], float]] = None
                  ) -> Optional[List[PlatformEdge]]:
        if start_pid == target_pid:
            return []

        def metric(cost, rope_count, hop_count):
            return (int(round(cost * 100)), int(rope_count), int(hop_count))

        start_m = metric(0.0, 0, 0)
        queue = [(start_m, start_pid, [])]
        best = {start_pid: start_m}
        while queue:
            cur_metric, node, path = heapq.heappop(queue)
            if cur_metric != best.get(node):
                continue
            if node == target_pid:
                return path
            for edge in self.get_outgoing_edges(node):
                if not allow_run_jump and edge.action in ("JUMP_LEFT", "JUMP_RIGHT"):
                    continue
                extra = float(edge_penalty_fn(edge)) if edge_penalty_fn is not None else 0.0
                new_cost = cur_metric[0] / 100.0 + float(edge.cost) + extra
                new_rope = cur_metric[1] + (1 if edge.action in ("CLIMB_UP", "CLIMB_DOWN") or edge.ladder_id is not None else 0)
                new_hops = cur_metric[2] + 1
                nm = metric(new_cost, new_rope, new_hops)
                if nm < best.get(edge.to_id, (10 ** 12, 10 ** 9, 10 ** 9)):
                    best[edge.to_id] = nm
                    heapq.heappush(queue, (nm, edge.to_id, path + [edge]))
        return None

    def build_patrol_route(self, platform_ids: List[int]) -> Optional[List[PlatformEdge]]:
        if len(platform_ids) < 2:
            return []
        route: List[PlatformEdge] = []
        for i, pid in enumerate(platform_ids):
            nxt = platform_ids[(i + 1) % len(platform_ids)]
            seg = self.find_path(pid, nxt)
            if seg is None:
                return None
            route.extend(seg)
        return route

    def to_cache_dict(self) -> dict:
        return {
            "cache_schema": CACHE_SCHEMA,
            "map_id": self.map_id, "map_name": self.map_name,
            "vr_bounds": self.vr_bounds, "minimap_meta": self.minimap_meta,
            "portals": self.portals, "foothold_lines_by_id": self.foothold_lines_by_id,
            "nodes": [asdict(n) for n in self.nodes],
            "ladder_ropes": [asdict(lr) for lr in self.ladder_ropes],
            "edges": [asdict(e) for e in self.edges],
        }

    @classmethod
    def from_cache_dict(cls, data: dict) -> "PlatformGraph":
        graph = cls(map_id=data.get("map_id", 0), map_name=data.get("map_name", ""),
                    vr_bounds=data.get("vr_bounds"), minimap_meta=data.get("minimap_meta"),
                    portals=data.get("portals") or [])
        graph.foothold_lines_by_id = {int(k): v for k, v in (data.get("foothold_lines_by_id") or {}).items()}
        for nd in data.get("nodes") or []:
            graph.add_node(PlatformNode(**nd))
        for lr in data.get("ladder_ropes") or []:
            graph.ladder_ropes.append(LadderRopeNode(**lr))
        for ed in data.get("edges") or []:
            for key in ("trigger_x_range", "takeoff_x_range", "landing_x_range"):
                if ed.get(key) is not None:
                    ed[key] = tuple(ed[key])
            graph.edges.append(PlatformEdge(**ed))
        graph.register_edges()
        return graph


class PlatformPatrolFSM:
    def __init__(self, route: List[PlatformEdge]):
        self.route = list(route or [])
        self.index = 0

    @property
    def current_edge(self) -> Optional[PlatformEdge]:
        if not self.route:
            return None
        return self.route[self.index % len(self.route)]

    def advance(self) -> Optional[PlatformEdge]:
        if not self.route:
            return None
        self.index = (self.index + 1) % len(self.route)
        return self.current_edge


class WorldRoutePlanner:
    def __init__(self):
        self.edges_by_map: Dict[int, List[dict]] = {}

    def add_edge(self, source_map: int, target_map: int, source_portal: dict,
                 source_platform_id: Optional[int] = None) -> None:
        if source_map == target_map:
            return
        self.edges_by_map.setdefault(int(source_map), []).append({
            "source_map": int(source_map), "target_map": int(target_map),
            "source_portal": source_portal,
            "source_platform_id": source_platform_id})

    def add_from_graph(self, graph: PlatformGraph) -> None:
        for portal in graph.portals:
            ptype = int(portal.get("type", portal.get("pt", -1)) or -1)
            if ptype != 2:
                continue
            tm = portal.get("toMap", portal.get("tm"))
            if tm in (None, 999999999, 0):
                continue
            if int(tm) == int(graph.map_id):
                continue
            pid = _portal_platform(graph, portal)
            self.add_edge(graph.map_id, int(tm), portal, source_platform_id=pid)

    def _shortest(self, start_map: int, goal_map: int) -> Optional[List[dict]]:
        if start_map == goal_map:
            return []
        queue = [(0, start_map, [])]
        best_hops = {start_map: 0}
        while queue:
            hops, node, path = heapq.heappop(queue)
            if node == goal_map:
                return path
            if hops != best_hops.get(node):
                continue
            for edge in self.edges_by_map.get(node, []):
                nxt = edge["target_map"]
                nh = hops + 1
                if nh < best_hops.get(nxt, 10 ** 9):
                    best_hops[nxt] = nh
                    heapq.heappush(queue, (nh, nxt, path + [edge]))
        return None

    def route_edges(self, start_map: int, goal_map: int) -> Optional[List[dict]]:
        return self._shortest(int(start_map), int(goal_map))

    def route_maps(self, start_map: int, goal_map: int) -> Optional[List[int]]:
        edges = self.route_edges(start_map, goal_map)
        if edges is None:
            return None
        return [int(start_map)] + [e["target_map"] for e in edges]


class WaypointManager:
    def __init__(self, map_id: int, min_dx: float = 80.0, min_dy: float = 40.0,
                 path: Optional[str] = None):
        self.map_id = int(map_id)
        self.min_dx = float(min_dx)
        self.min_dy = float(min_dy)
        self.path = path
        self.waypoints: List[dict] = []

    def record(self, x: float, y: float, action: str = "WALK") -> bool:
        if not self.waypoints:
            self.waypoints.append({"x": float(x), "y": float(y), "action": action})
            return True
        last = self.waypoints[-1]
        changed = (abs(float(x) - float(last["x"])) >= self.min_dx
                   or abs(float(y) - float(last["y"])) >= self.min_dy
                   or action != last.get("action"))
        if changed:
            self.waypoints.append({"x": float(x), "y": float(y), "action": action})
        return changed

    def add_mark(self, x: float, y: float, action: str) -> dict:
        wp = {"x": float(x), "y": float(y), "action": str(action)}
        self.waypoints.append(wp)
        return wp

    def to_list(self) -> List[dict]:
        return [dict(w) for w in self.waypoints]

    def to_dict(self) -> dict:
        return {"map_id": self.map_id, "waypoints": self.to_list()}

    def default_path(self, base_dir: str = "data/routes") -> str:
        return os.path.join(base_dir, "route_map_%d.json" % self.map_id)

    def save(self, path: Optional[str] = None) -> str:
        target = path or self.path or self.default_path()
        os.makedirs(os.path.dirname(os.path.abspath(target)), exist_ok=True)
        tmp = target + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(self.to_dict(), fh, ensure_ascii=False, indent=2)
        os.replace(tmp, target)
        self.path = target
        return target

    @classmethod
    def load(cls, map_id: int, path: Optional[str] = None, base_dir: str = "data/routes") -> "WaypointManager":
        target = path or os.path.join(base_dir, "route_map_%d.json" % int(map_id))
        mgr = cls(int(map_id), path=target)
        with open(target, "r", encoding="utf-8-sig") as fh:
            data = json.load(fh)
        mgr.waypoints = [{"x": float(w["x"]), "y": float(w["y"]), "action": str(w.get("action", "WALK"))}
                         for w in (data.get("waypoints") or [])]
        return mgr


def topology_source_signature(paths: List[str]) -> dict:
    files = {}
    for p in paths:
        try:
            st = os.stat(p)
            files[str(p)] = {"size": int(st.st_size), "mtime_ns": int(st.st_mtime_ns)}
        except OSError:
            files[str(p)] = None
    return {"files": files}


def save_topology_cache(graph: PlatformGraph, path: str, source_signature: Optional[dict] = None,
                        merge_short_platforms: bool = True, teleport_mode: str = "off") -> str:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    payload = {
        "cache_version": CACHE_VERSION,
        "cache_schema": CACHE_SCHEMA,
        "source_signature": source_signature,
        "merge_short_platforms": bool(merge_short_platforms),
        "teleport_mode": teleport_mode,
        "graph": graph.to_cache_dict(),
    }
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)
    os.replace(tmp, path)
    return path


def load_topology_cache(path: str, source_signature: Optional[dict] = None,
                        merge_short_platforms: Optional[bool] = None,
                        teleport_mode: Optional[str] = None) -> Optional[PlatformGraph]:
    if not os.path.exists(path):
        return None
    try:
        with open(path, "r", encoding="utf-8-sig") as fh:
            payload = json.load(fh)
    except Exception:  # noqa: BLE001
        return None
    if not isinstance(payload, dict):
        return None
    if payload.get("cache_version") != CACHE_VERSION:
        return None
    if (payload.get("graph") or {}).get("cache_schema") != CACHE_SCHEMA:
        return None
    if source_signature is not None and payload.get("source_signature") != source_signature:
        return None
    if merge_short_platforms is not None and bool(payload.get("merge_short_platforms")) != bool(merge_short_platforms):
        return None
    if teleport_mode is not None and payload.get("teleport_mode") != teleport_mode:
        return None
    try:
        return PlatformGraph.from_cache_dict(payload["graph"])
    except Exception:  # noqa: BLE001
        return None
