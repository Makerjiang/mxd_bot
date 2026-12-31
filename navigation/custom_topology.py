"""自定义拓扑：面向未知/缺失拓扑地图的可视化拓扑编辑与持久化。

数据模型（每个地图一个 JSON，保存于 assets/custom_topology/<map_id>.json）：
- platforms: 平台横线（左右边缘点 x1/x2、表面高度 y）
- ropes: 绳索/梯子（顶部 y1、底部 y2、可选显式绑定平台）
- manual_routes: 手动添加的航线（左跳↑/右跳↑/悬空跳→/绳索等）
- blocked_routes: 被用户删除的自动航线 key（避免自动串联反复生成）
- auto_connect: 是否根据平台/绳索几何自动串联航线
"""
from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path

from navigation.topology_doc04 import (
    PlatformEdge, PlatformGraph, PlatformNode, LadderRopeNode,
    _bind_endpoint, _generate_climb_edges, _generate_down_jump_edges,
    _generate_jump_edges, _generate_walk_drop_edges,
)

CUSTOM_SCHEMA = 1
MAX_PLATFORMS = 200
MAX_ROPES = 200
MAX_ROUTES = 600
MAX_BLOCKED = 1000

ACTION_LABELS = {
    "CLIMB_UP": "绳上爬",
    "CLIMB_DOWN": "绳下爬",
    "JUMP_LEFT": "左跳↑",
    "JUMP_RIGHT": "右跳↑",
    "DOWN_JUMP": "悬空跳→",
    "WALK_LEFT_DROP": "左走落",
    "WALK_RIGHT_DROP": "右走落",
    "TP_LEFT": "左传送",
    "TP_RIGHT": "右传送",
    "PORTAL": "传送门",
}
ALLOWED_ACTIONS = set(ACTION_LABELS.keys())


def _iround(v: float) -> int:
    return int(math.floor(float(v) + 0.5))


def _finite(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))


def route_key(from_id: int, to_id: int, action: str, ladder_id=None) -> str:
    return "%d>%d:%s:%s" % (int(from_id), int(to_id), str(action),
                             int(ladder_id) if ladder_id else 0)


def route_key_from_edge(edge) -> str:
    return route_key(edge.from_id, edge.to_id, edge.action, getattr(edge, "ladder_id", None))


def empty_doc(map_id: int = 0, map_name: str = "") -> dict:
    return {
        "schema": CUSTOM_SCHEMA,
        "map_id": int(map_id or 0),
        "map_name": str(map_name or ""),
        "platforms": [],
        "ropes": [],
        "portals": [],
        "manual_routes": [],
        "blocked_routes": [],
        "auto_connect": True,
    }


def doc_from_graph(graph: PlatformGraph, map_id: int | None = None,
                   map_name: str | None = None) -> dict:
    """把现有平台图反向导出成可编辑的自定义拓扑草稿。"""
    doc = empty_doc(graph.map_id if map_id is None else map_id,
                    graph.map_name if map_name is None else map_name)
    doc["platforms"] = [
        {"id": int(n.id), "x1": float(n.x_min), "x2": float(n.x_max),
         "y": float(n.y), "y2": float(n.y)}
        for n in sorted(graph.nodes, key=lambda x: int(x.id))
    ]
    doc["ropes"] = [
        {"id": int(r.id), "x": float(r.x), "y1": float(r.y1), "y2": float(r.y2),
         "is_ladder": bool(r.is_ladder),
         "top_platform_id": r.top_platform_id,
         "bottom_platform_id": r.bottom_platform_id}
        for r in sorted(graph.ladder_ropes, key=lambda x: int(x.id))
    ]
    doc["portals"] = list(graph.portals or [])
    doc["manual_routes"] = []
    doc["blocked_routes"] = []
    doc["auto_connect"] = True
    return doc


def normalize_doc(raw: dict) -> dict:
    """校验并规范化编辑器提交的文档，非法输入抛出 ValueError。"""
    if not isinstance(raw, dict):
        raise ValueError("拓扑数据格式错误")
    try:
        map_id = int(raw.get("map_id") or 0)
    except (TypeError, ValueError) as exc:
        raise ValueError("地图编号必须是整数") from exc
    if map_id < 0 or map_id > 10 ** 9:
        raise ValueError("地图编号超出范围")
    map_name = str(raw.get("map_name") or "").strip()[:64]
    doc = empty_doc(map_id, map_name)

    raw_plats = raw.get("platforms") or []
    raw_ropes = raw.get("ropes") or []
    if not isinstance(raw_plats, list) or not isinstance(raw_ropes, list):
        raise ValueError("平台/绳索列表格式错误")
    if len(raw_plats) > MAX_PLATFORMS:
        raise ValueError("平台数量超过上限")
    if len(raw_ropes) > MAX_ROPES:
        raise ValueError("绳索数量超过上限")

    used_ids = set()
    next_id = 1
    for p in raw_plats:
        if not isinstance(p, dict):
            raise ValueError("平台数据格式错误")
        try:
            pid = int(p.get("id") or 0)
        except (TypeError, ValueError):
            pid = 0
        if pid <= 0 or pid in used_ids:
            while next_id in used_ids:
                next_id += 1
            pid = next_id
        x1, x2 = p.get("x1"), p.get("x2")
        y1 = p.get("y", p.get("y1"))
        y2 = p.get("y2", y1)
        for v in (x1, x2, y1, y2):
            if not _finite(v):
                raise ValueError("平台坐标必须是数字")
        x1f, x2f = sorted((float(x1), float(x2)))
        y1f, y2f = float(y1), float(y2)
        for v in (x1f, x2f, y1f, y2f):
            if abs(v) > 1e7:
                raise ValueError("平台坐标超出范围")
        if x2f - x1f < 4.0:
            raise ValueError("平台长度过短")
        used_ids.add(pid)
        doc["platforms"].append({
            "id": pid,
            "x1": _iround(x1f),
            "x2": _iround(x2f),
            "y": _iround((y1f + y2f) / 2.0),
            "y2": _iround(y2f),
        })

    valid_pids = {int(p["id"]) for p in doc["platforms"]}
    used_rope = set()
    next_rid = 1
    for r in raw_ropes:
        if not isinstance(r, dict):
            raise ValueError("绳索数据格式错误")
        try:
            rid = int(r.get("id") or 0)
        except (TypeError, ValueError):
            rid = 0
        if rid <= 0 or rid in used_rope:
            while next_rid in used_rope:
                next_rid += 1
            rid = next_rid
        x = r.get("x")
        y1 = r.get("y1", r.get("top_y"))
        y2 = r.get("y2", r.get("bottom_y"))
        for v in (x, y1, y2):
            if not _finite(v):
                raise ValueError("绳索坐标必须是数字")
        xf = float(x)
        ya, yb = sorted((float(y1), float(y2)))
        if abs(xf) > 1e7 or abs(ya) > 1e7 or abs(yb) > 1e7:
            raise ValueError("绳索坐标超出范围")
        if yb - ya < 6.0:
            raise ValueError("绳索长度过短")
        top_pid = r.get("top_platform_id")
        bot_pid = r.get("bottom_platform_id")
        try:
            top_pid = int(top_pid) if top_pid is not None else None
        except (TypeError, ValueError):
            top_pid = None
        try:
            bot_pid = int(bot_pid) if bot_pid is not None else None
        except (TypeError, ValueError):
            bot_pid = None
        if top_pid not in valid_pids:
            top_pid = None
        if bot_pid not in valid_pids:
            bot_pid = None
        used_rope.add(rid)
        doc["ropes"].append({
            "id": rid,
            "x": _iround(xf),
            "y1": _iround(ya),
            "y2": _iround(yb),
            "is_ladder": bool(r.get("is_ladder", False)),
            "top_platform_id": top_pid,
            "bottom_platform_id": bot_pid,
        })

    raw_portals = raw.get("portals") or []
    if isinstance(raw_portals, list):
        doc["portals"] = [dict(p) for p in raw_portals[:80] if isinstance(p, dict)]

    raw_manual = raw.get("manual_routes") or []
    if not isinstance(raw_manual, list):
        raise ValueError("手动航线格式错误")
    if len(raw_manual) > MAX_ROUTES:
        raise ValueError("航线数量超过上限")
    seen = {}
    for mr in raw_manual:
        if not isinstance(mr, dict):
            continue
        try:
            frm, to = int(mr.get("from_id")), int(mr.get("to_id"))
        except (TypeError, ValueError):
            continue
        action = str(mr.get("action") or "").upper()
        if frm not in valid_pids or to not in valid_pids or frm == to or action not in ALLOWED_ACTIONS:
            continue
        item = {"from_id": frm, "to_id": to, "action": action}
        for k in ("takeoff_x", "trigger_x", "landing_x", "target_y"):
            if mr.get(k) is not None:
                if not _finite(mr.get(k)):
                    raise ValueError("航线坐标必须是数字")
                item[k] = _iround(mr.get(k))
        try:
            lid = int(mr.get("ladder_id")) if mr.get("ladder_id") is not None else None
        except (TypeError, ValueError):
            lid = None
        item["ladder_id"] = lid
        item["description"] = str(mr.get("description") or "")[:120]
        key = route_key(frm, to, action, lid)
        seen[key] = item
    doc["manual_routes"] = list(seen.values())

    raw_blocked = raw.get("blocked_routes") or []
    blocked = []
    if isinstance(raw_blocked, list):
        for k in raw_blocked[:MAX_BLOCKED]:
            if not isinstance(k, str) or len(k) > 96:
                continue
            parts = k.split(":")
            if len(parts) != 3 or ">" not in parts[0]:
                continue
            try:
                frm_s, to_s = parts[0].split(">", 1)
                frm_i, to_i = int(frm_s), int(to_s)
            except (TypeError, ValueError):
                continue
            if frm_i <= 0 or to_i <= 0 or frm_i == to_i:
                continue
            if parts[1] not in ALLOWED_ACTIONS:
                continue
            if k not in blocked:
                blocked.append(k)
    doc["blocked_routes"] = blocked
    doc["auto_connect"] = bool(raw.get("auto_connect", True))
    return doc


class CustomTopologyStore:
    """按地图保存自定义拓扑文件。"""

    def __init__(self, root: str | Path, rel_dir: str = "assets/custom_topology"):
        self.root = Path(root)
        p = Path(rel_dir)
        self.dir = p if p.is_absolute() else (self.root / p)

    def path(self, map_id: int) -> str:
        return str(self.dir / ("%d.json" % int(map_id)))

    def load(self, map_id: int) -> dict | None:
        if int(map_id) <= 0:
            return None
        fp = self.path(map_id)
        if not os.path.isfile(fp):
            return None
        try:
            with open(fp, "r", encoding="utf-8-sig") as fh:
                raw = json.load(fh)
            return normalize_doc(raw)
        except Exception:  # noqa: BLE001
            return None

    def exists(self, map_id: int) -> bool:
        return int(map_id) > 0 and os.path.isfile(self.path(map_id))

    def save(self, doc: dict) -> str:
        clean = normalize_doc(doc)
        self.dir.mkdir(parents=True, exist_ok=True)
        fp = self.path(int(clean["map_id"]))
        clean["updated_ts"] = time.time()
        tmp = fp + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(clean, fh, ensure_ascii=False, indent=2)
        os.replace(tmp, fp)
        return fp

    def delete(self, map_id: int) -> bool:
        fp = self.path(map_id)
        if os.path.isfile(fp):
            try:
                os.remove(fp)
                return True
            except OSError:
                return False
        return False


def _bind_rope_fallback(nodes, x: float, y: float, top: bool) -> int | None:
    best = None
    for n in nodes:
        if not (n.x_min - 10 <= x <= n.x_max + 10):
            continue
        diff = abs(float(n.y) - float(y))
        if diff > 180.0:
            continue
        dx_out = 0.0 if n.x_min <= x <= n.x_max else min(abs(x - n.x_min), abs(x - n.x_max))
        score = diff + dx_out * 2.0
        if best is None or score < best[0]:
            best = (score, n.id)
    return best[1] if best else None


def _clamp(v: float, lo: float, hi: float) -> float:
    if hi < lo:
        return (lo + hi) / 2.0
    return max(lo, min(hi, v))


def _manual_edge(graph: PlatformGraph, mr: dict, cost_hint: float = 1.0) -> PlatformEdge | None:
    src = graph.node(int(mr["from_id"]))
    dst = graph.node(int(mr["to_id"]))
    if src is None or dst is None or src.id == dst.id:
        return None
    action = str(mr["action"])
    desc_src = str(mr.get("description") or "").strip()
    desc = desc_src or ("手动 %s 平台#%d -> #%d" % (
        ACTION_LABELS.get(action, action), int(src.id), int(dst.id)))
    if action in ("CLIMB_UP", "CLIMB_DOWN"):
        lid = mr.get("ladder_id")
        rope = None
        for r in graph.ladder_ropes:
            if lid is not None and int(r.id) == int(lid):
                rope = r
                break
        if rope is None:
            return None
        tx = int(rope.x)
        return PlatformEdge(
            from_id=src.id, to_id=dst.id, action=action,
            cost=round(2.0 + rope.length / 90.0, 3),
            trigger_x=tx, landing_x=float(tx), target_y=int(dst.y),
            ladder_id=int(rope.id), is_rope=not rope.is_ladder, description=desc)
    if action == "PORTAL":
        return PlatformEdge(from_id=src.id, to_id=dst.id, action=action, cost=0.1,
                            trigger_x=_iround(src.center_x), landing_x=float(dst.center_x),
                            target_y=int(dst.y), description=desc)
    if action in ("TP_LEFT", "TP_RIGHT"):
        tx = _clamp(float(mr.get("takeoff_x") or mr.get("trigger_x") or src.center_x),
                    src.x_min + 6, src.x_max - 6)
        lx = _clamp(float(mr.get("landing_x") or dst.center_x),
                    dst.x_min + 12, dst.x_max - 12) if dst.length > 24 else dst.center_x
        return PlatformEdge(from_id=src.id, to_id=dst.id, action=action,
                            cost=0.6, trigger_x=_iround(tx), takeoff_x=float(tx),
                            takeoff_x_range=(tx, tx), landing_x=float(lx),
                            landing_x_range=(lx, lx), target_y=int(dst.y),
                            description=desc)
    if action in ("JUMP_LEFT", "JUMP_RIGHT"):
        tx = mr.get("takeoff_x")
        if tx is None:
            tx = mr.get("trigger_x")
        if tx is None:
            tx = src.center_x
        tx = _clamp(float(tx), src.x_min + 12, src.x_max - 12) if src.length > 24 else src.center_x
        lx = mr.get("landing_x")
        if lx is None:
            lx = dst.center_x
        lx = _clamp(float(lx), dst.x_min + 12, dst.x_max - 12) if dst.length > 24 else dst.center_x
        dy = float(dst.y) - float(src.y)
        disc = 555.0 * 555.0 + 2.0 * 2000.0 * dy
        air = 0.45 if disc < 0 else min(0.5, (555.0 + math.sqrt(disc)) / 2000.0)
        cost = round(air + abs(lx - tx) / 125.0 + cost_hint * 0.1, 3)
        return PlatformEdge(
            from_id=src.id, to_id=dst.id, action=action, cost=cost,
            trigger_x=_iround(tx), takeoff_x=float(tx),
            takeoff_x_range=(float(tx), float(tx)),
            landing_x=float(lx), landing_x_range=(float(lx), float(lx)),
            target_y=int(dst.y), description=desc)
    if action == "DOWN_JUMP":
        tx = mr.get("takeoff_x") or mr.get("trigger_x") or src.center_x
        tx = _clamp(float(tx), src.x_min + 8, src.x_max - 8) if src.length > 16 else src.center_x
        lx = mr.get("landing_x") or dst.center_x
        lx = _clamp(float(lx), dst.x_min + 12, dst.x_max - 12) if dst.length > 24 else dst.center_x
        drop = max(0.0, float(dst.y) - float(src.y))
        cost = round(1.0 + math.sqrt(max(0.01, 2.0 * drop / 2000.0)) + abs(lx - tx) / 160.0, 3)
        return PlatformEdge(
            from_id=src.id, to_id=dst.id, action=action, cost=cost,
            trigger_x=_iround(tx), takeoff_x=float(tx),
            takeoff_x_range=(float(tx), float(tx)),
            landing_x=float(lx), landing_x_range=(float(lx), float(lx)),
            target_y=int(dst.y), description=desc)
    if action in ("WALK_LEFT_DROP", "WALK_RIGHT_DROP"):
        edge_x = float(src.x_min - 4) if action == "WALK_LEFT_DROP" else float(src.x_max + 4)
        tx = mr.get("trigger_x", mr.get("takeoff_x"))
        tx = edge_x if tx is None else float(tx)
        lx = mr.get("landing_x") or dst.center_x
        lx = _clamp(float(lx), dst.x_min + 12, dst.x_max - 12) if dst.length > 24 else dst.center_x
        cost = round(0.9 + abs(lx - tx) / 140.0, 3)
        return PlatformEdge(
            from_id=src.id, to_id=dst.id, action=action, cost=cost,
            trigger_x=_iround(tx), takeoff_x=float(tx),
            takeoff_x_range=(float(tx), float(tx)),
            landing_x=float(lx), landing_x_range=(float(lx), float(lx)),
            target_y=int(dst.y), description=desc)
    return None


def build_custom_graph(doc: dict) -> PlatformGraph:
    """把规范化后的自定义拓扑文档编译为运行期 PlatformGraph。"""
    clean = normalize_doc(doc)
    graph = PlatformGraph(map_id=int(clean["map_id"]), map_name=clean.get("map_name", ""),
                          portals=list(clean.get("portals") or []))
    for p in clean["platforms"]:
        x1, x2 = float(p["x1"]), float(p["x2"])
        y1, y2 = float(p["y"]), float(p.get("y2", p["y"]))
        x_min = _iround(min(x1, x2))
        x_max = _iround(max(x1, x2))
        y_avg = _iround((y1 + y2) / 2.0)
        line = {"x1": x1, "y1": y1, "x2": x2, "y2": y2, "id": int(p["id"])}
        node = PlatformNode(id=int(p["id"]), x_min=x_min, x_max=x_max, y=y_avg,
                            length=x_max - x_min, foothold_ids=[int(p["id"])],
                            raw_lines=[{"x1": x1, "y1": y1, "x2": x2, "y2": y2}])
        graph.add_node(node)
        graph.foothold_lines_by_id[int(p["id"])] = line
    # 分层：y 越大越靠下
    ys = sorted({n.y for n in graph.nodes}, reverse=True)
    layer_for = {y: i + 1 for i, y in enumerate(ys)}
    for n in graph.nodes:
        n.layer = layer_for.get(n.y, 1)

    nodes = list(graph.nodes)
    for r in clean["ropes"]:
        x = int(r["x"])
        y1 = int(r["y1"])
        y2 = int(r["y2"])
        top_pid = r.get("top_platform_id")
        bot_pid = r.get("bottom_platform_id")
        if top_pid not in graph._by_id:
            top_pid = None
        if bot_pid not in graph._by_id:
            bot_pid = None
        rope = LadderRopeNode(id=int(r["id"]), x=x, y1=y1, y2=y2,
                              is_ladder=bool(r.get("is_ladder", False)),
                              top_platform_id=top_pid, bottom_platform_id=bot_pid)
        if rope.top_platform_id is None:
            bound = _bind_endpoint(nodes, float(x), float(y1), bottom=False)
            if bound is None:
                bound = _bind_rope_fallback(nodes, float(x), float(y1), top=True)
            rope.top_platform_id = bound
        if rope.bottom_platform_id is None:
            bound = _bind_endpoint(nodes, float(x), float(y2), bottom=True)
            if bound is None:
                bound = _bind_rope_fallback(nodes, float(x), float(y2), top=False)
            rope.bottom_platform_id = bound
        graph.ladder_ropes.append(rope)

    if graph.nodes:
        _generate_climb_edges(graph)

    manual_keys = set()
    manual_edges = []
    for mr in clean["manual_routes"]:
        key = route_key(mr["from_id"], mr["to_id"], mr["action"], mr.get("ladder_id"))
        manual_keys.add(key)
    # 手动航线优先于删除标记（用户重新添加同一条航线时恢复）
    blocked = set(clean["blocked_routes"]) - manual_keys

    if clean.get("auto_connect", True) and len(graph.nodes) > 1:
        _generate_down_jump_edges(graph)
        _generate_jump_edges(graph)
        _generate_walk_drop_edges(graph)

    dedup = {}
    for e in graph.edges:
        key = route_key_from_edge(e)
        if key in blocked:
            continue
        old = dedup.get(key)
        if old is None or float(e.cost) < float(old.cost):
            dedup[key] = e
    # 手动航线覆盖同 key 的自动航线
    for key in manual_keys:
        dedup.pop(key, None)
    for mr in clean["manual_routes"]:
        edge = _manual_edge(graph, mr)
        if edge is not None:
            dedup[route_key_from_edge(edge)] = edge
    graph.edges = list(dedup.values())
    graph.register_edges()
    try:
        graph.custom_meta = {"manual_keys": manual_keys, "blocked_keys": blocked, "doc": clean}
    except Exception:  # noqa: BLE001
        pass
    return graph


def derive_edge_points(graph: PlatformGraph, routes: list[dict], cliff_margin: float = 12.0) -> dict:
    """自动划分平台边缘点：左右边界、安全战斗边界、绳索接入点、航线起跳/落点。"""
    margin = max(2.0, float(cliff_margin or 12.0))
    points: dict[int, list[dict]] = {}
    safe_ranges: dict[int, list[float]] = {}
    for n in graph.nodes:
        pts = []

        def add(x: float, kind: str, label: str) -> None:
            xf = _clamp(float(x), float(n.x_min), float(n.x_max))
            for old in pts:
                if old["kind"] == kind and abs(float(old["x"]) - xf) <= 4.0:
                    return
            pts.append({"platform_id": int(n.id), "x": round(xf, 1),
                        "y": round(float(n.surface_y_at(xf)), 1),
                        "kind": kind, "label": label})

        add(float(n.x_min), "edge", "左边缘")
        add(float(n.x_max), "edge", "右边缘")
        if (n.x_max - n.x_min) > 2.0 * margin + 4.0:
            lo, hi = float(n.x_min) + margin, float(n.x_max) - margin
        else:
            lo = hi = float(n.center_x)
        safe_ranges[int(n.id)] = [round(lo, 1), round(hi, 1)]
        add(lo, "safe", "安全区左界")
        add(hi, "safe", "安全区右界")
        points[int(n.id)] = pts

    for r in graph.ladder_ropes:
        if r.top_platform_id in points:
            n = graph.node(int(r.top_platform_id))
            xf = _clamp(float(r.x), float(n.x_min), float(n.x_max))
            pts = points[int(n.id)]
            if not any(p["kind"] == "rope" and abs(p["x"] - xf) <= 4.0 for p in pts):
                pts.append({"platform_id": int(n.id), "x": round(xf, 1),
                            "y": round(float(n.surface_y_at(xf)), 1),
                            "kind": "rope", "label": "绳索#%d 顶" % int(r.id)})
        if r.bottom_platform_id in points:
            n = graph.node(int(r.bottom_platform_id))
            xf = _clamp(float(r.x), float(n.x_min), float(n.x_max))
            pts = points[int(n.id)]
            if not any(p["kind"] == "rope" and abs(p["x"] - xf) <= 4.0 for p in pts):
                pts.append({"platform_id": int(n.id), "x": round(xf, 1),
                            "y": round(float(n.surface_y_at(xf)), 1),
                            "kind": "rope", "label": "绳索#%d 底" % int(r.id)})

    for rt in routes:
        action = str(rt.get("action") or "")
        if action in ("CLIMB_UP", "CLIMB_DOWN"):
            continue
        fid, tid = rt.get("from_id"), rt.get("to_id")
        if fid not in points or tid not in points:
            continue
        src = graph.node(int(fid))
        dst = graph.node(int(tid))
        if src is None or dst is None:
            continue
        tx = rt.get("trigger_x")
        if tx is None:
            tx = rt.get("takeoff_x")
        if tx is None:
            tx = rt.get("landing_x")
        if tx is None:
            tx = src.center_x
        tx = _clamp(float(tx), float(src.x_min), float(src.x_max))
        src_pts = points[int(src.id)]
        if not any(p["kind"] in ("takeoff", "landing") and abs(p["x"] - tx) <= 5.0 for p in src_pts):
            src_pts.append({"platform_id": int(src.id), "x": round(tx, 1),
                            "y": round(float(src.surface_y_at(tx)), 1),
                            "kind": "takeoff", "label": "%d→%d 起跳" % (int(src.id), int(dst.id))})
        lx = rt.get("landing_x")
        if lx is None:
            lx = dst.center_x
        lx = _clamp(float(lx), float(dst.x_min), float(dst.x_max))
        dst_pts = points[int(dst.id)]
        if not any(p["kind"] in ("takeoff", "landing") and abs(p["x"] - lx) <= 5.0 for p in dst_pts):
            dst_pts.append({"platform_id": int(dst.id), "x": round(lx, 1),
                            "y": round(float(dst.surface_y_at(lx)), 1),
                            "kind": "landing", "label": "%d→%d 落点" % (int(src.id), int(dst.id))})

    all_points = []
    for pid in sorted(points):
        for p in sorted(points[pid], key=lambda x: (x["x"], x["kind"])):
            all_points.append(p)
    return {"edge_points": all_points, "safe_ranges": safe_ranges}


def payload_from_graph(graph: PlatformGraph, doc: dict, summary: dict,
                       *, exists: bool, active: bool, source: str,
                       custom_path: str = "", cliff_margin: float = 12.0) -> dict:
    clean = normalize_doc(doc)
    manual_keys = set()
    for mr in clean["manual_routes"]:
        manual_keys.add(route_key(mr["from_id"], mr["to_id"], mr["action"], mr.get("ladder_id")))
    routes = []
    for e in sorted(graph.edges, key=lambda x: (int(x.from_id), int(x.to_id), str(x.action),
                                                float(x.cost))):
        key = route_key_from_edge(e)
        routes.append({
            "key": key,
            "from_id": int(e.from_id),
            "to_id": int(e.to_id),
            "action": str(e.action),
            "label": ACTION_LABELS.get(str(e.action), str(e.action)),
            "manual": bool(key in manual_keys),
            "auto": bool(key not in manual_keys),
            "cost": round(float(e.cost), 3),
            "trigger_x": e.trigger_x,
            "takeoff_x": e.takeoff_x if e.takeoff_x is not None else e.trigger_x,
            "landing_x": e.landing_x,
            "target_y": e.target_y,
            "ladder_id": e.ladder_id,
            "description": e.description,
        })
    ep = derive_edge_points(graph, routes, cliff_margin=cliff_margin)
    xs, ys = [], []
    for n in graph.nodes:
        xs.extend([float(n.x_min), float(n.x_max)])
        ys.append(float(n.y))
    for r in graph.ladder_ropes:
        xs.append(float(r.x))
        ys.extend([float(r.y1), float(r.y2)])
    bounds = [min(xs), min(ys), max(xs), max(ys)] if xs and ys else None
    platforms = [{
        "id": int(n.id), "x1": float(n.x_min), "x2": float(n.x_max),
        "y": float(n.y), "y2": float(n.y), "layer": int(getattr(n, "layer", 0) or 0),
        "center_x": round(float(n.center_x), 1),
        "length": int(n.length),
        "safe_range": ep["safe_ranges"].get(int(n.id)),
    } for n in sorted(graph.nodes, key=lambda x: int(x.id))]
    ropes = [{
        "id": int(r.id), "x": float(r.x), "y1": float(r.y1), "y2": float(r.y2),
        "is_ladder": bool(r.is_ladder),
        "top_platform_id": r.top_platform_id,
        "bottom_platform_id": r.bottom_platform_id,
    } for r in sorted(graph.ladder_ropes, key=lambda x: int(x.id))]
    return {
        "ok": True,
        "exists": bool(exists),
        "active": bool(active),
        "source": str(source),
        "map_id": int(clean["map_id"]),
        "map_name": clean.get("map_name", ""),
        "platforms": platforms,
        "ropes": ropes,
        "portals": list(clean.get("portals") or []),
        "manual_routes": list(clean.get("manual_routes") or []),
        "blocked_routes": list(clean.get("blocked_routes") or []),
        "auto_connect": bool(clean.get("auto_connect", True)),
        "routes": routes,
        "edge_points": ep["edge_points"],
        "safe_ranges": ep["safe_ranges"],
        "bounds": bounds,
        "custom_path": str(custom_path or ""),
        "summary": dict(summary or {}),
    }
