"""Foothold merging into platforms, ropes/portals, and directed traversal edge construction."""
from __future__ import annotations

from dataclasses import dataclass, field

from map_data.map_loader import Foothold, MapData, Portal, Rope
from navigation.physics import PhysicsProfile

EDGE_KINDS = ("WALK", "JUMP_UP", "JUMP_SIDE", "JUMP_DROP", "WALK_DROP", "CLIMB",
              "ROPE_TRANSFER", "TELEPORT_X", "TELEPORT_UP", "TELEPORT_DOWN", "PORTAL")


@dataclass
class Platform:
    id: int
    segments: list[Foothold]
    layer_id: int = 0
    group_id: int = 0

    @property
    def segments_sorted(self) -> list[Foothold]:
        return sorted(self.segments, key=lambda s: (s.min_x, s.min_x)) if not hasattr(self, "_sorted") else self._sorted

    def _ensure(self) -> None:
        self.segments = sorted(self.segments, key=lambda s: s.min_x)

    @property
    def min_x(self) -> float:
        return min(s.min_x for s in self.segments)

    @property
    def max_x(self) -> float:
        return max(s.max_x for s in self.segments)

    @property
    def width(self) -> float:
        return self.max_x - self.min_x

    @property
    def center_x(self) -> float:
        return (self.min_x + self.max_x) / 2.0

    @property
    def y_left(self) -> float:
        self._ensure()
        return self.segments[0].y1

    @property
    def y_right(self) -> float:
        self._ensure()
        return self.segments[-1].y2

    @property
    def min_y(self) -> float:
        return min(min(s.y1, s.y2) for s in self.segments)

    @property
    def max_y(self) -> float:
        return max(max(s.y1, s.y2) for s in self.segments)

    def y_at(self, x: float) -> float | None:
        self._ensure()
        for i, s in enumerate(self.segments):
            y = s.y_at(x)
            if y is not None:
                return y
            # bridge tiny gaps between adjacent segments
            if i + 1 < len(self.segments):
                nxt = self.segments[i + 1]
                if s.max_x < x < nxt.min_x:
                    t = (x - s.max_x) / max(1e-6, nxt.min_x - s.max_x)
                    y1 = s.y2 if s.x2 >= s.x1 else s.y1
                    y2 = nxt.y1 if nxt.x2 >= nxt.x1 else nxt.y2
                    return y1 + (y2 - y1) * t
        if self.min_x <= x <= self.max_x:
            return min(self.min_y, self.max_y)
        return None

    def y_at_or_none(self, x: float) -> float | None:
        if x < self.min_x - 1e-6 or x > self.max_x + 1e-6:
            return None
        return self.y_at(x)

    def clamp_x(self, x: float, margin: float = 0.0) -> float:
        lo, hi = self.min_x + margin, self.max_x - margin
        if hi < lo:
            return self.center_x
        return max(lo, min(hi, x))

    def is_narrow(self, narrow_width_px: float) -> bool:
        return self.width <= float(narrow_width_px)


def merge_footholds(footholds: list[Foothold], join_tol: float = 2.0) -> list[Platform]:
    """Merge chained/contiguous footholds into platforms (slopes preserved as segments)."""
    if not footholds:
        return []
    by_id = {f.id: f for f in footholds}
    parent: dict[int, int] = {f.id: f.id for f in footholds}

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for f in footholds:
        if f.next and f.next in by_id:
            union(f.id, f.next)
        if f.prev and f.prev in by_id:
            union(f.id, f.prev)

    # merge touching segments on the same layer when endpoints meet within tolerance
    fs = sorted(footholds, key=lambda s: (s.layer_id, s.min_x, s.id))
    for i in range(len(fs)):
        a = fs[i]
        for j in range(i + 1, len(fs)):
            b = fs[j]
            if b.min_x - a.max_x > join_tol:
                break
            if a.group_id and b.group_id and a.group_id != b.group_id:
                continue
            if a.layer_id != b.layer_id:
                continue
            touches = (
                abs(a.x2 - b.x1) <= join_tol and abs(a.y2 - b.y1) <= join_tol
                or abs(b.x2 - a.x1) <= join_tol and abs(b.y2 - a.y1) <= join_tol
                or (a.min_x <= b.min_x <= a.max_x and abs(a.y_at(b.min_x) - b.y1) <= 1.0)
            ) if True else False
            if touches:
                union(a.id, b.id)

    groups: dict[int, list[Foothold]] = {}
    for f in footholds:
        groups.setdefault(find(f.id), []).append(f)
    platforms: list[Platform] = []
    for root, segs in groups.items():
        segs = sorted(segs, key=lambda s: (s.min_x, s.id))
        platforms.append(Platform(id=min(s.id for s in segs), segments=segs,
                                  layer_id=segs[0].layer_id, group_id=segs[0].group_id))
    platforms.sort(key=lambda p: (p.min_x, p.id))
    return platforms


@dataclass
class Edge:
    from_pid: int
    to_pid: int
    kind: str
    takeoff_x: float
    land_x: float
    cost: float
    rope_id: int | None = None
    portal_index: int | None = None
    drop: float = 0.0


@dataclass
class PlatformGraph:
    platforms: list[Platform] = field(default_factory=list)
    ropes: list[Rope] = field(default_factory=list)
    edges: list[Edge] = field(default_factory=list)
    map_id: int = 0

    def __post_init__(self) -> None:
        self._by_id: dict[int, Platform] = {p.id: p for p in self.platforms}
        self._by_from: dict[int, list[Edge]] = {}
        for e in self.edges:
            self._by_from.setdefault(e.from_pid, []).append(e)

    def platform(self, pid: int) -> Platform | None:
        return self._by_id.get(pid)

    def edges_from(self, pid: int) -> list[Edge]:
        return self._by_from.get(pid, [])

    def platform_at(self, x: float, y: float, tol: float = 28.0) -> int | None:
        best: tuple[float, int] | None = None
        for p in self.platforms:
            py = p.y_at_or_none(x)
            if py is None:
                # tolerate feet just off the end
                cx = p.clamp_x(x)
                if abs(cx - x) > 12:
                    continue
                py = p.y_at(cx)
            if py is None:
                continue
            dy = abs(float(y) - float(py))
            if dy <= tol and (best is None or dy < best[0]):
                best = (dy, p.id)
        return best[1] if best else None

    def nearest_platform(self, x: float, y: float) -> int | None:
        best: tuple[float, int] | None = None
        for p in self.platforms:
            cx = p.clamp_x(x)
            py = p.y_at(cx)
            if py is None:
                continue
            d = abs(cx - x) * 0.5 + abs(py - y)
            if best is None or d < best[0]:
                best = (d, p.id)
        return best[1] if best else None


def _sample_xs(p: Platform, extra: list[float] | None = None) -> list[float]:
    xs = [p.min_x, p.max_x, p.center_x]
    if extra:
        for x in extra:
            if p.min_x <= x <= p.max_x:
                xs.append(x)
    # endpoints of each segment
    for s in p.segments:
        xs.extend([s.min_x, s.max_x])
    uniq: list[float] = []
    for x in sorted(xs):
        if not uniq or abs(x - uniq[-1]) > 1.0:
            uniq.append(x)
    return uniq


def build_platform_graph(map_data: MapData, physics: PhysicsProfile,
                         narrow_width_px: float = 70.0, speed_pct: float = 100.0,
                         include_teleport: bool = True, include_ropes: bool = True,
                         include_portals: bool = True, jump_margin: float = 16.0,
                         cliff_margin: float = 10.0,
                         max_drop: float = 900.0) -> PlatformGraph:
    platforms = merge_footholds(map_data.footholds)
    graph = PlatformGraph(platforms=platforms, ropes=list(map_data.ropes),
                          edges=[], map_id=map_data.map_id)
    speed = physics.walk_speed_at(speed_pct)
    tp_dx = physics.teleport_dx_at(speed_pct)
    jump_h = physics.jump_height()
    step_h = physics.step_height

    def platform_for_portal(p: Portal) -> int | None:
        return graph.platform_at(p.x, p.y, tol=60.0)

    for p in platforms:
        p._ensure()
    # ---------- jump / walk-drop / teleport edges ----------
    for p in platforms:
        pxs = _sample_xs(p)
        for q in platforms:
            if q.id == p.id:
                continue
            qxs = _sample_xs(q)
            best: tuple[float, Edge] | None = None

            # jump edges: try candidate takeoff/landing combos
            for xt in pxs:
                yp = p.y_at(xt)
                if yp is None:
                    continue
                xt_c = p.clamp_x(xt, cliff_margin)
                yp_c = p.y_at(xt_c)
                if yp_c is None:
                    continue
                for xl in qxs:
                    yq = q.y_at(xl)
                    if yq is None:
                        continue
                    drop = yq - yp_c
                    if drop < -(jump_h * 0.92) or drop > max_drop:
                        continue
                    dx = xl - xt_c
                    if not physics.can_jump_to(dx, drop, speed_pct, margin=jump_margin):
                        continue
                    t = physics.time_to_land(drop) or 0.0
                    cost = abs(dx) / max(1.0, speed) + t + 0.12
                    if drop < -(step_h + 1.0):
                        kind = "JUMP_UP"
                    elif drop > step_h + 1.0:
                        kind = "JUMP_DROP"
                    else:
                        kind = "JUMP_SIDE"
                    e = Edge(p.id, q.id, kind, xt_c, xl, cost, drop=drop)
                    if best is None or cost < best[0]:
                        best = (cost, e)

            # walk-drop edges (walk off an edge and fall onto q)
            for side in (1, -1):   # +1 right edge, -1 left edge
                xe = p.max_x if side > 0 else p.min_x
                xe_c = p.clamp_x(xe, cliff_margin * 0.5)
                yp = p.y_at(xe_c)
                if yp is None:
                    continue
                # landing candidate: prefer points of q in fall drift direction within q span
                picks = []
                for xl in qxs:
                    yq = q.y_at(xl)
                    if yq is None:
                        continue
                    drop = yq - yp
                    if drop <= step_h + 2.0 or drop > max_drop:
                        continue
                    if (xl - xe_c) * side < -2.0:
                        continue
                    drift = physics.walk_drop_reach(drop, speed_pct)
                    dist = abs(xl - xe_c)
                    if dist <= drift + jump_margin:
                        picks.append((dist, xl, drop))
                if picks:
                    dist, xl, drop = min(picks, key=lambda t: t[0])
                    cost = dist / max(1.0, speed) + physics.time_to_land(drop, vy0=0.0) or 0.6
                    cost = dist / max(1.0, speed) + (physics.time_to_land(drop, vy0=0.0) or 0.5) + 0.15
                    e = Edge(p.id, q.id, "WALK_DROP", xe_c, xl, cost, drop=drop)
                    if best is None or cost < best[0]:
                        best = (cost, e)

            # teleport_x edges
            if include_teleport and tp_dx > 0:
                for xt, xl in _best_span_pairs(p, q):
                    yp = p.y_at(p.clamp_x(xt, cliff_margin))
                    yq = q.y_at(xl)
                    if yp is None or yq is None:
                        continue
                    if abs(yq - yp) > step_h + 12.0:
                        continue
                    dx = abs(xl - xt)
                    if 40.0 <= dx <= max(40.0, tp_dx * 1.05):
                        kind = "TELEPORT_X"
                        cost = 0.30 + 0.15 * (dx / max(1.0, tp_dx))
                        e = Edge(p.id, q.id, kind, xt, xl, cost, drop=yq - yp)
                        if best is None or cost < best[0]:
                            best = (cost, e)

            if best is not None:
                graph.edges.append(best[1])

    # ---------- rope edges ----------
    if include_ropes:
        for r in graph.ropes:
            top_pid = _rope_endpoint_platform(graph, r.x, r.top_y, prefer_below=False)
            bot_pid = _rope_endpoint_platform(graph, r.x, r.bottom_y, prefer_below=True)
            if top_pid is not None and bot_pid is not None and top_pid != bot_pid:
                height = max(1.0, abs(r.bottom_y - r.top_y))
                cost = height / 230.0 + 0.25
                graph.edges.append(Edge(top_pid, bot_pid, "CLIMB", r.x, r.x, cost, rope_id=r.id))
                graph.edges.append(Edge(bot_pid, top_pid, "CLIMB", r.x, r.x, cost, rope_id=r.id))
            # rope transfer (jump-grab from neighboring platforms onto the rope)
            for p in platforms:
                if p.id in (top_pid, bot_pid):
                    continue
                xc = p.clamp_x(r.x)
                if abs(xc - r.x) > 36.0:
                    continue
                yp = p.y_at(xc)
                if yp is None:
                    continue
                dy = yp - r.top_y           # positive: platform below rope top
                # jump must be able to reach some part of the rope (rope lowest point within jump apex)
                rope_reachable = (r.bottom_y >= yp - jump_h * 0.92) and (r.top_y <= yp + 40.0)
                if rope_reachable and -jump_h * 0.5 <= dy <= 260.0:
                    dest = top_pid if top_pid is not None else bot_pid
                    if dest is None or dest == p.id:
                        continue
                    if abs(xc - r.x) <= physics.jump_distance(speed_pct) * 0.85 + 20.0:
                        graph.edges.append(Edge(p.id, dest, "ROPE_TRANSFER", xc, r.x,
                                                0.45, rope_id=r.id, drop=dy))

    # ---------- intra-map portals ----------
    if include_portals:
        by_name = {}
        for pt in map_data.portals:
            if pt.name:
                by_name.setdefault(pt.name, pt)
        for pt in map_data.portals:
            if not pt.to_name:
                continue
            if pt.to_map not in (map_data.map_id, 999999999, 0):
                continue
            dest_portal = by_name.get(pt.to_name)
            if dest_portal is None or dest_portal is pt:
                continue
            a = platform_for_portal(pt)
            b = platform_for_portal(dest_portal)
            if a is None or b is None or a == b:
                continue
            graph.edges.append(Edge(a, b, "PORTAL", pt.x, dest_portal.x, 0.10,
                                    portal_index=pt.index, drop=dest_portal.y - pt.y))

    graph.__post_init__()
    return graph


def _best_span_pairs(p: Platform, q: Platform) -> list[tuple[float, float]]:
    """Candidate (takeoff_x on p, landing_x on q) for horizontal teleports."""
    pairs = []
    for xt in (p.max_x, p.min_x):
        xc = p.clamp_x(xt)
        for xl in (q.min_x, q.max_x, q.center_x):
            pairs.append((xc, xl))
    # overlapping spans: nearest interior points
    ov_lo = max(p.min_x, q.min_x)
    ov_hi = min(p.max_x, q.max_x)
    if ov_hi > ov_lo:
        pairs.append((p.center_x, q.center_x))
    return pairs


def _rope_endpoint_platform(graph: PlatformGraph, rx: float, ry: float,
                            prefer_below: bool) -> int | None:
    best: tuple[float, int] | None = None
    for p in graph.platforms:
        cx = p.clamp_x(rx)
        if abs(cx - rx) > 26.0:
            continue
        py = p.y_at(cx)
        if py is None:
            continue
        dy = py - ry
        if prefer_below:
            if dy < -25.0 or dy > 140.0:
                continue
            score = abs(dy)
        else:
            if dy < -140.0 or dy > 90.0:
                continue
            score = abs(dy + 5.0)
        if best is None or score < best[0]:
            best = (score, p.id)
    return best[1] if best else None
