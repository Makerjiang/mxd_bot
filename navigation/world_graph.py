"""Global inter-map portal graph."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass

from map_data.map_loader import MapData

SENTINEL_MAPS = (0, 999999999)


@dataclass(frozen=True)
class PortalEdge:
    from_map: int
    to_map: int
    portal_name: str
    to_name: str
    x: float
    y: float
    portal_index: int = 0


class WorldGraph:
    def __init__(self) -> None:
        self._adj: dict[int, list[PortalEdge]] = {}

    def add(self, edge: PortalEdge) -> None:
        self._adj.setdefault(int(edge.from_map), []).append(edge)

    @classmethod
    def build_from_maps(cls, maps: list[MapData]) -> "WorldGraph":
        known = {int(m.map_id) for m in maps}
        g = cls()
        for md in maps:
            for p in md.portals:
                if p.to_map in SENTINEL_MAPS:
                    continue
                if p.type == 0 and not p.to_name:
                    continue
                g.add(PortalEdge(from_map=int(md.map_id), to_map=int(p.to_map),
                                 portal_name=p.name, to_name=p.to_name,
                                 x=p.x, y=p.y, portal_index=p.index))
        # deduplicate: keep first portal per (from, to)
        for mid in list(g._adj.keys()):
            seen = set()
            uniq: list[PortalEdge] = []
            for e in sorted(g._adj[mid], key=lambda e: (e.to_map, e.portal_index)):
                if e.to_map in seen:
                    continue
                seen.add(e.to_map)
                uniq.append(e)
            g._adj[mid] = uniq
        return g

    def neighbors(self, map_id: int) -> list[int]:
        return [e.to_map for e in self._adj.get(int(map_id), [])]

    def edges(self, map_id: int) -> list[PortalEdge]:
        return list(self._adj.get(int(map_id), []))

    def shortest_route(self, start_map: int, goal_map: int) -> list[int] | None:
        start_map, goal_map = int(start_map), int(goal_map)
        if start_map == goal_map:
            return [start_map]
        if start_map not in self._adj:
            return None
        prev: dict[int, int] = {start_map: start_map}
        q: deque[int] = deque([start_map])
        while q:
            cur = q.popleft()
            for nxt in sorted(self.neighbors(cur)):
                if nxt in prev:
                    continue
                prev[nxt] = cur
                if nxt == goal_map:
                    path = [goal_map]
                    while path[-1] != start_map:
                        path.append(prev[path[-1]])
                    path.reverse()
                    return path
                q.append(nxt)
        return None

    def route_edges(self, start_map: int, goal_map: int) -> list[PortalEdge] | None:
        route = self.shortest_route(start_map, goal_map)
        if route is None:
            return None
        out: list[PortalEdge] = []
        for a, b in zip(route, route[1:]):
            edge = next((e for e in self._adj.get(a, []) if e.to_map == b), None)
            if edge is None:
                return None
            out.append(edge)
        return out
