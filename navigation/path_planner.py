"""Position-aware Dijkstra over the platform graph."""
from __future__ import annotations

import heapq
from dataclasses import dataclass

from navigation.physics import PhysicsProfile
from navigation.platform_graph import Edge, PlatformGraph


@dataclass
class PathStep:
    edge: Edge
    from_pid: int
    to_pid: int


@dataclass
class NavPath:
    steps: list[PathStep]
    total_cost: float
    start_pid: int
    goal_pid: int
    goal_x: float


def plan_path(graph: PlatformGraph, physics: PhysicsProfile,
              start_x: float, start_y: float, goal_x: float,
              goal_pid: int | None = None, goal_y: float | None = None,
              speed_pct: float = 100.0) -> NavPath | None:
    """Plan a platform route from (start_x, start_y) to a goal on a platform.

    State = (platform_id, arrival_x); movement along a platform costs |dx|/walk_speed.
    Returns NavPath with ordered edges (edge.takeoff_x / edge.land_x), or None if unreachable.
    """
    start_pid = graph.platform_at(start_x, start_y)
    if start_pid is None:
        start_pid = graph.nearest_platform(start_x, start_y)
    if start_pid is None:
        return None
    if goal_pid is None:
        if goal_y is None:
            return None
        goal_pid = graph.platform_at(goal_x, goal_y, tol=40.0)
        if goal_pid is None:
            goal_pid = graph.nearest_platform(goal_x, goal_y)
    if goal_pid is None:
        return None
    if start_pid == goal_pid:
        return NavPath(steps=[], total_cost=abs(goal_x - start_x) / max(1.0, physics.walk_speed_at(speed_pct)),
                       start_pid=start_pid, goal_pid=goal_pid, goal_x=goal_x)

    speed = max(1.0, physics.walk_speed_at(speed_pct))
    start_key = (start_pid, round(float(start_x), 3))
    dist: dict[tuple[int, float], float] = {start_key: 0.0}
    prev: dict[tuple[int, float], tuple[tuple[int, float] | None, Edge | None]] = {start_key: (None, None)}
    heap: list[tuple[float, int, float]] = [(0.0, start_pid, round(float(start_x), 3))]
    best_total: float | None = None
    best_key: tuple[int, float] | None = None

    while heap:
        d, pid, xpos = heapq.heappop(heap)
        key = (pid, xpos)
        if d > dist.get(key, float("inf")) + 1e-9:
            continue
        if best_total is not None and d >= best_total:
            break
        if pid == goal_pid:
            total = d + abs(float(goal_x) - xpos) / speed
            if best_total is None or total < best_total:
                best_total, best_key = total, key
            # goal platform reachable: still continue popping for potentially cheaper route
            continue
        for e in graph.edges_from(pid):
            cost = abs(e.takeoff_x - xpos) / speed + e.cost
            nd = d + cost
            nkey = (e.to_pid, round(float(e.land_x), 3))
            if nd < dist.get(nkey, float("inf")) - 1e-9:
                dist[nkey] = nd
                prev[nkey] = (key, e)
                heapq.heappush(heap, (nd, e.to_pid, round(float(e.land_x), 3)))

    if best_key is None or best_total is None:
        return None
    # reconstruct
    steps: list[PathStep] = []
    k = best_key
    while True:
        pkey, edge = prev[k]
        if pkey is None or edge is None:
            break
        steps.append(PathStep(edge=edge, from_pid=edge.from_pid, to_pid=edge.to_pid))
        k = pkey
    steps.reverse()
    return NavPath(steps=steps, total_cost=best_total, start_pid=start_pid,
                   goal_pid=goal_pid if goal_pid is not None else -1, goal_x=float(goal_x))
