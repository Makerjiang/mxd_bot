"""Non-blocking cross-map waypoint / patrol FSM built on the global portal graph."""
from __future__ import annotations

from dataclasses import dataclass

from navigation.world_graph import PortalEdge, WorldGraph

PORTAL_ENTER_TIMEOUT_S = 3.0


@dataclass
class TourStop:
    map_id: int
    goal_x: float | None = None
    label: str = ""


class WorldNavigator:
    """Drives a tour of map waypoints using inter-map portal routes.

    States: IDLE -> TRANSIT (walk to portal) -> ENTER_PORTAL (wait for map change) ->
    AT_WAYPOINT -> (next leg / loop) -> DONE.
    """

    def __init__(self, graph: WorldGraph, loop: bool = False):
        self.graph = graph
        self.loop = bool(loop)
        self.stops: list[TourStop] = []
        self.stop_idx = 0
        self.state = "IDLE"
        self._leg: list[PortalEdge] = []
        self._enter_ts = 0.0
        self._ocr_check_pending = False
        self.error = ""

    # ---- setup ----
    def set_tour(self, stops: list[TourStop | dict], loop: bool = False) -> None:
        self.stops = [s if isinstance(s, TourStop) else TourStop(**s) for s in stops]
        self.loop = bool(loop)
        self.stop_idx = 0
        self._leg = []
        self.state = "IDLE"
        self._ocr_check_pending = False
        self.error = ""

    def notify_portal_entered(self, now: float) -> None:
        """Caller signals the portal 'up' key was pressed this tick."""
        if self.state == "TRANSIT":
            self.state = "ENTER_PORTAL"
            self._enter_ts = now

    @property
    def current_stop(self) -> TourStop | None:
        if 0 <= self.stop_idx < len(self.stops):
            return self.stops[self.stop_idx]
        return None

    def _advance_stop(self) -> bool:
        """Move to next stop; returns False when the whole tour is finished (non-loop)."""
        self.stop_idx += 1
        if self.stop_idx >= len(self.stops):
            if self.loop:
                self.stop_idx = 0
            else:
                self.state = "DONE"
                return False
        self._leg = []
        self.state = "IDLE"
        return True

    def _plan_leg(self, map_id: int) -> bool:
        stop = self.current_stop
        if stop is None:
            self.state = "DONE"
            return False
        edges = self.graph.route_edges(int(map_id), int(stop.map_id))
        if edges is None:
            self.error = f"no route {map_id} -> {stop.map_id}"
            self.state = "DONE"
            return False
        self._leg = edges
        self.state = "TRANSIT"
        return True

    # ---- tick ----
    def tick(self, now: float, map_id: int, wx: float, wy: float) -> dict:
        ocr_check = self._ocr_check_pending
        self._ocr_check_pending = False
        out = {"state": self.state, "target": None, "arrived_waypoint": False,
               "needs_map_ocr_check": ocr_check, "done": False, "error": ""}
        mid = int(map_id)
        just_arrived = False

        if self.state == "DONE":
            out.update(state="DONE", done=True, error=self.error)
            return out
        if not self.stops:
            out["state"] = "IDLE"
            return out

        # 1) waiting for portal transition to complete
        if self.state == "ENTER_PORTAL" and self._leg:
            edge = self._leg[0]
            if mid == edge.to_map:
                self._leg.pop(0)
                self._ocr_check_pending = True
                out["needs_map_ocr_check"] = True
                if self._leg:
                    self.state = "TRANSIT"
                else:
                    self.state = "AT_WAYPOINT"
                    out["arrived_waypoint"] = True
                    just_arrived = True
            elif now - self._enter_ts > PORTAL_ENTER_TIMEOUT_S:
                self.state = "TRANSIT"      # retry approaching the portal
            else:
                out["state"] = self.state
                out["target"] = self._portal_target(edge)
                return out

        # 2) at waypoint -> advance to next stop on the following tick
        if self.state == "AT_WAYPOINT" and not just_arrived:
            if not self._advance_stop():
                out.update(state="DONE", done=True, error=self.error)
                return out

        # 3) idle: id either already on target map or plan leg
        if self.state == "IDLE":
            stop = self.current_stop
            if stop is None:
                out.update(state="DONE", done=True)
                return out
            if mid == int(stop.map_id):
                self.state = "AT_WAYPOINT"
                out.update(state="AT_WAYPOINT", arrived_waypoint=True)
                return out
            if not self._plan_leg(mid):
                out.update(state="DONE", done=True, error=self.error)
                return out
            out.update(state=self.state, target=self._portal_target(self._leg[0]))
            return out

        # 4) transit: keep leg aligned with the actual map
        while self._leg and self._leg[0].from_map != mid:
            if self._leg[0].to_map == mid:
                self._leg.pop(0)
                self._ocr_check_pending = True
                out["needs_map_ocr_check"] = True
                if not self._leg:
                    self.state = "AT_WAYPOINT"
                    out.update(state="AT_WAYPOINT", arrived_waypoint=True)
                    return out
            else:
                if not self._plan_leg(mid):
                    out.update(state="DONE", done=True, error=self.error)
                    return out
                break
        if not self._leg:
            self.state = "AT_WAYPOINT"
            out.update(state="AT_WAYPOINT", arrived_waypoint=True)
            return out

        out["state"] = self.state
        out["target"] = self._portal_target(self._leg[0])
        return out

    @staticmethod
    def _portal_target(edge: PortalEdge) -> dict:
        return {"kind": "portal", "x": edge.x, "y": edge.y,
                "portal_name": edge.portal_name, "to_map": edge.to_map}
