"""Calibrated movement physics + reachability math."""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path


def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


@dataclass
class PhysicsProfile:
    gravity: float = 2000.0
    jump_vy0: float = -555.0
    max_fall_speed: float = 670.0
    walk_speed: float = 125.0
    feet_offset: float = 56.0
    obs_lag_sec: float = 0.115
    teleport_dist_x: float = 180.0
    teleport_dist_y: float = 40.0
    down_jump_press_ms: float = 60.0
    down_jump_hold_ms: float = 30.0
    step_height: float = 22.0
    jump_horizontal_scale: float = 1.0

    @classmethod
    def from_json(cls, path: str | Path) -> "PhysicsProfile":
        with open(path, "r", encoding="utf-8-sig") as fh:
            data = json.load(fh)
        dj = data.get("down_jump") or {}
        return cls(
            gravity=float(data.get("gravity", 2000.0)),
            jump_vy0=float(data.get("jump_vy0", -555.0)),
            max_fall_speed=float(data.get("max_fall_speed", 670.0)),
            walk_speed=float(data.get("walk_speed", 125.0)),
            feet_offset=float(data.get("feet_offset", 56.0)),
            obs_lag_sec=float(data.get("obs_lag_sec", 0.115)),
            teleport_dist_x=_clamp_teleport(data.get("teleport_dist_x", 180.0)),
            teleport_dist_y=_clamp_teleport(data.get("teleport_dist_y", 40.0)),
            down_jump_press_ms=float(dj.get("press_ms", 60.0)),
            down_jump_hold_ms=float(dj.get("hold_ms", 30.0)),
            step_height=float(data.get("step_height", 22.0)),
            jump_horizontal_scale=float(data.get("jump_horizontal_scale", 1.0)),
        )

    # ---- scaling ----
    def walk_speed_at(self, speed_pct: float = 100.0) -> float:
        pct = _clamp(float(speed_pct), 50.0, 200.0)
        return self.walk_speed * pct / 100.0

    def teleport_dx_at(self, speed_pct: float = 100.0) -> float:
        pct = _clamp(float(speed_pct), 50.0, 200.0)
        return self.teleport_dist_x * pct / 100.0

    def teleport_dy_at(self, speed_pct: float = 100.0) -> float:
        pct = _clamp(float(speed_pct), 50.0, 200.0)
        return self.teleport_dist_y * pct / 100.0

    # ---- jump math ----
    def air_time_flat(self) -> float:
        """Flight time returning to the same height."""
        return 2.0 * abs(self.jump_vy0) / max(1e-6, self.gravity)

    def jump_height(self) -> float:
        return self.jump_vy0 * self.jump_vy0 / (2.0 * max(1e-6, self.gravity))

    def jump_distance(self, speed_pct: float = 100.0) -> float:
        return self.walk_speed_at(speed_pct) * self.air_time_flat() * self.jump_horizontal_scale

    def _capped(self, vx: float, vy: float) -> tuple[float, float]:
        if vy > self.max_fall_speed > 0:
            vy = self.max_fall_speed
        return vx, vy

    def time_to_land(self, drop: float, vy0: float | None = None) -> float | None:
        """Time until vertical position reaches `drop` (positive = landing lower).

        Returns None when unreachable (e.g. above jump apex).
        """
        vy0 = self.jump_vy0 if vy0 is None else float(vy0)
        # 0.5*g*t^2 + vy0*t - drop = 0  (y grows downward)
        disc = vy0 * vy0 + 2.0 * self.gravity * drop
        if disc < 0:
            return None
        return (-vy0 + math.sqrt(disc)) / max(1e-6, self.gravity)

    def jump_horizontal_reach(self, drop: float, speed_pct: float = 100.0) -> float | None:
        """Max horizontal distance while jumping and landing `drop` px lower (negative = higher)."""
        t = self.time_to_land(drop)
        if t is None:
            return None
        return self.walk_speed_at(speed_pct) * t * self.jump_horizontal_scale

    def can_jump_to(self, dx: float, drop: float, speed_pct: float = 100.0,
                    margin: float = 14.0) -> bool:
        """Whether a jump can cover horizontal |dx| with vertical drop (positive = lower)."""
        if drop < -(self.jump_height() * 0.92):
            return False
        reach = self.jump_horizontal_reach(drop, speed_pct)
        if reach is None:
            return False
        return abs(dx) <= reach + margin

    def walk_drop_reach(self, drop: float, speed_pct: float = 100.0) -> float:
        """Horizontal drift while walking off a ledge and falling `drop` px."""
        drop = max(0.0, float(drop))
        t_fall_peak = abs(self.jump_vy0) / max(1e-6, self.gravity)
        # walking off a ledge: starts with vy=0, accelerate under gravity with max_fall cap
        t = math.sqrt(2.0 * drop / max(1e-6, self.gravity))
        cap_t = self.max_fall_speed / max(1e-6, self.gravity)
        if t > cap_t:
            fall_dist_after_cap = drop - 0.5 * self.gravity * cap_t * cap_t
            t = cap_t + fall_dist_after_cap / max(1e-6, self.max_fall_speed)
        t = max(t, 0.0)
        return self.walk_speed_at(speed_pct) * t

    # ---- lag compensation ----
    def eff_wx(self, wx: float, vx: float) -> float:
        return float(wx) + float(vx) * self.obs_lag_sec

    def jump_grab_rope(self, wx: float, vx: float, rope_x: float,
                       tolerance: float = 12.0) -> tuple[bool, float]:
        """Delay-compensated rope grab decision.

        Returns (in_grab_window, effective_x). Callers should use the predicted
        effective X (wx + vx * obs_lag_sec) instead of the stale raw minimap X.
        """
        eff = self.eff_wx(wx, vx)
        return abs(eff - float(rope_x)) <= float(tolerance), eff


def _clamp_teleport(value: float | int) -> float:
    """Teleport distance is configurable in [40, 500] px (0 disables vertical teleport)."""
    try:
        v = float(value)
    except (TypeError, ValueError):
        return 40.0
    if v == 0.0:
        return 0.0
    return _clamp(v, 40.0, 500.0)
