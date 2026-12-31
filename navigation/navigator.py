"""Non-blocking platform navigation FSM (walk / jump / climb / rope-grab / teleport / portal)."""
from __future__ import annotations

from dataclasses import dataclass

from navigation.path_planner import NavPath, plan_path
from navigation.physics import PhysicsProfile
from navigation.platform_graph import PlatformGraph

JUMP_KINDS = ("JUMP_UP", "JUMP_SIDE", "JUMP_DROP", "WALK_DROP")
TELEPORT_KINDS = ("TELEPORT_X", "TELEPORT_UP", "TELEPORT_DOWN")
CLIMB_KINDS = ("CLIMB", "ROPE_TRANSFER")


@dataclass
class NavConfig:
    narrow_width_px: float = 70.0
    micro_align_tap_ms: float = 30.0
    settle_ms: float = 80.0
    cliff_margin_px: float = 12.0
    rope_grab_lockout_ms: float = 150.0
    align_tol_px: float = 4.0
    exec_lockout_s: float = 0.08
    rope_grab_tol_px: float = 12.0
    rope_grab_timeout_s: float = 0.9
    settle_timeout_s: float = 1.8
    final_walk_tol_px: float = 6.0

    @classmethod
    def from_dict(cls, d: dict | None) -> "NavConfig":
        d = d or {}
        return cls(
            narrow_width_px=float(d.get("narrow_width_px", 70.0)),
            micro_align_tap_ms=float(d.get("micro_align_tap_ms", 30.0)),
            settle_ms=float(d.get("settle_ms", 80.0)),
            cliff_margin_px=float(d.get("cliff_margin_px", 12.0)),
            rope_grab_lockout_ms=float(d.get("rope_grab_lockout_ms", 150.0)),
            align_tol_px=float(d.get("align_tol_px", 4.0)),
            exec_lockout_s=float(d.get("exec_lockout_s", 0.08)),
            rope_grab_tol_px=float(d.get("rope_grab_tol_px", 12.0)),
            rope_grab_timeout_s=float(d.get("rope_grab_timeout_s", 0.9)),
            settle_timeout_s=float(d.get("settle_timeout_s", 1.8)),
            final_walk_tol_px=float(d.get("final_walk_tol_px", 6.0)),
        )


class PlatformNavigator:
    def __init__(self, actions, graph: PlatformGraph, physics: PhysicsProfile,
                 cfg: NavConfig | dict | None = None, log_fn=None):
        self.actions = actions
        self.graph = graph
        self.physics = physics
        self.cfg = cfg if isinstance(cfg, NavConfig) else NavConfig.from_dict(cfg)
        self.log_fn = log_fn
        self.diag: list[str] = []
        self.state = "IDLE"
        self.path: NavPath | None = None
        self.step_idx = 0
        self.misses = 0
        self.last_miss = False
        self._next_tap_t = 0.0
        self._exec_ts = 0.0
        self._settle_deadline = 0.0
        self._cur_pid: int | None = None
        self._held_dir: str | None = None
        self._goal_x: float | None = None
        self._align_ctx: dict | None = None
        self._leg_ctx: dict | None = None
        self._land_logged = False

    # ---- diagnostics ----
    def _log(self, msg: str) -> None:
        line = "[NAV] " + str(msg)
        self.diag.append(line)
        if len(self.diag) > 300:
            del self.diag[:len(self.diag) - 300]
        fn = self.log_fn
        try:
            if fn is not None:
                fn(line)
            else:
                print(line, flush=True)
        except Exception:  # noqa: BLE001
            pass

    def _held_list(self) -> list:
        try:
            if hasattr(self.actions, "held_keys"):
                return list(self.actions.held_keys())
        except Exception:  # noqa: BLE001
            pass
        return []

    def set_cliff_margin(self, px: float) -> float:
        """运行时调整起跳崖边安全余量（px，可从 20 往下试）。"""
        self.cfg.cliff_margin_px = max(0.0, float(px))
        self._log("[CFG] cliff_margin_px=%.1f" % self.cfg.cliff_margin_px)
        return self.cfg.cliff_margin_px

    # ---- planning ----
    def plan_to(self, wx: float, wy: float, goal_x: float, goal_pid: int | None = None,
                goal_y: float | None = None, speed_pct: float = 100.0) -> bool:
        path = plan_path(self.graph, self.physics, wx, wy, goal_x, goal_pid=goal_pid,
                         goal_y=goal_y, speed_pct=speed_pct)
        if path is None:
            self.state = "REPLAN"
            self.last_miss = True
            return False
        self.follow(path)
        return True

    def follow(self, path: NavPath) -> None:
        self.path = path
        self.step_idx = 0
        self._goal_x = path.goal_x
        self.last_miss = False
        self._cur_pid = path.start_pid
        if path.steps:
            self.state = "ALIGN"
            self._enter_leg()
        else:
            self.state = "FINAL_WALK"

    def _enter_leg(self) -> None:
        self._next_tap_t = 0.0
        self._align_ctx = None
        self._leg_ctx = None
        self._land_logged = False

    # ---- helpers ----
    def _edge(self):
        if self.path is None or self.step_idx >= len(self.path.steps):
            return None
        return self.path.steps[self.step_idx].edge

    def _stop(self, bypass: bool = False) -> None:
        try:
            self.actions.move_dir(None, bypass=bypass)
        except Exception:  # noqa: BLE001
            pass
        self._held_dir = None

    def _hold(self, direction: str) -> None:
        if self._held_dir == direction:
            return
        self.actions.move_dir(direction)
        self._held_dir = direction

    def _release_climb_keys(self) -> None:
        for k in (self.actions.keys.get("up"), self.actions.keys.get("down")):
            try:
                self.actions.key_up(k, bypass=True)
            except Exception:  # noqa: BLE001
                pass

    def reset_transient_on_resume(self, now: float | None = None) -> None:
        self._stop(bypass=True)
        self._release_climb_keys()
        for kname in ("jump", "teleport"):
            key = (self.actions.keys or {}).get(kname)
            if key:
                try:
                    self.actions.key_up(key, bypass=True)
                except Exception:  # noqa: BLE001
                    pass
        try:
            if hasattr(self.actions, "clear_tap_impulse"):
                self.actions.clear_tap_impulse()
        except Exception:  # noqa: BLE001
            pass
        self.state = "IDLE"
        self.path = None
        self.step_idx = 0
        self._held_dir = None

    # ---- FSM tick ----
    def tick(self, now: float, wx: float, wy: float, vx: float = 0.0, vy: float = 0.0,
             on_platform: int | None = None) -> dict:
        if self.actions.override_active or getattr(self.actions, "human_paused", False):
            self._stop(bypass=False)
            return {"state": "PAUSED", "done": False, "missed": False}
        pid = on_platform
        if pid is None:
            pid = self.graph.platform_at(wx, wy)
        if pid is not None:
            self._cur_pid = pid
        out = {"state": self.state, "done": False, "missed": False, "step_idx": self.step_idx}

        if self.state in ("IDLE", "DONE", "REPLAN", "PAUSED"):
            out["state"] = self.state
            out["done"] = self.state == "DONE"
            out["missed"] = self.state == "REPLAN"
            return out

        if self.state == "FINAL_WALK":
            goal = self._goal_x if self._goal_x is not None else wx
            err = goal - wx
            if abs(err) <= self.cfg.final_walk_tol_px:
                self._stop()
                self.state = "DONE"
            else:
                self._hold("right" if err > 0 else "left")
            out.update(state=self.state, done=self.state == "DONE")
            return out

        edge = self._edge()
        if edge is None:
            self._stop()
            self.state = "FINAL_WALK"
            out["state"] = self.state
            return out

        P = self.graph.platform(edge.from_pid)
        Q = self.graph.platform(edge.to_pid)
        if P is None or Q is None:
            self._stop()
            self.state = "REPLAN"
            self.last_miss = True
            out.update(state="REPLAN", missed=True)
            return out

        if self.state in ("ALIGN", "ALIGN_TAP"):
            # sanity: still on the edge's source platform
            if pid is not None and pid != edge.from_pid:
                self._stop()
                self.last_miss = True
                self.misses += 1
                self.state = "REPLAN"
                out.update(state="REPLAN", missed=True)
                return out
            raw_takeoff = float(edge.takeoff_x)
            tx = P.clamp_x(raw_takeoff, self.cfg.cliff_margin_px)
            eff_wx = self.physics.eff_wx(wx, vx)
            err = tx - eff_wx
            narrow_to_narrow = P.is_narrow(self.cfg.narrow_width_px) and Q.is_narrow(self.cfg.narrow_width_px)
            direction = "right" if err > 0 else "left"
            if abs(err) <= self.cfg.align_tol_px:
                self._align_ctx = {
                    "raw_takeoff_x": raw_takeoff,
                    "takeoff_x": float(tx),
                    "raw_wx": float(wx),
                    "eff_wx": float(eff_wx),
                    "vx": float(vx),
                    "cliff_margin": float(self.cfg.cliff_margin_px),
                }
                self._stop()
                self._commit_edge(edge, tx, now)
                out["state"] = self.state
                return out
            if narrow_to_narrow:
                # atomic micro taps + brief settle rest on narrow-to-narrow only
                if self.state != "ALIGN_TAP":
                    self._stop()
                    self.state = "ALIGN_TAP"
                    self._next_tap_t = now
                if now >= self._next_tap_t:
                    self.actions.tap_key(self.actions.keys[direction],
                                         self.cfg.micro_align_tap_ms / 1000.0)
                    self._next_tap_t = now + (self.cfg.settle_ms / 1000.0) + 0.02
            else:
                if self.state != "ALIGN":
                    self.state = "ALIGN"
                self._hold(direction)
            out["state"] = self.state
            return out

        if self.state == "EXEC_JUMP":
            if now - self._exec_ts >= self.cfg.exec_lockout_s:
                self._stop()   # EXEC_JUMP 退出时干净释放方向键
                self._log("[RELEASE] EXEC_JUMP->SETTLE edge_type=%s stop_dir=True held=%s" % (
                    str(getattr(edge, "kind", "")), self._held_list()))
                self.state = "SETTLE"
                self._settle_deadline = now + self.cfg.settle_timeout_s
            out["state"] = self.state
            return out

        if self.state == "ROPE_GRAB":
            rope = self._rope_for(edge)
            rope_x = rope.x if rope is not None else edge.land_x
            # 起跳后短暂锁定，避免低绳上过早误抓
            if now - self._exec_ts < self.cfg.rope_grab_lockout_ms / 1000.0:
                out["state"] = self.state
                return out
            # 延迟补偿抓绳：用 eff_wx = wx + vx * obs_lag_sec
            in_window, eff_wx = self.physics.jump_grab_rope(
                wx, vx, rope_x, tolerance=self.cfg.rope_grab_tol_px)
            if in_window:
                self.actions.key_down(self.actions.keys["up"])
                self.state = "EXEC_CLIMB"
                self._settle_deadline = now + 2.5
            elif now - self._exec_ts > self.cfg.rope_grab_timeout_s:
                self._release_climb_keys()
                self.last_miss = True
                self.misses += 1
                self.state = "REPLAN"
                out.update(state="REPLAN", missed=True)
                return out
            out["state"] = self.state
            return out

        if self.state == "EXEC_CLIMB":
            rope = self._rope_for(edge)
            rope_x = rope.x if rope is not None else edge.land_x
            target_y = Q.y_at(Q.clamp_x(rope_x))
            dy = None if target_y is None else target_y - wy
            at_target = (pid == edge.to_pid) or (dy is not None and abs(dy) <= 14.0)
            if at_target:
                self._release_climb_keys()
                self.state = "SETTLE"
                self._settle_deadline = now + self.cfg.settle_timeout_s
            elif dy is not None:
                if dy < 0:
                    self.actions.key_up(self.actions.keys["down"])
                    self.actions.key_down(self.actions.keys["up"])
                else:
                    self.actions.key_up(self.actions.keys["up"])
                    self.actions.key_down(self.actions.keys["down"])
                if now > self._settle_deadline:
                    self._release_climb_keys()
                    self.last_miss = True
                    self.misses += 1
                    self.state = "REPLAN"
                    out.update(state="REPLAN", missed=True)
                    return out
            out["state"] = self.state
            return out

        if self.state == "SETTLE":
            landed = (pid == edge.to_pid)
            y_land = Q.y_at(Q.clamp_x(edge.land_x))
            # platform identity wins when known; y-proximity only when platform undetectable
            success = landed or (pid is None and y_land is not None and abs(wy - y_land) <= 28.0)
            if success:
                if not self._land_logged:
                    self._log_landing(edge, Q, wx, wy, pid, True, "landed")
                    self._land_logged = True
                if now >= self._settle_deadline - self.cfg.settle_timeout_s + self.cfg.settle_ms / 1000.0:
                    self._finish_leg()
            else:
                if not self._land_logged and pid is not None and pid != edge.to_pid:
                    self._log_landing(edge, Q, wx, wy, pid, False, "dropped_on_pid_%s" % pid)
                    self._land_logged = True
                if now >= self._settle_deadline:
                    if not self._land_logged:
                        self._log_landing(edge, Q, wx, wy, pid, False, "settle_timeout")
                        self._land_logged = True
                    self.last_miss = True
                    self.misses += 1
                    self.state = "REPLAN"
                    out.update(state="REPLAN", missed=True)
                    return out
            out["state"] = self.state
            return out

        out["state"] = self.state
        return out

    def _rope_for(self, edge):
        if edge.rope_id is None:
            return None
        for r in self.graph.ropes:
            if r.id == edge.rope_id:
                return r
        return None

    def _log_takeoff(self, edge, tx: float, direction, sent) -> None:
        P = self.graph.platform(edge.from_pid)
        ctx = self._align_ctx or {}
        b = "[%.1f,%.1f]" % (P.min_x, P.max_x) if P is not None else "[]"
        hold_ms = getattr(self.actions, "JUMP_HOLD_MS", 90.0)
        self._leg_ctx = {
            "edge_type": str(edge.kind), "from_pid": edge.from_pid, "to_pid": edge.to_pid,
            "raw_takeoff_x": ctx.get("raw_takeoff_x", float(edge.takeoff_x)),
            "takeoff_x": float(tx), "raw_wx": ctx.get("raw_wx"), "eff_wx": ctx.get("eff_wx"),
            "vx": ctx.get("vx"), "jump_ms": float(hold_ms),
            "cliff_margin": float(ctx.get("cliff_margin", self.cfg.cliff_margin_px)),
            "direction": direction, "sent": sent,
        }
        self._log(
            "[TAKEOFF] pid=%s bounds=%s raw_takeoff_x=%.1f takeoff_x=%.1f raw_wx=%.1f "
            "eff_wx=%.1f vx=%.1f edge_type=%s jump_ms=%.0f cliff_margin=%.1f dir=%s sent=%s" % (
                edge.from_pid, b, float(self._leg_ctx["raw_takeoff_x"]), float(tx),
                float(ctx.get("raw_wx", 0.0)), float(ctx.get("eff_wx", 0.0)),
                float(ctx.get("vx", 0.0)), str(edge.kind), float(hold_ms),
                float(self._leg_ctx["cliff_margin"]), str(direction), str(sent)))

    def _log_landing(self, edge, Q, wx: float, wy: float, pid, success: bool, reason: str) -> None:
        qmin, qmax = float(Q.min_x), float(Q.max_x)
        dx_out = 0.0
        if wx < qmin:
            dx_out = qmin - wx
        elif wx > qmax:
            dx_out = wx - qmax
        target_y = Q.y_at(max(qmin, min(qmax, float(wx))))
        dy = None if target_y is None else float(wy) - float(target_y)
        ctx = self._leg_ctx or {}
        self._log(
            "[LANDING] edge_type=%s from=%s->%s success=%s reason=%s actual=(%.1f,%.1f) "
            "on_platform=%s target_range=[%.1f,%.1f] target_y=%s dx_out=%.1f dy=%s "
            "eff_wx=%s cliff_margin=%.1f held=%s" % (
                str(getattr(edge, "kind", "")), getattr(edge, "from_pid", "?"), getattr(edge, "to_pid", "?"),
                bool(success), reason, float(wx), float(wy), str(pid), qmin, qmax,
                ("%.1f" % target_y) if target_y is not None else "None", dx_out,
                ("%.1f" % dy) if dy is not None else "None",
                ("%.1f" % ctx["eff_wx"]) if ctx.get("eff_wx") is not None else "None",
                float(self.cfg.cliff_margin_px), self._held_list()))

    def _commit_edge(self, edge, tx: float, now: float) -> None:
        self._exec_ts = now
        self._held_dir = None
        if edge.kind in JUMP_KINDS:
            d = edge.land_x - tx
            direction = "right" if d > 12 else ("left" if d < -12 else None)
            sent = self.actions.jump(direction)
            self._log_takeoff(edge, tx, direction, sent)
            self.state = "EXEC_JUMP"
            self._settle_deadline = now + self.cfg.settle_timeout_s
        elif edge.kind in TELEPORT_KINDS:
            if edge.kind == "TELEPORT_UP":
                direction = "up"
            elif edge.kind == "TELEPORT_DOWN":
                direction = "down"
            else:
                d = edge.land_x - tx
                direction = "right" if d > 6 else ("left" if d < -6 else None)
            self.actions.teleport(direction)
            self.state = "SETTLE"
            self._settle_deadline = now + self.cfg.settle_timeout_s
        elif edge.kind == "PORTAL":
            self.actions.press(self.actions.keys["up"], 0.08)
            self.state = "SETTLE"
            self._settle_deadline = now + self.cfg.settle_timeout_s
        elif edge.kind == "ROPE_TRANSFER":
            rope = self._rope_for(edge)
            rope_x = rope.x if rope is not None else edge.land_x
            direction = "right" if rope_x - tx > 12 else ("left" if rope_x - tx < -12 else None)
            self.actions.jump(direction)
            self.state = "ROPE_GRAB"
        elif edge.kind == "CLIMB":
            self.actions.key_down(self.actions.keys["up"])
            self.state = "EXEC_CLIMB"
            self._settle_deadline = now + 2.5
        else:
            self.actions.jump(None)
            self.state = "EXEC_JUMP"

    def _finish_leg(self) -> None:
        self.step_idx += 1
        self._enter_leg()
        if self.path is not None and self.step_idx < len(self.path.steps):
            self.state = "ALIGN"
        else:
            self.state = "FINAL_WALK"
