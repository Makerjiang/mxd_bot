"""Doc 05: hierarchical combat FSM, platform patrol FSM, motion controller and recovery.

Runs synchronously through ``tick()``; blocking motion primitives are intended to be driven
from a dedicated worker thread so the vision producer is never blocked.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from enum import Enum
from typing import Any, Callable, Optional


# 多层巡逻分层：按真实平台 y 坐标划分 4 个纵向层带（y 向下为正）
PATROL_LAYER_SPECS = (
    ("底层", 0.0, None, "left_to_right"),
    ("中下层", -350.0, 0.0, "right_to_left"),
    ("中上层", -600.0, -350.0, "left_to_right"),
    ("顶层", None, -600.0, "right_to_left"),
)


def build_layered_patrol_plan(graph: Any) -> dict:
    """Plan a bottom-to-top serpentine multi-layer patrol route over all platforms."""
    if graph is None:
        return {"route": [], "layers": []}
    layers = []
    used = set()
    try:
        nodes = list(graph.nodes)
    except Exception:  # noqa: BLE001
        nodes = []
    for idx, (name, lo, hi, direction) in enumerate(PATROL_LAYER_SPECS):
        picked = []
        for n in nodes:
            try:
                nid = int(n.id)
                y = float(n.y)
            except Exception:  # noqa: BLE001
                continue
            if nid in used:
                continue
            if lo is not None and y < lo:
                continue
            if hi is not None and y >= hi:
                continue
            picked.append(n)
        picked.sort(key=lambda n: ((float(n.x_min) + float(n.x_max)) * 0.5,
                                   float(n.x_min), int(n.id)))
        if direction == "right_to_left":
            picked.reverse()
        ids = [int(n.id) for n in picked]
        used.update(ids)
        layers.append({"index": idx + 1, "name": name, "direction": direction,
                       "platform_ids": ids})
    # 兜底：若存在不在层带范围内的异常节点，追加到末尾避免漏巡
    leftovers = [n for n in nodes if int(n.id) not in used]
    if leftovers:
        leftovers.sort(key=lambda n: (float(n.y), float(n.x_min), int(n.id)))
        ids = [int(n.id) for n in leftovers]
        layers.append({"index": len(layers) + 1, "name": "其他", "direction": "left_to_right",
                       "platform_ids": ids})
    route = [pid for layer in layers for pid in layer["platform_ids"]]
    return {"route": route, "layers": layers}


class BotState(str, Enum):
    IDLE = "空闲"
    PATROLLING = "巡逻中"
    APPROACHING = "靠近怪物"
    ATTACKING = "攻击歼灭"
    LOOTING = "拾取物品"
    UNSTUCK = "卡死脱困"
    ATTACK_ONLY_WAIT = "仅攻击待命"


class PatrolPhase(str, Enum):
    OBSERVE = "OBSERVE"
    PLAN = "PLAN"
    EXECUTE = "EXECUTE"
    VERIFY = "VERIFY"
    RECOVER = "RECOVER"
    ARRIVED = "ARRIVED"
    POSITIONING = "POSITIONING"
    DWELLING = "DWELLING"


@dataclass
class TargetView:
    id: Any
    x: float
    y: float
    is_fresh: bool = True
    in_attack_box: bool = False
    bbox: Any = None
    dist: float = -1.0


def _norm_target(t: Any) -> Optional[TargetView]:
    if isinstance(t, TargetView):
        return t
    if isinstance(t, dict):
        x = t.get("x", t.get("cx", t.get("center", [0, 0])[0] if t.get("center") else None))
        y = t.get("y", t.get("cy", t.get("center", [0, 0])[1] if t.get("center") else None))
        dv = t.get("dist", t.get("distance", -1.0))
        return TargetView(id=t.get("id", t.get("tid")), x=float(x), y=float(y),
                          is_fresh=bool(t.get("is_fresh", t.get("fresh", True))),
                          in_attack_box=bool(t.get("in_attack_box", False)),
                          bbox=t.get("bbox"),
                          dist=float(dv) if dv is not None else -1.0)
    if hasattr(t, "x") and hasattr(t, "y"):
        dv = getattr(t, "dist", -1.0)
        return TargetView(id=getattr(t, "id", None), x=float(t.x), y=float(t.y),
                          is_fresh=bool(getattr(t, "is_fresh", getattr(t, "fresh", True))),
                          in_attack_box=bool(getattr(t, "in_attack_box", False)),
                          bbox=getattr(t, "bbox", None),
                          dist=float(dv) if dv is not None else -1.0)
    if hasattr(t, "cx") and hasattr(t, "cy"):
        dv = getattr(t, "dist", -1.0)
        return TargetView(id=getattr(t, "id", None), x=float(t.cx), y=float(t.cy),
                          is_fresh=bool(getattr(t, "is_fresh", getattr(t, "fresh", True))),
                          in_attack_box=bool(getattr(t, "in_attack_box", False)),
                          bbox=getattr(t, "bbox", None),
                          dist=float(dv) if dv is not None else -1.0)
    if isinstance(t, (tuple, list)) and len(t) >= 2:
        return TargetView(id=t[2] if len(t) > 2 else None, x=float(t[0]), y=float(t[1]))
    return None


class EdgeFailureTracker:
    """Per-action-edge consecutive failures and runtime penalty (+50s per failure by default)."""

    def __init__(self, penalty_per_failure: float = 50.0):
        self.penalty_per_failure = float(penalty_per_failure)
        self.failures: dict[tuple, int] = {}
        self.penalties: dict[tuple, float] = {}

    @staticmethod
    def key(edge: Any) -> tuple:
        return (int(getattr(edge, "from_id", -1)), int(getattr(edge, "to_id", -1)),
                str(getattr(edge, "action", "")), getattr(edge, "ladder_id", None))

    def record_failure(self, edge: Any) -> int:
        k = self.key(edge)
        n = self.failures.get(k, 0) + 1
        self.failures[k] = n
        self.penalties[k] = self.penalties.get(k, 0.0) + self.penalty_per_failure
        return n

    def consecutive(self, edge: Any) -> int:
        return int(self.failures.get(self.key(edge), 0))

    def penalty(self, edge: Any) -> float:
        return float(self.penalties.get(self.key(edge), 0.0))

    def clear(self, edge: Any) -> None:
        k = self.key(edge)
        self.failures.pop(k, None)
        self.penalties.pop(k, None)

    def edge_penalty_fn(self, edge: Any) -> float:
        return self.penalty(edge)

    def snapshot(self) -> dict:
        return {"failures": {str(k): v for k, v in self.failures.items()},
                "penalties": {str(k): v for k, v in self.penalties.items()}}


class MotionController:
    """Closed-loop keyboard motion primitives using the existing HID CharacterActions."""

    def __init__(self, actions: Any, cfg: dict | None = None,
                 clock: Callable[[], float] = time.monotonic,
                 sleeper: Callable[[float], None] = time.sleep,
                 physics: Any = None):
        self.actions = actions
        self.cfg = cfg or {}
        self._clock = clock
        self._sleep_fn = sleeper
        phys = physics or self.cfg.get("physics")
        if phys is None:
            try:
                from navigation.physics import PhysicsProfile
                phys = PhysicsProfile()
            except Exception:  # noqa: BLE001
                phys = None
        self.physics = phys
        self.obs_lag_sec = float(getattr(phys, "obs_lag_sec", 0.115))
        self.priority_interrupt_checker: Optional[Callable[[], bool]] = None
        self.last_walk_priority_interrupted = False
        self.last_direction: Optional[str] = None
        self.last_error = ""
        self.last_jump_sent: Optional[bool] = None
        self.logs: list[str] = []
        # down_jump timings (doc defaults; overridable, fallback from physics profile)
        phys_hold = float(getattr(self.physics, "down_jump_hold_ms", 30.0) or 30.0)
        phys_press = float(getattr(self.physics, "down_jump_press_ms", 60.0) or 60.0)
        self.dj_pre_neutral_ms = float(self.cfg.get("down_jump_pre_neutral_ms", 50))
        self.dj_down_prep_ms = float(self.cfg.get("down_jump_down_prep_ms", phys_hold))
        self.dj_jump_hold_ms = float(self.cfg.get("down_jump_jump_hold_ms", phys_press))
        self.dj_retry_hold_ms = float(self.cfg.get("down_jump_retry_jump_hold_ms", 100))
        self.dj_post_down_hold_ms = float(self.cfg.get("down_jump_post_down_hold_ms", 200))
        self.dj_post_neutral_ms = float(self.cfg.get("down_jump_post_neutral_ms", 100))
        self.dj_wait_land_ms = float(self.cfg.get("down_jump_wait_land_ms", 450))
        self.dj_retry_enabled = bool(self.cfg.get("down_jump_retry_enabled", True))
        # ---- closed-loop walk / rope params (ported from the accurate msbot build) ----
        self.walk_brake_px = float(self.cfg.get("walk_brake_px", 48.0))
        self.walk_brake_sec = float(self.cfg.get("walk_brake_sec", 0.12))
        self.walk_brake_speed = float(self.cfg.get("walk_brake_speed", 20.0))
        self.walk_stop_margin = float(self.cfg.get("walk_stop_margin", 7.0))
        self.align_pulse_min_ms = float(self.cfg.get("align_pulse_min_ms", 12.0))
        self.align_pulse_max_ms = float(self.cfg.get("align_pulse_max_ms", 260.0))
        self.walk_settle_sec = float(self.cfg.get("walk_settle_sec", 0.15))
        self.push_accel = float(self.cfg.get("push_accel", 1500.0))
        self.drag_accel = float(self.cfg.get("drag_accel", 900.0))
        self.rope_up_delay_sec = float(self.cfg.get("rope_up_delay_sec", 0.09))
        self.rope_lockout_sec = float(self.cfg.get("rope_lockout_sec", 0.15))
        self.rope_air_tap_px = float(self.cfg.get("rope_air_tap_px", 7.0))
        self.rope_air_tap_interval = float(self.cfg.get("rope_air_tap_interval", 0.14))
        self.rope_jump_tries = int(self.cfg.get("rope_jump_tries", 3))
        self.last_walk_brake_ms = 0.0
        self.last_walk_pulse_ms = 0.0
        # 只有"已确认上绳"才置 True：视觉侧据此才允许绳 X 锚定与绳位校准，
        # 避免把"走到绳边的地面 X"当成绳坐标写回去。
        self.rope_attached = False

    # ---- low level ----
    def _now(self) -> float:
        return float(self._clock())

    def _sleep(self, dt: float) -> None:
        if dt > 0:
            self._sleep_fn(dt)

    def _key(self, name: str, default: str) -> str:
        keys = getattr(self.actions, "keys", None) or {}
        return str(keys.get(name, default))

    def _tap(self, action_name: str, default_key: str, ms: float):
        try:
            return self.actions.tap_key(self._key(action_name, default_key), ms / 1000.0)
        except Exception as exc:  # noqa: BLE001
            self.last_error = repr(exc)
            return False

    def _down(self, action_name: str, default_key: str) -> None:
        self.actions.key_down(self._key(action_name, default_key), False)

    def _up(self, action_name: str, default_key: str) -> None:
        self.actions.key_up(self._key(action_name, default_key), False)

    def _move(self, direction: Optional[str]) -> None:
        try:
            self.actions.move_dir(direction)
        except Exception as exc:  # noqa: BLE001
            self.last_error = repr(exc)
        if direction is not None:
            self.last_direction = direction

    def stop(self) -> None:
        try:
            self.actions.move_dir(None, bypass=True)
        except TypeError:
            try:
                self.actions.move_dir(None)
            except Exception:  # noqa: BLE001
                pass
        except Exception:  # noqa: BLE001
            pass

    def _interrupt(self) -> bool:
        checker = self.priority_interrupt_checker
        if checker is None:
            return False
        try:
            return bool(checker())
        except Exception:  # noqa: BLE001
            return False

    # ---- 4.1 walk_to_x ----
    def walk_to_x(self, target_x: float, get_player_pos: Callable[[], Optional[tuple]] = None,
                  tolerance: float = 18.0, timeout_sec: float = 3.5,
                  stop_event: Any = None, platform_bounds: Optional[tuple] = None,
                  safe_margin: float = 25.0, early_takeoff_x: Optional[float] = None,
                  speed_scale: float = 1.0,
                  preserve_direction_on_arrival: bool = False,
                  get_vx: Optional[Callable[[], Optional[float]]] = None) -> bool:
        self.last_walk_priority_interrupted = False
        started = self._now()
        initial_x = None
        prev_eff: Optional[float] = None
        brake_since: Optional[float] = None
        settle_until = 0.0
        self.last_walk_brake_ms = 0.0
        self.last_walk_pulse_ms = 0.0
        try:
            while True:
                if stop_event is not None and stop_event.is_set():
                    self.stop()
                    return False
                if self._interrupt():
                    self.stop()
                    self.last_walk_priority_interrupted = True
                    self.logs.append("priority_interrupt")
                    return False
                if self._now() - started > timeout_sec:
                    self.stop()
                    return False
                pos = get_player_pos() if get_player_pos is not None else None
                if pos is None:
                    self._sleep(0.015)
                    continue
                x = float(pos[0])
                if initial_x is None:
                    initial_x = x
                vx: Optional[float] = None
                if get_vx is not None:
                    try:
                        vx_raw = get_vx()
                        if vx_raw is not None:
                            vx = float(vx_raw)
                    except Exception:  # noqa: BLE001
                        vx = None
                # 观测延迟补偿：按下方向的瞬间速度已建立，但画面坐标仍是旧值，
                # 只有用 x + vx*obs_lag 才能提前松手，避免带惯性冲过目标点。
                x_eff = x + (vx or 0.0) * self.obs_lag_sec
                target = float(target_x)
                if platform_bounds is not None:
                    lo = float(platform_bounds[0]) + float(safe_margin)
                    hi = float(platform_bounds[1]) - float(safe_margin)
                    if lo <= hi:
                        target = min(max(target, lo), hi)
                    else:
                        target = (float(platform_bounds[0]) + float(platform_bounds[1])) * 0.5
                if early_takeoff_x is not None and initial_x is not None:
                    gate = float(early_takeoff_x)
                    crossed = (x_eff >= gate) if initial_x < gate else ((x_eff <= gate) if initial_x > gate else True)
                    if crossed:
                        if not preserve_direction_on_arrival:
                            self.stop()
                        return True
                dx = target - x_eff
                if abs(dx) <= float(tolerance):
                    if preserve_direction_on_arrival:
                        return True
                    self.stop()
                    return True
                direction = "right" if dx > 0 else "left"
                # 到位判定不能比调用方给的容差更松，否则每次都会系统性少走
                # 最长 walk_stop_margin 的距离（起跳点因此整体偏短）。
                arrive_tol = min(self.walk_stop_margin, max(2.0, float(tolerance)))
                crossed_target = (prev_eff is not None
                                  and (prev_eff - target) * (x_eff - target) <= 0.0)
                prev_eff = x_eff
                if preserve_direction_on_arrival:
                    # 助跑起跳：必须保持方向键到越过起跳线，不能松手刹车。
                    if abs(dx) <= arrive_tol or crossed_target:
                        return True
                    self._move(direction)
                    self._sleep(0.015)
                    continue
                if speed_scale < 0.9:
                    # duty-cycle micro adjust (legacy callers, e.g. slow approach)
                    self._move(direction)
                    self._sleep(0.03)
                    self._move(None)
                    self._sleep(0.045)
                    continue
                if crossed_target and abs(dx) <= self.walk_brake_px:
                    # 上一帧还在目标一侧、这一帧已越过：位置量化跳变导致的夹逼，
                    # 直接视为到位，不再反向修正（否则会在目标点两侧来回抖）。
                    self.stop()
                    return True
                if abs(dx) > self.walk_brake_px:
                    brake_since = None
                    self._move(direction)
                    self._sleep(0.015)
                    continue
                # ---- 近目标：先松手刹停，再按模型反解的单次脉冲逼近 ----
                if brake_since is None:
                    self._move(None)
                    brake_since = self._now()
                brake_elapsed = self._now() - brake_since
                self.last_walk_brake_ms = brake_elapsed * 1000.0
                velocity_ok = (vx is None) or abs(vx) <= self.walk_brake_speed
                if brake_elapsed < self.walk_brake_sec or not velocity_ok:
                    if brake_elapsed > self.walk_brake_sec + 0.45:
                        # 速度观测迟迟不收敛时不能无限等，超时后照常微调。
                        brake_since = self._now() - self.walk_brake_sec
                    else:
                        self._sleep(0.015)
                        continue
                now = self._now()
                if now < settle_until:
                    self._sleep(0.01)
                    continue
                if abs(dx) <= arrive_tol:
                    self.stop()
                    return True
                pulse_ms = self._align_pulse_ms(abs(dx))
                self.last_walk_pulse_ms = pulse_ms
                self._tap(direction, direction, pulse_ms)
                # 松键后角色还会滑行一小段，留出物理刹停与小地图采样时间，
                # 否则下一次脉冲会读到旧坐标而叠加，出现来回过冲。
                settle_until = self._now() + pulse_ms / 1000.0 + self.walk_settle_sec
                brake_since = None
                self._sleep(0.01)
        except Exception as exc:  # noqa: BLE001
            self.last_error = repr(exc)
            self.stop()
            return False

    def _align_pulse_ms(self, distance_px: float) -> float:
        """按"按键加速 + 松键滑行"模型反推一次按键时长（毫秒）。

        匀速假设会把 30~45px 的对齐距离算成一脚长跑，实际带惯性必然过冲；
        这里二分求解 travel(t) = 目标距离，得到一次按键即可自然刹停的时长。
        """
        distance = max(0.0, float(distance_px) - self.walk_stop_margin)
        if distance <= 0.0:
            return self.align_pulse_min_ms
        vmax = max(1.0, float(getattr(self.physics, "walk_speed", 125.0) or 125.0))
        accel = max(1.0, self.push_accel)
        drag = max(1.0, self.drag_accel)
        cap = vmax / accel

        def travel(held: float) -> float:
            if held <= cap:
                release_v = accel * held
                powered = 0.5 * accel * held * held
            else:
                release_v = vmax
                powered = 0.5 * accel * cap * cap + vmax * (held - cap)
            return powered + release_v * release_v / (2.0 * drag)

        lo, hi = 0.0, max(0.08, distance / vmax + 0.6)
        for _ in range(28):
            mid = (lo + hi) * 0.5
            if travel(mid) < distance:
                lo = mid
            else:
                hi = mid
        return max(self.align_pulse_min_ms, min(self.align_pulse_max_ms, hi * 1000.0))

    # ---- 4.2 jump_step ----
    def jump_jump_step(self, direction: str, delay_ms: float = 120.0, jitter_ms: float = 0.0,
                       hold_ms: float = 80.0, cycle_ms: float = 260.0,
                       cycle_jitter_ms: float = 0.0, stop_event: Any = None) -> bool:
        """无怪赶路二段跳：同一时序，第二拍松开再按跳跃键（固定 30ms 去抖）。"""
        try:
            if direction not in ("left", "right"):
                return False
            if stop_event is not None and stop_event.is_set():
                self.stop()
                return False
            jitter_scale = 1.0
            if jitter_ms:
                jitter_scale = 0.5 + 0.5 * abs((self._clock() * 997.0) % 2.0 - 1.0)
            delay_actual = max(0.0, float(delay_ms) + float(jitter_ms) * (jitter_scale - 0.5) * 2.0)
            cyc_actual = max(0.0, float(cycle_ms) + float(cycle_jitter_ms) * (jitter_scale - 0.5) * 2.0)
            self._move(direction)
            if self._interrupt():
                self.stop()
                self.last_walk_priority_interrupted = True
                return False
            self._down("jump", "alt")
            self._sleep(delay_actual / 1000.0)
            self._up("jump", "alt")
            self._sleep(0.03)  # 固定 30ms 松键去抖
            self._down("jump", "alt")
            self._sleep(max(0.0, float(hold_ms)) / 1000.0)
            self._up("jump", "alt")
            elapsed = delay_actual + 30.0 + float(hold_ms)
            remain = max(0.0, cyc_actual - elapsed)
            air_s = float(getattr(self.physics, "air_time_flat", lambda: 0.555)())
            total_hold = max(remain, air_s * 1000.0 + 60.0)
            self._sleep(total_hold / 1000.0)
            self.stop()
            return True
        except Exception:  # noqa: BLE001
            self.stop()
            return False

    def jump_step(self, direction: Optional[str] = None, stationary: bool = False,
                  hold_jump_ms: float = 100.0, air_direction_tap_ms: float = 40.0,
                  land_wait_ms: Optional[float] = None, stop_event: Any = None,
                  keep_direction: bool = False) -> bool:
        try:
            if stop_event is not None and stop_event.is_set():
                self.stop()
                return False
            if land_wait_ms is None:
                air_s = float(getattr(self.physics, "air_time_flat", lambda: 0.555)())
                land_wait_ms = max(0.0, air_s * 1000.0 + 80.0)
            if stationary:
                self._down("jump", "alt")
                self._sleep(0.06)
                if direction in ("left", "right"):
                    self._tap(direction, direction, air_direction_tap_ms)
                self._up("jump", "alt")
                self._sleep(land_wait_ms / 1000.0)
                if not keep_direction:
                    self.stop()
                return True
            if direction not in ("left", "right"):
                return False
            self._move(direction)
            if self._interrupt():
                self.stop()
                self.last_walk_priority_interrupted = True
                return False
            # Keep holding the run direction through the whole air time while tapping jump.
            self.last_jump_sent = bool(self._tap("jump", "alt", hold_jump_ms))
            self._sleep(land_wait_ms / 1000.0)
            if not keep_direction:
                self.stop()
            return True
        except Exception as exc:  # noqa: BLE001
            self.last_error = repr(exc)
            self.stop()
            return False

    # ---- 4.3 down_jump ----
    def down_jump(self, get_raw_pos: Optional[Callable[[], Optional[tuple]]] = None,
                  wait_land_sec: Optional[float] = None,
                  stop_event: Any = None) -> bool:
        down_key = self._key("down", "down")
        jump_key = self._key("jump", "alt")
        try:
            if stop_event is not None and stop_event.is_set():
                return False
            base_y = None
            if get_raw_pos is not None:
                p = get_raw_pos()
                if p is not None:
                    base_y = float(p[1])
            self._sleep(self.dj_pre_neutral_ms / 1000.0)
            dropped = False
            if hasattr(self.actions, "down_jump"):
                # 原子组合键：down + jump 一次 send_input 发出，独立按下/保持时长
                self.actions.down_jump(press_ms=self.dj_jump_hold_ms,
                                       hold_ms=self.dj_down_prep_ms)
                if base_y is not None and get_raw_pos is not None:
                    p2 = get_raw_pos()
                    if p2 is not None:
                        dropped = (float(p2[1]) - base_y) > 3.0
                if not dropped and self.dj_retry_enabled:
                    self._sleep(self.dj_down_prep_ms / 1000.0)
                    self.actions.down_jump(press_ms=self.dj_retry_hold_ms,
                                           hold_ms=self.dj_down_prep_ms)
            else:
                self.actions.key_down(down_key, False)
                self._sleep(self.dj_down_prep_ms / 1000.0)
                self.actions.key_down(jump_key, False)
                self._sleep(self.dj_jump_hold_ms / 1000.0)
                self.actions.key_up(jump_key, False)
                if base_y is not None and get_raw_pos is not None:
                    p2 = get_raw_pos()
                    if p2 is not None:
                        dropped = (float(p2[1]) - base_y) > 3.0
                if not dropped and self.dj_retry_enabled:
                    self._sleep(self.dj_down_prep_ms / 1000.0)
                    self.actions.key_down(jump_key, False)
                    self._sleep(self.dj_retry_hold_ms / 1000.0)
                    self.actions.key_up(jump_key, False)
                self._sleep(self.dj_post_down_hold_ms / 1000.0)
                self.actions.key_up(down_key, False)
            self._sleep(self.dj_post_neutral_ms / 1000.0)
            wait_ms = (float(wait_land_sec) * 1000.0) if wait_land_sec is not None else self.dj_wait_land_ms
            self._sleep(wait_ms / 1000.0)
            return True
        except Exception as exc:  # noqa: BLE001
            self.last_error = repr(exc)
            return False
        finally:
            try:
                self.actions.key_up(jump_key, False)
                self.actions.key_up(down_key, False)
            except Exception:  # noqa: BLE001
                pass

    # ---- 4.4 climb_ladder ----
    def climb_ladder(self, rope: Any, direction: str = "up",
                     get_player_pos: Optional[Callable[[], Optional[tuple]]] = None,
                     get_is_climbing: Optional[Callable[[], bool]] = None,
                     stop_event: Any = None, platform_bounds: Optional[tuple] = None,
                     tolerance: float = 3.0, climb_timeout_sec: Optional[float] = None,
                     no_progress_sec: float = 1.2, required_progress: float = 6.0,
                     attach_timeout_sec: float = 0.8,
                     get_vx: Optional[Callable[[], Optional[float]]] = None,
                     get_minimap_step: Optional[Callable[[], Optional[float]]] = None) -> bool:
        """抓绳/爬梯：刹停对齐 → (直爬吸附 | 起跳抓取) → 定向位移确认 → 爬升 → 顶端移出。

        容差随小地图量化步长自适应；吸附必须同时满足"几何命中 + 定向 Y 位移"，
        只按 UP 不算上绳——否则会误判进度，最终在绳顶掉下来。
        """
        rx = float(getattr(rope, "x", rope["x"] if isinstance(rope, dict) else 0.0))
        y1 = float(getattr(rope, "y1", rope["y1"] if isinstance(rope, dict) else 0.0))
        y2 = float(getattr(rope, "y2", rope["y2"] if isinstance(rope, dict) else 0.0))
        lo, hi = (y1, y2) if y1 <= y2 else (y2, y1)     # lo=绳顶, hi=绳底
        length = hi - lo
        step: Optional[float] = None
        if get_minimap_step is not None:
            try:
                s = float(get_minimap_step() or 0.0)
                step = s if s > 0.0 else None
            except Exception:  # noqa: BLE001
                step = None
        # 小地图量化决定可达精度：容差至少一个采样格，否则量化跳变会让对齐
        # 永远差一点点，从而不断重规划。
        eff_tol = max(float(tolerance), step if step is not None else 0.0)
        need_progress = max(float(required_progress),
                            (1.25 * step) if step is not None else 12.0)
        overshoot_px = (2.0 * step) if step is not None else 18.0
        if climb_timeout_sec is None:
            climb_timeout_sec = max(2.0, length / 60.0 + 1.5)
        key_name = "up" if direction == "up" else "down"
        key = self._key(key_name, key_name)
        self.rope_attached = False
        try:
            p0 = get_player_pos() if get_player_pos is not None else None
            feet_y = float(p0[1]) if p0 is not None else None
            # 绳底明显高于脚底 → 走不过去，必须原地起跳抓绳
            need_jump = (direction == "up" and feet_y is not None and hi < feet_y - 18.0)
            align_timeout = 2.5
            if p0 is not None:
                walk_v = float(getattr(self.physics, "walk_speed", 125.0) or 125.0)
                align_timeout = max(2.5, abs(rx - float(p0[0])) / max(1.0, walk_v) * 1.8 + 1.0)
            grab_tol = eff_tol if not need_jump else max(eff_tol, 14.0)
            aligned = self.walk_to_x(rx, get_player_pos=get_player_pos, tolerance=grab_tol,
                                     timeout_sec=align_timeout, stop_event=stop_event,
                                     platform_bounds=platform_bounds, get_vx=get_vx)
            if not aligned:
                return False
            # 对齐后先干净松键，残留方向惯性会把吸附判定带偏
            self.stop()
            if need_jump:
                if not self._jump_grab_rope(rx=rx, rope_bottom=hi, need_progress=need_progress,
                                            get_player_pos=get_player_pos,
                                            get_is_climbing=get_is_climbing,
                                            stop_event=stop_event,
                                            deadline_sec=max(1.6, attach_timeout_sec)):
                    return False
            else:
                if not self._walk_grab_confirm(rx=rx, key=key, need_progress=need_progress,
                                               get_player_pos=get_player_pos,
                                               get_is_climbing=get_is_climbing,
                                               stop_event=stop_event,
                                               deadline_sec=max(attach_timeout_sec, 1.2),
                                               overshoot_px=overshoot_px):
                    return False
            self.rope_attached = True
            # ---- 已确认上绳：保持方向键爬升/下降，并做掉绳与超时保护 ----
            started = self._now()
            progress_accum = 0.0
            watch_y = None
            released_horizontal = False
            while True:
                if stop_event is not None and stop_event.is_set():
                    return False
                if self._interrupt():
                    self.last_walk_priority_interrupted = True
                    return False
                now = self._now()
                if now - started > climb_timeout_sec:
                    return False
                pos = get_player_pos() if get_player_pos is not None else None
                if pos is not None:
                    py = float(pos[1])
                    if watch_y is not None:
                        v = (watch_y - py) if direction == "up" else (py - watch_y)
                        if v > 0:
                            progress_accum += v
                    watch_y = py
                    if not released_horizontal:
                        self._move(None)
                        released_horizontal = True
                    end_y = lo if direction == "up" else hi
                    reached = (py <= end_y + eff_tol * 2.0) if direction == "up" else (py >= end_y - eff_tol * 2.0)
                    if reached and (now - started) > 0.25:
                        # 顶端不能继续干按 ↑：必须跳到平台里侧，否则停在绳口
                        if direction == "up":
                            return self._adaptive_top_exit()
                        return True
                if (watch_y is not None and (now - started) > max(1.2, no_progress_sec)
                        and progress_accum < need_progress):
                    # 上绳后没有任何定向位移 → 实际掉绳/没抓住，交给上层重规划
                    return False
                self._sleep(0.015)
        except Exception as exc:  # noqa: BLE001
            self.last_error = repr(exc)
            return False
        finally:
            self.rope_attached = False
            for k in (self._key("up", "up"), self._key("down", "down")):
                try:
                    self.actions.key_up(k, False)
                except Exception:  # noqa: BLE001
                    pass
            self.stop()

    def _walk_grab_confirm(self, rx: float, key: str, need_progress: float,
                           get_player_pos: Optional[Callable[[], Optional[tuple]]],
                           get_is_climbing: Optional[Callable[[], bool]],
                           stop_event: Any, deadline_sec: float,
                           overshoot_px: float) -> bool:
        """贴绳按 ↑ 并确认真正开始攀爬（几何命中 + 定向 Y 位移连续两帧）。"""
        self.actions.key_down(key, False)
        origin_y: Optional[float] = None
        hits = 0
        deadline = self._now() + float(deadline_sec)
        while self._now() < deadline:
            if stop_event is not None and stop_event.is_set():
                return False
            if self._interrupt():
                self.last_walk_priority_interrupted = True
                return False
            pos = get_player_pos() if get_player_pos is not None else None
            if pos is None:
                self._sleep(0.02)
                continue
            px, py = float(pos[0]), float(pos[1])
            if origin_y is None:
                origin_y = py
            geometric = True
            if get_is_climbing is not None:
                try:
                    geometric = bool(get_is_climbing())
                except Exception:  # noqa: BLE001
                    geometric = True
            progress = origin_y - py
            if geometric and progress >= float(need_progress):
                hits += 1
            else:
                hits = 0
            if hits >= 2:
                return True
            if progress < 1.0 and abs(px - rx) > float(overshoot_px):
                # 已经走过绳位却没被吸附：继续走只会越离越远，改上层跳抓
                return False
            self._sleep(0.03)
        return False

    def _jump_grab_rope(self, rx: float, rope_bottom: float, need_progress: float,
                        get_player_pos: Optional[Callable[[], Optional[tuple]]],
                        get_is_climbing: Optional[Callable[[], bool]],
                        stop_event: Any, deadline_sec: float) -> bool:
        """原地起跳抓绳：先只跳，离地后再产生新的 ↑ key_down；带空中修正与重试。"""
        tries = max(1, int(self.rope_jump_tries))
        jump_ms = float(self.cfg.get("rope_jump_hold_ms", 80.0))
        for _ in range(tries):
            if stop_event is not None and stop_event.is_set():
                return False
            if self._interrupt():
                self.last_walk_priority_interrupted = True
                return False
            self.stop()
            self._tap("jump", "alt", jump_ms)
            t_jump = self._now()
            origin_y: Optional[float] = None
            next_air_tap = t_jump + self.rope_lockout_sec
            while self._now() - t_jump < float(deadline_sec):
                if stop_event is not None and stop_event.is_set():
                    return False
                if self._interrupt():
                    self.last_walk_priority_interrupted = True
                    return False
                now = self._now()
                elapsed = now - t_jump
                pos = get_player_pos() if get_player_pos is not None else None
                if pos is not None:
                    px, py = float(pos[0]), float(pos[1])
                    if origin_y is None:
                        origin_y = py
                    rise = origin_y - py
                    geometric = True
                    if get_is_climbing is not None:
                        try:
                            geometric = bool(get_is_climbing())
                        except Exception:  # noqa: BLE001
                            geometric = True
                    if (elapsed < 0.34 and now >= next_air_tap
                            and abs(rx - px) > self.rope_air_tap_px):
                        side = "right" if rx > px else "left"
                        self._tap(side, side, 45.0)
                        next_air_tap = now + self.rope_air_tap_interval
                    if elapsed >= self.rope_lockout_sec and geometric:
                        if rise >= float(need_progress) or py <= float(rope_bottom) + 10.0:
                            self._down("up", "up")
                            return True
                if elapsed >= self.rope_up_delay_sec:
                    self._down("up", "up")
                self._sleep(0.02)
            self._up("up", "up")
        return False

    def _adaptive_top_exit(self) -> bool:
        """Top-of-rope exit: release UP, tap toward rope direction plus jump to land on the surface."""
        try:
            up_key = self._key("up", "up")
            try:
                self.actions.key_up(up_key, False)
            except Exception:  # noqa: BLE001
                pass
            direction = self.last_direction or "right"
            self._down("jump", "alt")
            self._sleep(0.07)
            self._tap(direction, direction, 45.0)
            self._up("jump", "alt")
            self._sleep(0.20)
            return True
        except Exception as exc:  # noqa: BLE001
            self.last_error = repr(exc)
            return False

    def escape_step(self, direction: Optional[str], duration_sec: float = 0.4,
                    jump: bool = True, stop_event: Any = None) -> bool:
        """Unstuck level-1 micro escape: reverse walk for a short duration, optionally jump."""
        try:
            direction = direction or ("left" if self.last_direction == "right" else "right")
            self._move(direction)
            self._sleep(max(0.0, float(duration_sec)))
            if jump:
                self._tap("jump", "alt", 80.0)
            self.stop()
            return True
        except Exception as exc:  # noqa: BLE001
            self.last_error = repr(exc)
            self.stop()
            return False


class CombatFSM:
    """Hierarchical combat / patrol decision machine (doc 05)."""

    def __init__(self, motion: MotionController, graph: Any, cfg: dict | None = None,
                 get_targets: Optional[Callable[[], list]] = None,
                 get_player_pos: Optional[Callable[[], Optional[tuple]]] = None,
                 locate_platform: Optional[Callable[[tuple], Optional[int]]] = None,
                 attack_fn: Optional[Callable[[TargetView], Any]] = None,
                 get_loot_targets: Optional[Callable[[], list]] = None,
                 get_raw_pos: Optional[Callable[[], Optional[tuple]]] = None,
                 get_player_vx: Optional[Callable[[], Optional[float]]] = None,
                 get_front_decision: Optional[Callable[[], str]] = None,
                 clock: Callable[[], float] = time.monotonic,
                 sleeper: Callable[[float], None] = time.sleep,
                 log_fn: Optional[Callable[[str], None]] = None,
                 calibrator: Any = None):
        self.motion = motion
        self.graph = graph
        self.cfg = cfg or {}
        self.log_fn = log_fn
        self.calibrator = calibrator
        self.diag_logs: list[str] = []
        self._diag_takeoff: Optional[dict] = None
        self.last_jump_sent: Optional[bool] = None
        self.get_targets = get_targets or (lambda: [])
        self.get_player_pos = get_player_pos
        self.get_player_vx = get_player_vx
        self.locate_platform = locate_platform
        self.attack_fn = attack_fn
        self.get_loot_targets = get_loot_targets or (lambda: [])
        self.get_raw_pos = get_raw_pos
        self.get_front_decision = get_front_decision
        self.physics = self.cfg.get("physics") or getattr(motion, "physics", None)
        self._clock = clock
        self._sleep = sleeper
        self.enabled = bool(self.cfg.get("enabled", True))
        self.patrol_enabled = bool(self.cfg.get("patrol_enabled", True))
        self.attack_only = bool(self.cfg.get("attack_only", False))
        self.attack_enabled = bool(self.cfg.get("attack_enabled", True))
        self.loot_enabled = bool(self.cfg.get("loot_enabled", False))
        self.patrol_route = [int(v) for v in (self.cfg.get("patrol_route") or [])]
        self.patrol_layers = []
        if not self.patrol_route and graph is not None:
            try:
                layered = build_layered_patrol_plan(graph)
                self.patrol_route = list(layered.get("route") or [])
                self.patrol_layers = list(layered.get("layers") or [])
            except Exception:  # noqa: BLE001
                self.patrol_route = []
        self.dwell_sec = float(self.cfg.get("dwell_sec", 4.0))
        self.position_tolerance = float(self.cfg.get("position_tolerance", 30.0))
        self.safe_margin = float(self.cfg.get("safe_margin", 25.0))
        # 起跳崖边安全余量（可运行时调整，20px 往下试）
        self.cliff_margin = float(self.cfg.get("cliff_margin", self.safe_margin))
        self.approach_tolerance = float(self.cfg.get("approach_tolerance", 80.0))
        self.allow_run_jump = bool(self.cfg.get("enable_run_jump_grab", False))
        self.edge_failure_stuck_threshold = int(self.cfg.get("edge_failure_stuck_threshold", 2))
        self.stuck_timeout_sec = float(self.cfg.get("stuck_timeout_sec", 3.5))
        self.stuck_move_px = float(self.cfg.get("stuck_move_px", 12.0))
        self.unstuck_escape_sec = float(self.cfg.get("unstuck_escape_sec", 0.4))
        self.edge_failures = EdgeFailureTracker(float(self.cfg.get("edge_penalty_sec", 50.0)))

        self.state = BotState.IDLE
        self.patrol_phase = PatrolPhase.OBSERVE
        self.patrol_index = 0
        self.target_platform_id: Optional[int] = None
        self.current_platform_id: Optional[int] = None
        self.pending_edge: Any = None
        self.dwell_until = 0.0
        self.loot_target: Optional[TargetView] = None
        self.last_action = ""
        self.last_recovery = ""
        self.last_error = ""
        self.last_attack_target_id: Any = None
        self.attack_calls = 0
        # stuck monitoring
        self._stuck_anchor: Optional[tuple] = None
        self._stuck_since = 0.0
        self._unstuck_level = 0
        self._unstuck_reason = ""
        self._unstuck_base: Optional[tuple] = None
        self._unstuck_started = 0.0
        self._unstuck_level1_done = False
        self._unstuck_level2_done = False
        self._unstuck_cooldown_until = 0.0
        if self.motion is not None:
            self.motion.priority_interrupt_checker = self.priority_interrupt_checker

    # ---- helpers ----
    def _now(self) -> float:
        return float(self._clock())

    def _diag(self, msg: str) -> None:
        line = "[NAV] " + str(msg)
        self.diag_logs.append(line)
        if len(self.diag_logs) > 200:
            del self.diag_logs[:len(self.diag_logs) - 200]
        fn = self.log_fn
        if fn is not None:
            try:
                fn(line)
            except Exception:  # noqa: BLE001
                pass

    def _hid_brief(self) -> str:
        acts = getattr(self.motion, "actions", None)
        try:
            if acts is not None and hasattr(acts, "hid_stats"):
                st = acts.hid_stats() or {}
                return ("key_last=%.2fms key_max=%.2fms gap_max=%.2fms errors=%s dropped=%s" % (
                    float(st.get("key_ms_last", 0.0)), float(st.get("key_ms_max", 0.0)),
                    float(st.get("event_gap_ms_max", 0.0)), st.get("errors", 0),
                    st.get("dropped_writes", 0)))
        except Exception:  # noqa: BLE001
            pass
        return "n/a"

    def _held_list(self) -> list:
        acts = getattr(self.motion, "actions", None)
        try:
            if acts is not None and hasattr(acts, "held_keys"):
                return list(acts.held_keys())
        except Exception:  # noqa: BLE001
            pass
        return []

    def set_cliff_margin(self, px: float) -> float:
        self.cliff_margin = max(0.0, float(px))
        self.cfg["cliff_margin"] = self.cliff_margin
        self._diag("[CFG] cliff_margin=%.1f" % self.cliff_margin)
        return self.cliff_margin

    def _targets(self) -> list[TargetView]:
        out = []
        for t in (self.get_targets() or []):
            tv = _norm_target(t)
            if tv is not None:
                out.append(tv)
        return out

    def _fresh_attack_target(self) -> Optional[TargetView]:
        pos = self.get_player_pos() if self.get_player_pos is not None else None
        px = float(pos[0]) if pos is not None else None
        cands = [t for t in self._targets() if t.is_fresh and t.in_attack_box]
        if not cands:
            return None
        if px is not None:
            py = float(pos[1]) if (pos is not None and len(pos) > 1) else None

            def _sort_key(t):
                if t.dist is not None and float(t.dist) >= 0.0:
                    return (float(t.dist), abs(t.x - px))
                if py is not None:
                    return (((float(t.x) - px) ** 2 + (float(t.y) - py) ** 2) ** 0.5, abs(t.x - px))
                return (abs(t.x - px), 0.0)

            cands.sort(key=_sort_key)
        return cands[0]

    def priority_interrupt_checker(self) -> bool:
        if not self.attack_enabled:
            return False
        return self._fresh_attack_target() is not None

    def _player_pos(self) -> Optional[tuple]:
        if self.get_player_pos is None:
            return None
        try:
            p = self.get_player_pos()
            if p is None:
                return None
            return (float(p[0]), float(p[1]))
        except Exception:  # noqa: BLE001
            return None

    def _front_decision(self) -> str:
        if self.get_front_decision is None:
            return "patrol_jump_attack"
        try:
            return str(self.get_front_decision() or "patrol_jump_attack")
        except Exception:  # noqa: BLE001
            return "patrol_jump_attack"

    def _front_jump_jump_active(self) -> bool:
        ft = self.cfg.get("front_target") or {}
        if not ft.get("enabled", False) or not ft.get("jump_jump_enabled", False):
            return False
        return self._front_decision() in ("jump_jump", "early_turn_jump_jump")

    def _player_vx(self) -> Optional[float]:
        if self.get_player_vx is None:
            return None
        try:
            v = self.get_player_vx()
            return None if v is None else float(v)
        except Exception:  # noqa: BLE001
            return None

    def _current_platform(self, pos: Optional[tuple] = None) -> Optional[int]:
        pos = pos if pos is not None else self._player_pos()
        if pos is None or self.locate_platform is None:
            return None
        try:
            pid = self.locate_platform(pos)
            return int(pid) if pid is not None else None
        except Exception:  # noqa: BLE001
            return None

    def _platform_bounds(self, pid: Optional[int]) -> Optional[tuple]:
        if pid is None or self.graph is None:
            return None
        try:
            node = self.graph.node(int(pid))
            if node is None:
                return None
            return (float(node.x_min), float(node.x_max))
        except Exception:  # noqa: BLE001
            return None

    def _node(self, pid: int):
        try:
            return self.graph.node(int(pid))
        except Exception:  # noqa: BLE001
            return None

    # ---- public entry ----
    def start(self) -> None:
        self.state = BotState.ATTACK_ONLY_WAIT if self.attack_only else BotState.PATROLLING
        self.patrol_phase = PatrolPhase.OBSERVE
        self.last_error = ""

    def stop(self) -> None:
        self.state = BotState.IDLE
        self.patrol_phase = PatrolPhase.OBSERVE
        if self.motion is not None:
            self.motion.stop()
        self._stuck_anchor = None

    def tick(self, now: Optional[float] = None) -> dict:
        now = self._now() if now is None else float(now)
        if not self.enabled or self.state == BotState.IDLE:
            return self.snapshot()
        pos = self._player_pos()
        target = self._fresh_attack_target() if self.attack_enabled else None
        if target is not None and self._front_decision() in ("jump_jump", "early_turn_jump_jump"):
            target = None  # 前方框无怪：跳过攻击，进入跳跳赶路
        if target is not None:
            self.state = BotState.ATTACKING
            self.last_action = "attack"
            self.last_attack_target_id = target.id
            self.attack_calls += 1
            if self.motion is not None:
                self.motion.stop()
            if self.attack_fn is not None:
                try:
                    self.attack_fn(target)
                except Exception as exc:  # noqa: BLE001
                    self.last_error = repr(exc)
            if pos is not None:
                self._stuck_anchor = pos
                self._stuck_since = now
            return self.snapshot()

        if self.attack_only:
            self.state = BotState.ATTACK_ONLY_WAIT
            self.last_action = "wait"
            if self.motion is not None:
                self.motion.stop()
            return self.snapshot()

        if self.state == BotState.ATTACKING:
            loots = self._loot_candidates() if self.loot_enabled else []
            if loots:
                self.loot_target = loots[0]
                self.state = BotState.LOOTING
                self.last_action = "loot_start"
                return self.snapshot()
            self.state = BotState.PATROLLING
            # 攻击打断站位/驻留时保留原阶段与驻留计时，避免反复攻击导致巡逻索引永不推进
            if self.patrol_phase not in (PatrolPhase.POSITIONING, PatrolPhase.DWELLING):
                self.patrol_phase = PatrolPhase.OBSERVE

        if self.state == BotState.LOOTING:
            return self._loot_tick(now, pos)

        if self.state == BotState.UNSTUCK:
            return self._unstuck_tick(now, pos)

        if not self.patrol_enabled:
            self.state = BotState.IDLE
            return self.snapshot()

        if self.state not in (BotState.PATROLLING, BotState.APPROACHING):
            self.state = BotState.PATROLLING
            self.patrol_phase = PatrolPhase.OBSERVE
        self.current_platform_id = self._current_platform(pos)

        # stagnation -> unstuck (驻留观察期间原地不动是预期行为，不判卡死)
        if pos is not None and self.patrol_phase != PatrolPhase.DWELLING:
            if self._stuck_anchor is None or (abs(pos[0] - self._stuck_anchor[0]) >= self.stuck_move_px
                                              or abs(pos[1] - self._stuck_anchor[1]) >= self.stuck_move_px):
                self._stuck_anchor = pos
                self._stuck_since = now
            elif now - self._stuck_since >= self.stuck_timeout_sec:
                if self.state in (BotState.PATROLLING, BotState.APPROACHING):
                    return self._enter_unstuck("stagnation", now, pos)

        # same-platform far target -> APPROACHING (when patrol disabled? doc 5.1: with patrol configured,
        # out-of-box targets are logged only and must not steal patrol keys)
        if not self.patrol_enabled and not self.patrol_route:
            return self._patrol_tick(now, pos)

        return self._patrol_tick(now, pos)

    # ---- loot ----
    def _loot_candidates(self) -> list[TargetView]:
        out = []
        for it in (self.get_loot_targets() or []):
            tv = _norm_target(it)
            if tv is not None and tv.is_fresh:
                out.append(tv)
        return out

    def _loot_tick(self, now: float, pos: Optional[tuple]) -> dict:
        if not self.loot_enabled:
            self.state = BotState.PATROLLING
            self.patrol_phase = PatrolPhase.OBSERVE
            return self.snapshot()
        loots = self._loot_candidates()
        if not loots:
            self.loot_target = None
            self.state = BotState.PATROLLING
            self.patrol_phase = PatrolPhase.OBSERVE
            self.last_action = "loot_done"
            return self.snapshot()
        target = loots[0]
        moved = self.motion.walk_to_x(target.x, get_player_pos=self.get_player_pos, tolerance=12.0,
                                      timeout_sec=1.5, platform_bounds=self._platform_bounds(self.current_platform_id),
                                      safe_margin=self.safe_margin)
        if self.motion.last_walk_priority_interrupted:
            self.state = BotState.PATROLLING
            self.patrol_phase = PatrolPhase.OBSERVE
            return self.snapshot()
        if moved:
            try:
                self.motion._tap("pickup", "z", 60.0)
            except Exception as exc:  # noqa: BLE001
                self.last_error = repr(exc)
        self.loot_target = None
        self.state = BotState.PATROLLING
        self.patrol_phase = PatrolPhase.OBSERVE
        self.last_action = "looted" if moved else "loot_failed"
        return self.snapshot()

    # ---- patrol FSM ----
    def _patrol_tick(self, now: float, pos: Optional[tuple]) -> dict:
        if not self.patrol_route:
            self.state = BotState.IDLE
            return self.snapshot()
        self.state = BotState.PATROLLING
        target_pid = self.patrol_route[self.patrol_index % len(self.patrol_route)]
        self.target_platform_id = target_pid
        phase = self.patrol_phase

        if phase == PatrolPhase.OBSERVE:
            self.current_platform_id = self._current_platform(pos)
            self.patrol_phase = PatrolPhase.PLAN
            self.last_action = "observe"
            return self.snapshot()

        if phase == PatrolPhase.PLAN:
            cur = self.current_platform_id
            if cur is None:
                return self._enter_unstuck("unknown_location", now, pos)
            if cur == target_pid:
                self.patrol_phase = PatrolPhase.POSITIONING
                self.last_action = "positioning"
                return self.snapshot()
            try:
                path = self.graph.find_path(
                    int(cur), int(target_pid), allow_run_jump=self.allow_run_jump,
                    edge_penalty_fn=lambda e: (
                        self.edge_failures.edge_penalty_fn(e)
                        + float(getattr(e, "penalty_weight", 0.0) or 0.0)))
            except Exception as exc:  # noqa: BLE001
                self.last_error = repr(exc)
                path = None
            if not path:
                self.last_recovery = "no_path"
                return self._enter_unstuck("no_path", now, pos)
            self.pending_edge = path[0]
            self.patrol_phase = PatrolPhase.EXECUTE
            self.last_action = "plan"
            return self.snapshot()

        if phase == PatrolPhase.EXECUTE:
            edge = self.pending_edge
            if edge is None:
                self.patrol_phase = PatrolPhase.OBSERVE
                return self.snapshot()
            self.last_action = "execute:" + str(getattr(edge, "action", ""))
            ok = self._execute_edge(edge, pos)
            if self.motion is not None and self.motion.last_walk_priority_interrupted:
                self.patrol_phase = PatrolPhase.OBSERVE
                self.last_action = "interval_interrupt"
                return self.snapshot()
            if not ok:
                self.last_action = "execute_failed"
            self.patrol_phase = PatrolPhase.VERIFY
            return self.snapshot()

        if phase == PatrolPhase.VERIFY:
            edge = self.pending_edge
            if edge is None:
                self.patrol_phase = PatrolPhase.OBSERVE
                return self.snapshot()
            new_pid = self._current_platform(pos)
            self.current_platform_id = new_pid
            verified = self._verify_edge(edge, new_pid, pos)
            self._diag_landing(edge, pos, new_pid, verified)
            if self.calibrator is not None:
                try:
                    self.calibrator.on_edge_result(edge, new_pid, pos, verified, now=self._now())
                except Exception:  # noqa: BLE001
                    pass
            if verified:
                self.edge_failures.clear(edge)
                self.patrol_phase = PatrolPhase.ARRIVED
                self.last_action = "verify_ok"
                self.last_recovery = ""
            else:
                n = self.edge_failures.record_failure(edge)
                self.patrol_phase = PatrolPhase.RECOVER
                self.last_action = "verify_failed"
                self.last_recovery = "replan" if n >= 2 else "retry_after_reposition"
                if n >= self.edge_failure_stuck_threshold:
                    return self._enter_unstuck("edge_failure", now, pos)
            return self.snapshot()

        if phase == PatrolPhase.RECOVER:
            # failure already penalized via edge_penalty_fn; replan from current location
            self.patrol_phase = PatrolPhase.OBSERVE
            self.last_action = "recover"
            return self.snapshot()

        if phase == PatrolPhase.ARRIVED:
            self.pending_edge = None
            self.patrol_index = (self.patrol_index + 1) % len(self.patrol_route)
            self.patrol_phase = PatrolPhase.OBSERVE
            self._stuck_anchor = None
            self._stuck_since = now
            self.last_action = "arrived"
            return self.snapshot()

        if phase == PatrolPhase.POSITIONING:
            node = self._node(target_pid)
            if node is None:
                self.patrol_phase = PatrolPhase.OBSERVE
                return self.snapshot()
            bounds = (float(node.x_min), float(node.x_max))
            mid = (bounds[0] + bounds[1]) * 0.5
            if pos is not None and abs(pos[0] - mid) <= self.position_tolerance:
                self.dwell_until = now + self.dwell_sec
                self.patrol_phase = PatrolPhase.DWELLING
                self._stuck_anchor = None
                self._stuck_since = now
                self.last_action = "dwell"
                return self.snapshot()
            ft_cfg = self.cfg.get("front_target") or {}
            if (self._front_jump_jump_active() and pos is not None
                    and abs(mid - pos[0]) > float(ft_cfg.get("jump_jump_min_dist_px", 140.0))):
                jdir = "right" if mid > pos[0] else "left"
                ok_jj = self.motion.jump_jump_step(
                    jdir,
                    delay_ms=float(ft_cfg.get("jump_atk_delay_ms", 120.0)),
                    jitter_ms=float(ft_cfg.get("jump_atk_jitter_ms", 0.0)),
                    hold_ms=float(ft_cfg.get("jump_atk_hold_ms", 80.0)),
                    cycle_ms=float(ft_cfg.get("jump_cycle_ms", 260.0)),
                    cycle_jitter_ms=float(ft_cfg.get("jump_cycle_jitter_ms", 0.0)))
                if self.motion.last_walk_priority_interrupted:
                    self.patrol_phase = PatrolPhase.OBSERVE
                    self.last_action = "position_interrupt"
                    return self.snapshot()
                self.last_action = "jump_jump" if ok_jj else "jump_jump_failed"
                return self.snapshot()
            moved = self.motion.walk_to_x(mid, get_player_pos=self.get_player_pos,
                                          tolerance=self.position_tolerance, timeout_sec=3.0,
                                          platform_bounds=bounds, safe_margin=self.safe_margin)
            if self.motion.last_walk_priority_interrupted:
                self.patrol_phase = PatrolPhase.OBSERVE
                self.last_action = "position_interrupt"
                return self.snapshot()
            if moved:
                self.dwell_until = now + self.dwell_sec
                self.patrol_phase = PatrolPhase.DWELLING
                self._stuck_anchor = None
                self._stuck_since = now
                self.last_action = "dwell"
            return self.snapshot()

        if phase == PatrolPhase.DWELLING:
            if now >= self.dwell_until:
                self.patrol_index = (self.patrol_index + 1) % len(self.patrol_route)
                self.patrol_phase = PatrolPhase.OBSERVE
                self._stuck_anchor = None
                self._stuck_since = now
                self.last_action = "dwell_done"
            else:
                self.last_action = "dwelling"
            return self.snapshot()

        self.patrol_phase = PatrolPhase.OBSERVE
        return self.snapshot()

    def _verify_edge(self, edge: Any, new_pid: Optional[int], pos: Optional[tuple]) -> bool:
        to_id = getattr(edge, "to_id", None)
        if to_id is None:
            return False
        if new_pid is not None and int(new_pid) != int(to_id):
            return False
        target_y = getattr(edge, "target_y", None)
        if target_y is not None and pos is not None:
            if abs(float(pos[1]) - float(target_y)) > 80.0:
                return False
        return new_pid is not None and int(new_pid) == int(to_id)

    def _diag_landing(self, edge: Any, pos: Optional[tuple], new_pid: Optional[int],
                      verified: bool) -> None:
        """落地/掉层瞬间诊断：实际落点 vs 目标平台范围/表面高度偏差。"""
        to_id = getattr(edge, "to_id", None)
        action = str(getattr(edge, "action", ""))
        if pos is None:
            self._diag("[LANDING] edge_type=%s from=%s->%s success=%s reason=no_pos" % (
                action, getattr(edge, "from_id", "?"), to_id, bool(verified)))
            return
        wx, wy = float(pos[0]), float(pos[1])
        node = None
        if self.graph is not None and to_id is not None:
            try:
                node = self.graph.node(int(to_id))
            except Exception:  # noqa: BLE001
                node = None
        feet = 56.0
        if self.physics is not None:
            try:
                feet = float(getattr(self.physics, "feet_offset", feet) or feet)
            except Exception:  # noqa: BLE001
                pass
        if node is not None:
            x_min, x_max = float(node.x_min), float(node.x_max)
            dx_out = 0.0
            if wx < x_min:
                dx_out = x_min - wx
            elif wx > x_max:
                dx_out = wx - x_max
            cx = max(x_min, min(x_max, wx))
            try:
                surf = float(node.surface_y_at(cx))
            except Exception:  # noqa: BLE001
                surf = float(node.y)
            dy_surface = (wy + feet) - surf
            rng = "[%.1f,%.1f]" % (x_min, x_max)
            dstr = "%.1f" % dx_out
            ystr = "surface=%.1f dy_surface=%.1f" % (surf, dy_surface)
        else:
            rng, dstr, ystr = "[]", "n/a", "surface=n/a"
        if verified:
            reason = "verified"
        elif new_pid is None:
            reason = "no_platform"
        else:
            reason = "wrong_platform_%s" % new_pid
        if action.startswith("JUMP") or action.startswith("WALK") or "CLIMB" in action or "DROP" in action:
            self._diag(
                "[LANDING] edge_type=%s from=%s->%s success=%s reason=%s actual=(%.1f,%.1f) "
                "on_platform=%s target_range=%s dx_out=%s %s held=%s" % (
                    action, getattr(edge, "from_id", "?"), to_id, bool(verified), reason,
                    wx, wy, str(new_pid), rng, dstr, ystr, self._held_list()))

    def _walk_timeout(self, distance: float) -> float:
        walk_v = 125.0
        if self.physics is not None:
            try:
                pct = float(self.cfg.get("speed_pct", 100.0) or 100.0)
                walk_v = float(self.physics.walk_speed_at(pct))
            except Exception:  # noqa: BLE001
                walk_v = float(getattr(self.physics, "walk_speed", 125.0) or 125.0)
        return max(2.5, abs(float(distance)) / max(1.0, walk_v) * 1.8 + 1.2)

    def _execute_edge(self, edge: Any, pos: Optional[tuple]) -> bool:
        action = str(getattr(edge, "action", ""))
        from_id = getattr(edge, "from_id", None)
        bounds = self._platform_bounds(from_id)
        if action in ("CLIMB_UP", "CLIMB_DOWN"):
            rope = self._find_rope(getattr(edge, "ladder_id", None))
            if rope is None:
                return False
            direction = "up" if action == "CLIMB_UP" else "down"
            return self.motion.climb_ladder(rope, direction=direction,
                                            get_player_pos=self.get_player_pos,
                                            get_is_climbing=self.cfg.get("get_is_climbing"),
                                            platform_bounds=bounds,
                                            tolerance=float(self.cfg.get("rope_align_tolerance", 9.0)),
                                            get_vx=self.get_player_vx,
                                            get_minimap_step=self.cfg.get("get_minimap_step"))
        if action == "DOWN_JUMP":
            tx = getattr(edge, "trigger_x", None)
            if tx is not None:
                dist = abs(float(tx) - float(pos[0])) if pos is not None else 500.0
                if not self.motion.walk_to_x(float(tx), get_player_pos=self.get_player_pos,
                                             tolerance=14.0, timeout_sec=self._walk_timeout(dist),
                                             platform_bounds=bounds, safe_margin=self.safe_margin,
                                             get_vx=self.get_player_vx):
                    return False
            return self.motion.down_jump(get_raw_pos=self.get_raw_pos)
        if action in ("JUMP_LEFT", "JUMP_RIGHT"):
            direction = "left" if action == "JUMP_LEFT" else "right"
            takeoff = getattr(edge, "takeoff_x", None)
            if takeoff is None:
                takeoff = getattr(edge, "trigger_x", None)
            raw_takeoff = float(takeoff) if takeoff is not None else None
            tx_eff = raw_takeoff
            if raw_takeoff is not None and bounds is not None:
                lo = float(bounds[0]) + float(self.cliff_margin)
                hi = float(bounds[1]) - float(self.cliff_margin)
                if lo <= hi:
                    tx_eff = min(max(raw_takeoff, lo), hi)
                else:
                    tx_eff = (float(bounds[0]) + float(bounds[1])) * 0.5
            cal = self.calibrator
            if cal is not None:
                try:
                    cal.begin_walk_align(from_id, action, raw_takeoff, bounds, now=self._now(),
                                         wx=(float(pos[0]) if pos is not None else None),
                                         wy=(float(pos[1]) if pos is not None else None))
                except Exception:  # noqa: BLE001
                    pass
            if raw_takeoff is not None:
                dist = abs(raw_takeoff - float(pos[0])) if pos is not None else 500.0
                ok = self.motion.walk_to_x(raw_takeoff, get_player_pos=self.get_player_pos,
                                           tolerance=8.0, timeout_sec=self._walk_timeout(dist),
                                           platform_bounds=bounds, safe_margin=self.cliff_margin,
                                           preserve_direction_on_arrival=True,
                                           get_vx=self.get_player_vx)
                if not ok:
                    if cal is not None:
                        try:
                            cal.end_walk_align(self._now())
                        except Exception:  # noqa: BLE001
                            pass
                    return False
            hold_jump_ms = float(self.cfg.get("jump_hold_ms", 100.0))
            land_wait_ms = None
            if self.physics is not None and self.graph is not None and pos is not None:
                try:
                    n_from = self.graph.node(int(from_id))
                    n_to = self.graph.node(int(getattr(edge, "to_id")))
                    if n_from is not None and n_to is not None:
                        drop = float(n_to.y) - float(pos[1])
                        t_land = self.physics.time_to_land(drop)
                        if t_land is not None:
                            land_wait_ms = max(220.0, min(900.0, float(t_land) * 1000.0 + 90.0))
                except Exception:  # noqa: BLE001
                    land_wait_ms = None
            # 起跳瞬间诊断：必须用实时位置/速度，确认是否由延迟补偿坐标触发
            p_now = self._player_pos()
            if p_now is None:
                p_now = pos
            raw_wx = float(p_now[0]) if p_now is not None else 0.0
            vx = self._player_vx()
            vx = 0.0 if vx is None else float(vx)
            obs_lag = float(getattr(self.motion, "obs_lag_sec", 0.115))
            eff_wx = raw_wx + vx * obs_lag
            bstr = ("[%.1f,%.1f]" % (float(bounds[0]), float(bounds[1]))) if bounds is not None else "[]"
            self._diag_takeoff = {
                "action": action, "from_id": from_id, "to_id": getattr(edge, "to_id", None),
                "bounds": bounds, "raw_takeoff": raw_takeoff, "takeoff_clamped": tx_eff,
                "raw_wx": raw_wx, "eff_wx": eff_wx, "vx": vx,
                "hold_jump_ms": hold_jump_ms, "cliff_margin": self.cliff_margin,
                "land_wait_ms": land_wait_ms,
            }
            self._diag(
                "[TAKEOFF] pid=%s bounds=%s raw_takeoff_x=%s takeoff_x=%s raw_wx=%.1f eff_wx=%.1f "
                "vx=%.1f edge_type=%s jump_hold_ms=%.0f cliff_margin=%.1f land_wait_ms=%s "
                "eff_minus_takeoff=%.1f hid={%s}" % (
                    from_id, bstr,
                    ("%.1f" % raw_takeoff) if raw_takeoff is not None else "None",
                    ("%.1f" % tx_eff) if tx_eff is not None else "None",
                    raw_wx, eff_wx, vx, action, hold_jump_ms, self.cliff_margin,
                    ("%.0f" % land_wait_ms) if land_wait_ms is not None else "None",
                    (tx_eff - eff_wx) if tx_eff is not None else 0.0, self._hid_brief()))
            if cal is not None:
                try:
                    cal.on_jump_attempt(edge, from_id, action, takeoff_x=tx_eff,
                                        raw_wx=raw_wx, eff_wx=eff_wx, vx=vx, now=self._now())
                except Exception:  # noqa: BLE001
                    pass
            ok_jump = self.motion.jump_step(direction, stationary=False,
                                            hold_jump_ms=hold_jump_ms,
                                            land_wait_ms=land_wait_ms)
            self.last_jump_sent = bool(ok_jump)
            self._diag(
                "[JUMP_DONE] pid=%s->%s edge_type=%s ok=%s jump_sent=%s held_after=%s hid={%s}" % (
                    from_id, getattr(edge, "to_id", None), action, bool(ok_jump),
                    getattr(self.motion, "last_jump_sent", None),
                    self._held_list(), self._hid_brief()))
            return ok_jump
        if action.startswith("WALK_") and action.endswith("_DROP"):
            tx = getattr(edge, "trigger_x", None)
            if tx is None:
                tx = getattr(edge, "landing_x", None)
            if tx is None:
                return False
            dist = abs(float(tx) - float(pos[0])) if pos is not None else 500.0
            raw_wx = float(pos[0]) if pos is not None else 0.0
            vx = self._player_vx()
            vx = 0.0 if vx is None else float(vx)
            obs_lag = float(getattr(self.motion, "obs_lag_sec", 0.115))
            bstr = ("[%.1f,%.1f]" % (float(bounds[0]), float(bounds[1]))) if bounds is not None else "[]"
            self._diag(
                "[WALK] pid=%s bounds=%s target_x=%.1f raw_wx=%.1f eff_wx=%.1f vx=%.1f "
                "edge_type=%s cliff_margin=%.1f" % (
                    from_id, bstr, float(tx), raw_wx, raw_wx + vx * obs_lag, vx,
                    action, self.cliff_margin))
            ok_walk = self.motion.walk_to_x(float(tx), get_player_pos=self.get_player_pos,
                                            tolerance=10.0, timeout_sec=self._walk_timeout(dist),
                                            platform_bounds=bounds, safe_margin=5.0,
                                            get_vx=self.get_player_vx)
            self._diag("[WALK_DONE] pid=%s edge_type=%s ok=%s held_after=%s" % (
                from_id, action, bool(ok_walk), self._held_list()))
            return ok_walk
        if action.startswith("TELEPORT") or action.startswith("TP_"):
            if "LEFT" in action:
                direction = "left"
            elif "RIGHT" in action:
                direction = "right"
            elif "UP" in action:
                direction = "up"
            elif "DOWN" in action:
                direction = "down"
            else:
                direction = getattr(edge, "direction", None)
            try:
                if hasattr(self.motion.actions, "teleport"):
                    self.motion.actions.teleport(direction)
                    if self.calibrator is not None:
                        try:
                            self.calibrator.notify_teleport(self._now())
                        except Exception:  # noqa: BLE001
                            pass
                    return True
            except Exception:  # noqa: BLE001
                pass
            if direction in ("left", "right"):
                self.motion._move(direction)
                self.motion._sleep(0.02)
                self.motion.stop()
            return True
        return False

    def _find_rope(self, ladder_id: Any):
        if ladder_id is None or self.graph is None:
            return None
        for r in getattr(self.graph, "ladder_ropes", []) or []:
            if getattr(r, "id", None) == ladder_id:
                return r
        return None

    # ---- unstuck ----
    def _enter_unstuck(self, reason: str, now: float, pos: Optional[tuple] = None) -> dict:
        self.state = BotState.UNSTUCK
        self._unstuck_level = min(3, max(1, self._unstuck_level + 1))
        self._unstuck_reason = str(reason)
        self._unstuck_base = pos
        self._unstuck_started = now
        self._unstuck_level1_done = False
        self._unstuck_level2_done = False
        self.patrol_phase = PatrolPhase.OBSERVE
        self.last_recovery = "unstuck_level%d:%s" % (self._unstuck_level, reason)
        self.last_action = "unstuck"
        self._stuck_anchor = None
        if self.motion is not None:
            self.motion.stop()
        return self.snapshot()

    def _unstuck_tick(self, now: float, pos: Optional[tuple]) -> dict:
        level = self._unstuck_level
        if level <= 1:
            if not self._unstuck_level1_done:
                reverse = "left" if self.motion.last_direction == "right" else "right"
                self.motion.escape_step(reverse, duration_sec=self.unstuck_escape_sec, jump=True)
                self._unstuck_level1_done = True
                self._unstuck_base = pos
                self.last_action = "unstuck_escape"
                return self.snapshot()
            moved = True
            if pos is not None and self._unstuck_base is not None:
                moved = (abs(pos[0] - self._unstuck_base[0]) >= self.stuck_move_px
                         or abs(pos[1] - self._unstuck_base[1]) >= self.stuck_move_px)
            if moved:
                self._finish_unstuck("recovered")
                return self.snapshot()
            self._unstuck_level = 2
            self._unstuck_level2_done = False
            self.last_action = "unstuck_escalate2"
            return self.snapshot()
        if level == 2:
            if not self._unstuck_level2_done:
                if self.pending_edge is not None:
                    self.edge_failures.record_failure(self.pending_edge)
                    self.pending_edge = None
                self._unstuck_level2_done = True
                self._finish_unstuck("topology_replan")
                self.patrol_phase = PatrolPhase.PLAN
                self.last_recovery = "unstuck_level2:topology_replan"
                return self.snapshot()
            self._finish_unstuck("recovered")
            return self.snapshot()
        # level 3: forced down jump to lowest platform
        try:
            self.motion.down_jump(get_raw_pos=self.get_raw_pos)
        except Exception as exc:  # noqa: BLE001
            self.last_error = repr(exc)
        self._finish_unstuck("forced_downjump")
        return self.snapshot()

    def _finish_unstuck(self, recovery: str) -> None:
        self.state = BotState.PATROLLING if not self.attack_only else BotState.ATTACK_ONLY_WAIT
        self.patrol_phase = PatrolPhase.OBSERVE
        self._unstuck_level = 0
        self._unstuck_reason = ""
        self._unstuck_base = None
        self._stuck_anchor = None
        self.last_recovery = recovery
        self.last_action = "unstuck_done"

    # ---- snapshot ----
    def snapshot(self) -> dict:
        return {
            "state": self.state.value,
            "state_key": self.state.name,
            "patrol_phase": self.patrol_phase.value,
            "patrol_index": self.patrol_index,
            "attack_enabled": bool(self.attack_enabled),
            "patrol_route": list(self.patrol_route),
            "patrol_layers": list(self.patrol_layers),
            "target_platform_id": self.target_platform_id,
            "current_platform_id": self.current_platform_id,
            "pending_edge": None if self.pending_edge is None else {
                "from_id": getattr(self.pending_edge, "from_id", None),
                "to_id": getattr(self.pending_edge, "to_id", None),
                "action": getattr(self.pending_edge, "action", None),
                "ladder_id": getattr(self.pending_edge, "ladder_id", None),
            },
            "dwell_until": self.dwell_until,
            "loot_target": None if self.loot_target is None else self.loot_target.id,
            "attack_calls": self.attack_calls,
            "last_attack_target_id": self.last_attack_target_id,
            "last_action": self.last_action,
            "last_recovery": self.last_recovery,
            "unstuck_level": self._unstuck_level,
            "stuck_reason": self._unstuck_reason,
            "cliff_margin": float(self.cliff_margin),
            "rope_attached": bool(getattr(self.motion, "rope_attached", False)),
            "diag_logs": list(self.diag_logs[-12:]),
            "edge_failures": self.edge_failures.snapshot(),
            "error": self.last_error,
        }
