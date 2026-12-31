"""Independent CombatFSM worker thread wired to RuntimeEngine vision snapshots (doc 05)."""
from __future__ import annotations

import threading
import time
from typing import Any, Optional

from combat.attack_skills import select_skill
from combat.combat_fsm import BotState, CombatFSM, MotionController, TargetView
from navigation.topology_service import TopologyService

STALE_SNAPSHOT_SEC = 0.9


class CombatFSMWorker:
    def __init__(self, runtime: Any, cfg: dict | None = None):
        self.runtime = runtime
        self.cfg = dict(cfg or {})
        self._lock = threading.RLock()
        self._snapshot: dict = {"ts": 0.0, "targets": []}
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.running = False
        self.last_error = ""
        self.last_state: dict = {}
        self.last_tick_ms = 0.0
        self.ticks = 0
        self.attacks = 0
        self.started_at = 0.0
        self._fsm: Optional[CombatFSM] = None
        self._motion: Optional[MotionController] = None
        self._graph = None
        self._graph_map_id = 0
        self._route_override: Optional[list[int]] = None
        self._attack_only_override: Optional[bool] = None
        self._attack_enabled_override: Optional[bool] = None
        self._attack_held: Optional[str] = None
        self._attack_until = 0.0
        self._poll_hz = float(self.cfg.get("poll_hz", 20.0))

    # ---- shared snapshot from RuntimeEngine.tick ----
    def update_snapshot(self, snap: dict) -> None:
        with self._lock:
            self._snapshot = dict(snap or {})

    def latest_snapshot(self) -> dict:
        with self._lock:
            return dict(self._snapshot)

    # ---- lifecycle ----
    def start(self, route: Optional[list] = None, attack_only: Optional[bool] = None,
              attack_enabled: Optional[bool] = None) -> dict:
        if self.running and self._thread is not None and self._thread.is_alive():
            return {"ok": True, "running": True, "already": True, "state": self.snapshot()}
        rt = self.runtime
        if rt is None or getattr(rt, "actions", None) is None:
            self.last_error = "engine actions not initialized"
            return {"ok": False, "error": self.last_error}
        if route is not None:
            self._route_override = [int(v) for v in route]
        else:
            self._route_override = None
        self._attack_only_override = None if attack_only is None else bool(attack_only)
        self._attack_enabled_override = None if attack_enabled is None else bool(attack_enabled)
        self.last_error = ""
        self._stop_event.clear()
        self._ensure_fsm()
        # If topology is not built yet the worker thread waits/retries; it does not fail fatally.
        self.running = True
        self.started_at = time.monotonic()
        self._thread = threading.Thread(target=self._loop, name="CombatFSMWorker", daemon=True)
        self._thread.start()
        rt.log("FSM 巡逻线程启动: 平台=" + str(self.cfg.get("patrol_route") or self._route_override or "all"))
        return {"ok": True, "running": True, "state": self.snapshot()}

    def stop(self) -> dict:
        self._stop_event.set()
        th = self._thread
        if th is not None and th.is_alive() and threading.current_thread() is not th:
            th.join(timeout=1.8)
        self.running = False
        self._thread = None
        self._release_attack()
        if self._motion is not None:
            try:
                self._motion.stop()
            except Exception:  # noqa: BLE001
                pass
        if self._fsm is not None:
            try:
                self._fsm.stop()
            except Exception:  # noqa: BLE001
                pass
        self.last_state = self._fsm.snapshot() if self._fsm is not None else self.last_state
        try:
            if self.runtime is not None:
                self.runtime.log("FSM 巡逻线程停止")
        except Exception:  # noqa: BLE001
            pass
        return {"ok": True, "running": False, "state": self.snapshot()}

    # ---- callbacks used by CombatFSM / MotionController ----
    def _get_graph(self):
        rt = self.runtime
        entry = getattr(rt, "topology_entry", None)
        graph = None
        if isinstance(entry, dict):
            graph = entry.get("graph")
        elif entry is not None:
            graph = getattr(entry, "graph", None)
        if graph is None:
            svc = getattr(rt, "topology_service", None)
            mid = int(self.latest_snapshot().get("map_id") or getattr(rt, "map_id", 0) or 0)
            if svc is not None and mid > 0:
                try:
                    graph = svc.get_graph(mid, getattr(rt, "map_name", "")).get("graph")
                except Exception as exc:  # noqa: BLE001
                    self.last_error = "topology: %r" % (exc,)
                    graph = None
        return graph

    def _ensure_fsm(self) -> None:
        graph = self._get_graph()
        if graph is None:
            self.last_error = "topology graph not available"
            self._fsm = None
            return
        self._graph = graph
        self._graph_map_id = int(getattr(graph, "map_id", 0) or 0)
        rt = self.runtime
        fsm_cfg = dict(self.cfg)
        fsm_cfg["enabled"] = True   # worker thread lifecycle is the enable switch
        if getattr(self, "_attack_only_override", None) is not None:
            fsm_cfg["attack_only"] = bool(self._attack_only_override)
        if getattr(self, "_attack_enabled_override", None) is not None:
            fsm_cfg["attack_enabled"] = bool(self._attack_enabled_override)
        if self._route_override:
            fsm_cfg["patrol_route"] = list(self._route_override)
        cfg_route = fsm_cfg.get("patrol_route")
        if cfg_route and self._route_override is None:
            fsm_cfg["patrol_route"] = [int(v) for v in cfg_route]
        phys = getattr(rt, "physics", None)
        if phys is not None:
            fsm_cfg["physics"] = phys
        try:
            fsm_cfg["speed_pct"] = float(((getattr(rt, "cfg", {}) or {}).get("physics") or {}).get(
                "character_speed_pct", 100.0) or 100.0)
        except Exception:  # noqa: BLE001
            fsm_cfg["speed_pct"] = 100.0
        try:
            combat_cfg = ((getattr(rt, "cfg", {}) or {}).get("combat") or {})
            if combat_cfg.get("front_target"):
                fsm_cfg["front_target"] = dict(combat_cfg["front_target"])
        except Exception:  # noqa: BLE001
            pass
        # 小地图量化步长实时透给动作层：绳梯对齐容差必须 ≥ 一个采样格
        fsm_cfg["get_minimap_step"] = self._get_minimap_step
        motion = MotionController(rt.actions, fsm_cfg, clock=time.monotonic, sleeper=time.sleep,
                                  physics=phys)
        fsm = CombatFSM(
            motion, graph, fsm_cfg,
            get_targets=self._get_targets,
            get_player_pos=self._get_player_pos,
            locate_platform=self._locate_platform,
            attack_fn=self._attack,
            get_loot_targets=lambda: [],
            get_raw_pos=self._get_player_pos,
            get_player_vx=self._get_player_vx,
            get_front_decision=lambda: getattr(rt, "front_target_decision", "patrol_jump_attack"),
            clock=time.monotonic, sleeper=time.sleep,
            log_fn=self._nav_log,
            calibrator=getattr(rt, "calibrator", None))
        fsm.start()
        self._motion = motion
        self._fsm = fsm

    def _nav_log(self, msg: str) -> None:
        try:
            rt = self.runtime
            if rt is not None:
                rt.log(msg)
        except Exception:  # noqa: BLE001
            pass
        try:
            print(msg, flush=True)
        except Exception:  # noqa: BLE001
            pass

    def update_cliff_margin(self, px: float) -> float:
        """运行时同步更新 FSM 起跳崖边余量。"""
        v = max(0.0, float(px))
        with self._lock:
            self.cfg["cliff_margin"] = v
            if self._fsm is not None:
                try:
                    self._fsm.set_cliff_margin(v)
                except Exception:  # noqa: BLE001
                    self._fsm.cliff_margin = v
        return v

    def _get_player_pos(self) -> Optional[tuple]:
        snap = self.latest_snapshot()
        if time.monotonic() - float(snap.get("ts") or 0.0) > STALE_SNAPSHOT_SEC:
            return None
        if snap.get("paused"):
            return None
        return (float(snap.get("wx", 0.0)), float(snap.get("player_y", snap.get("wy", 0.0))))

    def _get_player_vx(self) -> Optional[float]:
        snap = self.latest_snapshot()
        if time.monotonic() - float(snap.get("ts") or 0.0) > STALE_SNAPSHOT_SEC:
            return None
        if snap.get("paused"):
            return None
        try:
            return float(snap.get("vx", 0.0) or 0.0)
        except Exception:  # noqa: BLE001
            return None

    def _get_minimap_step(self) -> Optional[float]:
        """小地图 1 像素对应的世界像素步长（量化精度），用于自适应对齐容差。"""
        snap = self.latest_snapshot()
        try:
            step = float(snap.get("minimap_step") or 0.0)
        except Exception:  # noqa: BLE001
            return None
        return step if step > 0.0 else None

    def _get_targets(self) -> list[dict]:
        snap = self.latest_snapshot()
        if time.monotonic() - float(snap.get("ts") or 0.0) > STALE_SNAPSHOT_SEC:
            return []
        if snap.get("paused"):
            return []
        return list(snap.get("targets") or [])

    def _locate_platform(self, pos: tuple) -> Optional[int]:
        if self._graph is None or pos is None:
            return None
        try:
            res = TopologyService.platform_at(self._graph, float(pos[0]), float(pos[1]))
            if not res.get("on_platform"):
                return None
            pid = res.get("platform_id")
            return int(pid) if pid is not None else None
        except Exception:  # noqa: BLE001
            return None

    def _release_attack(self) -> None:
        if self._attack_held is None:
            return
        key = self._attack_held
        self._attack_held = None
        try:
            self.runtime.actions.key_up(key, bypass=True)
        except Exception:  # noqa: BLE001
            pass

    def _lock_facing(self, facing_dir: int, duration_sec: float = 0.45) -> None:
        try:
            self.runtime.facing.lock_facing_during_attack(
                int(facing_dir), duration_sec=float(duration_sec), now=time.monotonic())
        except Exception:  # noqa: BLE001
            pass

    def _attack(self, target: TargetView) -> None:
        """Attack the fresh target in the attack box with the configured skill set."""
        now = time.monotonic()
        if now < self._attack_until:
            return
        snap = self.latest_snapshot()
        if now - float(snap.get("ts") or 0.0) > STALE_SNAPSHOT_SEC:
            return
        rt = self.runtime
        actions = rt.actions
        combat = getattr(rt, "combat", None)
        if actions is None or combat is None:
            return
        wx = float(snap.get("wx", 0.0))
        py = float(snap.get("player_y", snap.get("wy", 0.0)))
        direction = 1 if float(target.x) >= wx else -1
        cur_facing = int(snap.get("facing", 1) or 1)
        try:
            cur_facing = int(rt.facing.facing)
        except Exception:  # noqa: BLE001
            pass
        if direction != cur_facing:
            key_name = "right" if direction > 0 else "left"
            key = (actions.keys or {}).get(key_name, key_name)
            try:
                actions.tap_key(key, 0.03)
                time.sleep(0.04)
            except Exception as exc:  # noqa: BLE001
                self.last_error = repr(exc)
                return
            self._lock_facing(direction, 0.30)
        gap = [(float(target.x) - wx, float(target.y) - py)]
        skill = select_skill(getattr(combat, "skills", []) or [], gap, direction)
        if skill is None:
            return
        key = (actions.keys or {}).get(skill.key, skill.key)
        try:
            if skill.is_hold:
                if self._attack_held != key:
                    self._release_attack()
                    actions.key_down(key)
                    self._attack_held = key
                self._attack_until = now + 0.04
            else:
                self._release_attack()
                actions.tap_key(key, float(skill.tap_ms) / 1000.0)
                self._attack_until = now + float(skill.cast_lock_ms) / 1000.0
        except Exception as exc:  # noqa: BLE001
            self.last_error = repr(exc)
            self._release_attack()
            return
        self.attacks += 1
        self._lock_facing(direction, 0.45)

    # ---- thread loop ----
    def _loop(self) -> None:
        interval = 1.0 / max(5.0, min(50.0, self._poll_hz))
        last_release_state = None
        while not self._stop_event.is_set():
            t0 = time.monotonic()
            try:
                snap = self.latest_snapshot()
                age = t0 - float(snap.get("ts") or 0.0)
                if age > STALE_SNAPSHOT_SEC or snap.get("paused"):
                    if self._motion is not None:
                        self._motion.stop()
                    self._release_attack()
                    self.last_error = "waiting_for_fresh_snapshot" if age > STALE_SNAPSHOT_SEC else "paused"
                    self._stop_event.wait(0.05)
                    continue
                # rebuild FSM when map topology changes
                map_id = int(snap.get("map_id") or 0)
                if self._fsm is None or (map_id > 0 and map_id != self._graph_map_id):
                    self._ensure_fsm()
                if self._fsm is None:
                    self._stop_event.wait(0.1)
                    continue
                state = self._fsm.tick()
                self.last_state = state
                self.ticks += 1
                if self._fsm.state != BotState.ATTACKING:
                    self._release_attack()
                    last_release_state = "released"
                else:
                    last_release_state = "attacking"
                self.last_error = ""
            except Exception as exc:  # noqa: BLE001
                self.last_error = repr(exc)
                self._release_attack()
                try:
                    if self._motion is not None:
                        self._motion.stop()
                except Exception:  # noqa: BLE001
                    pass
            self.last_tick_ms = (time.perf_counter() - t0) * 1000.0
            delay = interval - (time.monotonic() - t0)
            if delay > 0:
                self._stop_event.wait(min(delay, 0.1))
        try:
            self._release_attack()
            if self._motion is not None:
                self._motion.stop()
        except Exception:  # noqa: BLE001
            pass

    def snapshot(self) -> dict:
        th = self._thread
        return {
            "running": bool(self.running and th is not None and th.is_alive()),
            "thread_alive": bool(th is not None and th.is_alive()),
            "ticks": self.ticks,
            "attacks": self.attacks,
            "last_tick_ms": round(self.last_tick_ms, 2),
            "last_error": self.last_error,
            "graph_map_id": self._graph_map_id,
            "fsm": dict(self.last_state or {}),
        }
