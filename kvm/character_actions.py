"""High-level character actions with hid_lock, override/human priority gates and interruptible sleeps."""
from __future__ import annotations

import threading
import time

from kvm.hid_client import KvmHidClient

H_TAPS = ("left", "right")


class CharacterActions:
    """All bot HID writes go through here.

    Priority gates:
    - override_active (minigame override server owns HID)  -> normal writes dropped
    - human_paused (gateway reported human_active & human_priority) -> normal writes dropped
    release_all(bypass=True) is always allowed for emergency/teardown.
    """
    JUMP_HOLD_MS = 90.0   # 原子 jump() 内跳跃键按住时长（诊断日志同源）

    def __init__(self, hid: KvmHidClient, keys_cfg: dict[str, str], human_priority: bool = True):
        self.hid = hid
        self.keys = dict(keys_cfg)
        self.human_priority = bool(human_priority)
        self.hid_lock = threading.RLock()
        self.override_active = False
        self.human_paused = False
        self.override_pause_event = threading.Event()     # set while override active
        self.override_resume_event = threading.Event()    # set while normal running
        self.override_resume_event.set()
        self._held: dict[str, float] = {}
        self._impulse_lock = threading.Lock()
        self._tap_impulse_s = 0.0
        self._cancelled = threading.Event()
        self.write_count = 0
        self.dropped_writes = 0
        self._human_registered = False

    # ---- gates ----
    def attach_human_listener(self) -> None:
        if not self._human_registered:
            self.hid.set_human_listener(self._on_human_active)
            self._human_registered = True

    def _on_human_active(self, active: bool) -> None:
        if not self.human_priority:
            return
        if active:
            if not self.human_paused:
                self.human_paused = True
                try:
                    self.release_all(bypass=True)
                except Exception:  # noqa: BLE001
                    pass
        else:
            self.human_paused = False

    def _blocked(self, bypass: bool) -> bool:
        if bypass:
            return False
        return bool(self.override_active or self.human_paused or self._cancelled.is_set())

    def cancel_all(self) -> None:
        self._cancelled.set()

    def swap_hid(self, new_hid) -> None:
        """运行时切换输入后端（飞易来 HID <-> 本机窗口键鼠），保留动作层引用。"""
        old = None
        with self.hid_lock:
            old = self.hid
            try:
                old.release_all()
            except Exception:  # noqa: BLE001
                pass
            self._held.clear()
            self.hid = new_hid
            self.human_paused = False
            self._human_registered = False
        try:
            if old is not None and hasattr(old, "close"):
                old.close()
        except Exception:  # noqa: BLE001
            pass
        try:
            self.attach_human_listener()
        except Exception:  # noqa: BLE001
            pass

    def enter_override(self) -> None:
        """Called by override server when a minigame session starts."""
        with self.hid_lock:
            self.override_active = True
            self.override_pause_event.set()
            self.override_resume_event.clear()
            try:
                self.hid.release_all()
            finally:
                self._held.clear()

    def exit_override(self) -> None:
        """Called by override server when session ends (must be safe to call repeatedly)."""
        with self.hid_lock:
            self.override_active = False
            self.override_pause_event.clear()
            self.override_resume_event.set()

    # ---- guarded primitives ----
    def _guarded(self, fn, bypass: bool = False) -> bool:
        if self._blocked(bypass):
            self.dropped_writes += 1
            return False
        with self.hid_lock:
            if self._blocked(bypass):
                self.dropped_writes += 1
                return False
            fn()
            self.write_count += 1
            return True

    def key_down(self, key: str, bypass: bool = False) -> bool:
        def f():
            self.hid.key_down(key)
            self._held[key] = time.monotonic()
        return self._guarded(f, bypass)

    def key_up(self, key: str, bypass: bool = False) -> bool:
        def f():
            self.hid.key_up(key)
            self._held.pop(key, None)
        return self._guarded(f, bypass)

    def release_all(self, bypass: bool = False) -> bool:
        def f():
            self.hid.release_all()
            self._held.clear()
        return self._guarded(f, bypass)

    def press(self, key: str, duration_s: float = 0.06, bypass: bool = False) -> bool:
        """Simple held key press followed by release."""
        if not self.key_down(key, bypass):
            return False
        try:
            self.wait_interruptible(duration_s)
        finally:
            self.key_up(key, bypass)
        return True

    def tap_key(self, key: str, duration_s: float = 0.06, bypass: bool = False) -> bool:
        """Atomic micro tap; records horizontal tap impulse for minimap Kalman."""
        ok = self.press(key, duration_s, bypass)
        if ok:
            for name in H_TAPS:
                if self.keys.get(name) == key:
                    self._tap_impulse_s += (-duration_s if name == "left" else duration_s)
                    break
        return ok

    # ---- movement helpers ----
    def move_dir(self, direction: str | None, bypass: bool = False) -> bool:
        """Hold left/right or release both when direction is None."""
        lk, rk = self.keys["left"], self.keys["right"]
        if direction in ("left", "right"):
            key = lk if direction == "left" else rk
            other = rk if direction == "left" else lk
            if other in self._held:
                self.key_up(other, bypass)
            if key in self._held and other not in self._held:
                # Already held: do not spam duplicate HID key_down reports every tick.
                return True
            return self.key_down(key, bypass)
        # stop
        ok = True
        for k in (lk, rk):
            if k in self._held:
                ok = self.key_up(k, bypass) and ok
        return ok

    def stop_move(self, bypass: bool = False) -> bool:
        return self.move_dir(None, bypass)

    def jump(self, direction: str | None = None, bypass: bool = False) -> bool:
        """Atomic combo: optional direction held with jump key via send_input event array."""
        jk = self.keys["jump"]
        events: list[dict] = []
        pressed: list[str] = []
        if direction == "left":
            events.append({"op": "key_down", "key": self.keys["left"]})
            pressed.append(self.keys["left"])
        elif direction == "right":
            events.append({"op": "key_down", "key": self.keys["right"]})
            pressed.append(self.keys["right"])
        events.append({"op": "key_down", "key": jk})
        pressed.append(jk)
        events.append({"sleep_ms": int(round(self.JUMP_HOLD_MS))})
        events.append({"op": "key_up", "key": jk})
        for k in reversed(pressed[:-1]):
            events.append({"op": "key_up", "key": k})

        def f():
            self.hid.send_input(events)
            # the combo releases every key it pressed
            for k in pressed:
                self._held.pop(k, None)
        ok = self._guarded(f, bypass)
        return ok

    def teleport(self, direction: str | None = None, bypass: bool = False) -> bool:
        """Atomic combo: direction (left/right/up/down, optional) + teleport key."""
        tk = self.keys["teleport"]
        events: list[dict] = []
        pressed: list[str] = []
        if direction in ("left", "right", "up", "down"):
            dk = self.keys[direction]
            events.append({"op": "key_down", "key": dk})
            pressed.append(dk)
        events.append({"op": "key_down", "key": tk})
        events.append({"sleep_ms": 60})
        events.append({"op": "key_up", "key": tk})
        for k in reversed(pressed):
            events.append({"op": "key_up", "key": k})

        def f():
            self.hid.send_input(events)
            for k in pressed:
                self._held.pop(k, None)
        return self._guarded(f, bypass)

    def down_jump(self, press_ms: float = 60.0, hold_ms: float = 30.0,
                  direction: str | None = None, bypass: bool = False) -> bool:
        """Atomic down+jump combo (independent press/hold durations, one event array)."""
        dk = self.keys["down"]
        jk = self.keys["jump"]
        events: list[dict] = []
        pressed: list[str] = []
        if direction in ("left", "right"):
            hk = self.keys[direction]
            events.append({"op": "key_down", "key": hk})
            pressed.append(hk)
        events.append({"op": "key_down", "key": dk})
        pressed.append(dk)
        events.append({"sleep_ms": max(0, int(round(float(hold_ms))))})
        events.append({"op": "key_down", "key": jk})
        pressed.append(jk)
        events.append({"sleep_ms": max(0, int(round(float(press_ms))))})
        events.append({"op": "key_up", "key": jk})
        for k in reversed(pressed):
            events.append({"op": "key_up", "key": k})

        def f():
            self.hid.send_input(events)
            for k in pressed:
                self._held.pop(k, None)
        return self._guarded(f, bypass)

    # ---- interruptible wait ----
    def wait_interruptible(self, duration_s: float, step_s: float = 0.005) -> str:
        """Sleep up to duration_s; returns 'ok' | 'override' | 'human' | 'cancelled'."""
        deadline = time.monotonic() + max(0.0, duration_s)
        while True:
            if self.override_pause_event.is_set() or self.override_active:
                return "override"
            if self.human_priority and self.human_paused:
                return "human"
            if self._cancelled.is_set():
                return "cancelled"
            remain = deadline - time.monotonic()
            if remain <= 0:
                return "ok"
            time.sleep(min(step_s, remain))

    def wait_resume(self, cancel_event: threading.Event | None = None) -> bool:
        """Block until override finishes (or cancel). Returns False if cancelled."""
        while self.override_active or self.override_pause_event.is_set():
            if cancel_event is not None and cancel_event.is_set():
                return False
            self.override_resume_event.wait(0.05)
        return True

    # ---- tap impulse ----
    def note_tap_impulse(self, direction: str, seconds: float) -> None:
        if direction not in H_TAPS:
            return
        with self._impulse_lock:
            self._tap_impulse_s += (-seconds if direction == "left" else seconds)

    def consume_tap_impulse(self) -> float:
        """Return accumulated signed horizontal tap seconds and reset."""
        with self._impulse_lock:
            v, self._tap_impulse_s = self._tap_impulse_s, 0.0
            return v

    def clear_tap_impulse(self) -> None:
        with self._impulse_lock:
            self._tap_impulse_s = 0.0

    # ---- introspection ----
    def held_keys(self) -> tuple[str, ...]:
        return tuple(self._held.keys())

    def hid_stats(self) -> dict:
        """飞易来/网关发键统计（耗时、分包间隔、异常、被拦截写次数）。"""
        out = {"dropped_writes": int(self.dropped_writes), "write_count": int(self.write_count)}
        try:
            if hasattr(self.hid, "send_stats"):
                out.update(self.hid.send_stats() or {})
        except Exception:  # noqa: BLE001
            pass
        return out
