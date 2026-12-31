"""Direct Feiyilai HID client (no LKVM gateway needed).

Exposes the same RPC surface as KvmHidClient so CharacterActions / OverrideServer can use it.
Uses pure-HID backend feiyilai_hid_backend (VID 3553 / PID FC03).
"""
from __future__ import annotations

import threading
import time

from kvm.hid_client import KvmHidError


class FeiyilaiHidError(KvmHidError):
    pass


HID_KEY_MAP: dict[str, int] = {
    "a": 0x04, "b": 0x05, "c": 0x06, "d": 0x07, "e": 0x08, "f": 0x09,
    "g": 0x0A, "h": 0x0B, "i": 0x0C, "j": 0x0D, "k": 0x0E, "l": 0x0F,
    "m": 0x10, "n": 0x11, "o": 0x12, "p": 0x13, "q": 0x14, "r": 0x15,
    "s": 0x16, "t": 0x17, "u": 0x18, "v": 0x19, "w": 0x1A, "x": 0x1B,
    "y": 0x1C, "z": 0x1D,
    "1": 0x1E, "2": 0x1F, "3": 0x20, "4": 0x21, "5": 0x22,
    "6": 0x23, "7": 0x24, "8": 0x25, "9": 0x26, "0": 0x27,
    "enter": 0x28, "return": 0x28, "esc": 0x29, "escape": 0x29,
    "backspace": 0x2A, "tab": 0x2B, "space": 0x2C,
    "f1": 0x3A, "f2": 0x3B, "f3": 0x3C, "f4": 0x3D, "f5": 0x3E, "f6": 0x3F,
    "f7": 0x40, "f8": 0x41, "f9": 0x42, "f10": 0x43, "f11": 0x44, "f12": 0x45,
    "insert": 0x49, "home": 0x4A, "pageup": 0x4B, "pgup": 0x4B, "delete": 0x4C,
    "end": 0x4D, "pagedown": 0x4E, "pgdn": 0x4E,
    "right": 0x4F, "left": 0x50, "down": 0x51, "up": 0x52,
    "ctrl": 0xE0, "lctrl": 0xE0, "shift": 0xE1, "lshift": 0xE1,
    "alt": 0xE2, "lalt": 0xE2, "rctrl": 0xE4, "rshift": 0xE5, "ralt": 0xE6,
    "-": 0x2D, "=": 0x2E, "[": 0x2F, "]": 0x30, "\\": 0x31, ";": 0x33,
    "'": 0x34, "`": 0x35, ",": 0x36, ".": 0x37, "/": 0x38, "capslock": 0x39,
}


def key_code(name: str) -> int:
    n = str(name or "").strip().lower()
    n = {"escape": "esc", "return": "enter"}.get(n, n)
    code = HID_KEY_MAP.get(n)
    if code is None:
        raise FeiyilaiHidError("unmapped HID key: %r" % (name,))
    return code


def _parse_int(v, default: int) -> int:
    if v is None or v == "":
        return default
    if isinstance(v, int):
        return v
    return int(str(v), 0)


class FeiyilaiHidClient:
    """Direct HID output through Feiyilai box; thread-safe, no local input APIs."""

    def __init__(self, vid=0x3553, pid=0xFC03, index: int = 0, timeout_s: float = 3.0):
        self.vid = _parse_int(vid, 0x3553)
        self.pid = _parse_int(pid, 0xFC03)
        self.index = int(index)
        self.timeout_s = float(timeout_s)
        self.host = "feiyilai"
        self.port = 0
        self._hid = None
        self._lock = threading.Lock()
        self._listeners: list = []
        self._closed = False
        self.product = ""
        self.last_error = ""
        # 发键耗时/异常统计（用于诊断分包延迟或漏键）
        self._stats: dict = {
            "key_writes": 0, "key_ms_sum": 0.0, "key_ms_last": 0.0, "key_ms_max": 0.0,
            "send_input_count": 0, "send_input_events": 0,
            "send_input_ms_last": 0.0, "send_input_ms_max": 0.0,
            "event_ms_max": 0.0, "event_gap_ms_max": 0.0, "errors": 0,
        }

    # ---- lifecycle ----
    def describe(self) -> str:
        return "Feiyilai HID VID=0x%04X PID=0x%04X (%s)" % (self.vid, self.pid, self.product or "hid")

    def connect(self) -> None:
        with self._lock:
            self._closed = False
            if self._hid is not None:
                return
            try:
                from kvm import feiyilai_hid_backend as fh
                hid = fh.HidBackend(self.vid, self.pid, log=lambda *_a, **_kw: None,
                                    index=self.index, handshake=True, read_after_input=False)
                hid.set_absolute(True)
            except Exception as exc:  # noqa: BLE001
                self.last_error = repr(exc)
                raise FeiyilaiHidError("打开飞易来 HID 设备失败: %s" % exc) from exc
            self._hid = hid
            self.product = str(getattr(hid, "product", "") or "")
            self.last_error = ""

    def close(self) -> None:
        self._closed = True
        with self._lock:
            hid, self._hid = self._hid, None
        if hid is not None:
            try:
                hid.close()
            except Exception:  # noqa: BLE001
                pass

    def __enter__(self):
        self.connect()
        return self

    def __exit__(self, *exc):
        self.close()
        return False

    def set_human_listener(self, cb) -> None:
        # Direct HID has no gateway human_active signal; keep API compatibility.
        if cb not in self._listeners:
            self._listeners.append(cb)

    # ---- primitives ----
    def _require(self):
        if self._hid is None:
            if self._closed:
                raise FeiyilaiHidError("HID 已关闭")
            self.connect()
        return self._hid

    def ping(self) -> bool:
        return self._hid is not None

    def send_stats(self) -> dict:
        st = dict(self._stats)
        n = max(1, int(st.get("key_writes", 0)))
        st["key_ms_avg"] = round(float(st.get("key_ms_sum", 0.0)) / n, 3)
        for k in ("key_ms_last", "key_ms_max", "key_ms_sum", "send_input_ms_last",
                  "send_input_ms_max", "event_ms_max", "event_gap_ms_max"):
            st[k] = round(float(st.get(k, 0.0)), 3)
        return st

    def _note_key_ms(self, ms: float) -> None:
        st = self._stats
        st["key_writes"] += 1
        st["key_ms_sum"] += ms
        st["key_ms_last"] = ms
        if ms > st["key_ms_max"]:
            st["key_ms_max"] = ms

    def key_down(self, key: str) -> None:
        code = key_code(key)
        t0 = time.perf_counter()
        try:
            with self._lock:
                self._require().key(code, True)
        except Exception:
            self._stats["errors"] += 1
            raise
        self._note_key_ms((time.perf_counter() - t0) * 1000.0)

    def key_up(self, key: str) -> None:
        code = key_code(key)
        t0 = time.perf_counter()
        try:
            with self._lock:
                self._require().key(code, False)
        except Exception:
            self._stats["errors"] += 1
            raise
        self._note_key_ms((time.perf_counter() - t0) * 1000.0)

    def press(self, key: str, duration_ms: int = 60) -> None:
        self.key_down(key)
        try:
            time.sleep(max(0, duration_ms) / 1000.0)
        finally:
            self.key_up(key)

    def move_abs(self, x: int, y: int, width: int, height: int) -> None:
        with self._lock:
            self._require().move_abs(int(x), int(y), int(width), int(height))

    def mouse_down(self, button: str = "left") -> None:
        b = str(button or "left").lower()
        if b not in ("left", "right", "middle"):
            b = "left"
        with self._lock:
            self._require().button(b, True)

    def mouse_up(self, button: str = "left") -> None:
        b = str(button or "left").lower()
        if b not in ("left", "right", "middle"):
            b = "left"
        with self._lock:
            self._require().button(b, False)

    def click(self, button: str = "left", x: int | None = None, y: int | None = None,
              width: int | None = None, height: int | None = None, hold_ms: int = 30) -> None:
        if x is not None and y is not None and width and height:
            self.move_abs(int(x), int(y), int(width), int(height))
        self.mouse_down(button)
        try:
            time.sleep(max(0, int(hold_ms)) / 1000.0)
        finally:
            self.mouse_up(button)

    def release_all(self) -> None:
        with self._lock:
            hid = self._hid
            if hid is None:
                return
            hid.release_all()

    def send_input(self, events: list[dict]) -> None:
        """Execute an atomic event array (key_down/key_up/mouse_*/move_abs/sleep_ms).

        飞易来后端实际是逐条 WriteFile(USB 报文)，并非硬件级原子；这里记录每个事件耗时、
        相邻写报文间隔和异常数，供跳台诊断确认是否存在分包延迟/漏键。
        """
        t_all = time.perf_counter()
        ev_max = 0.0
        gap_max = 0.0
        prev_end = None
        n_ev = 0
        try:
            with self._lock:
                hid = self._require()
                for ev in events or []:
                    if not isinstance(ev, dict):
                        continue
                    if "sleep_ms" in ev:
                        time.sleep(max(0, int(ev.get("sleep_ms", 0))) / 1000.0)
                        prev_end = None
                        continue
                    t_ev = time.perf_counter()
                    if prev_end is not None:
                        gap_ms = (t_ev - prev_end) * 1000.0
                        if gap_ms > gap_max:
                            gap_max = gap_ms
                    op = ev.get("op")
                    if op == "key_down":
                        hid.key(key_code(ev.get("key")), True)
                    elif op == "key_up":
                        hid.key(key_code(ev.get("key")), False)
                    elif op == "move_abs":
                        hid.move_abs(int(ev.get("x", 0)), int(ev.get("y", 0)),
                                     int(ev.get("width", 0)), int(ev.get("height", 0)))
                    elif op == "mouse_down":
                        hid.button(str(ev.get("button", "left")), True)
                    elif op == "mouse_up":
                        hid.button(str(ev.get("button", "left")), False)
                    elif op == "release_all":
                        hid.release_all()
                    ev_ms = (time.perf_counter() - t_ev) * 1000.0
                    if ev_ms > ev_max:
                        ev_max = ev_ms
                    prev_end = time.perf_counter()
                    n_ev += 1
        except Exception:
            self._stats["errors"] += 1
            raise
        total_ms = (time.perf_counter() - t_all) * 1000.0
        st = self._stats
        st["send_input_count"] += 1
        st["send_input_events"] += n_ev
        st["send_input_ms_last"] = total_ms
        if total_ms > st["send_input_ms_max"]:
            st["send_input_ms_max"] = total_ms
        if ev_max > st["event_ms_max"]:
            st["event_ms_max"] = ev_max
        if gap_max > st["event_gap_ms_max"]:
            st["event_gap_ms_max"] = gap_max
