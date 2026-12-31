"""本机 Windows 窗口绑定 + 本地键鼠输入后端。

与飞易来硬件 HID 模式并列的第二种输入模式：
  - 自动按标题关键词查找并绑定游戏窗口句柄（HWND）；
  - 使用 Win32 SendInput 向本机窗口发送扫描码键盘事件与鼠标事件；
  - 暴露与 KvmHidClient / FeiyilaiHidClient 相同的高层接口：
    connect/close/key_down/key_up/press/release_all/send_input/move_abs/mouse_down/
    mouse_up/click/set_human_listener/send_stats/status。
"""
from __future__ import annotations

import ctypes
import os
import threading
import time
from typing import Any, Callable, Optional

IS_WINDOWS = os.name == "nt"
if IS_WINDOWS:
    import ctypes.wintypes as wt
    user32 = ctypes.windll.user32
    kernel32 = ctypes.windll.kernel32
else:  # pragma: no cover - 仅 Windows 实机使用
    wt = None
    user32 = None
    kernel32 = None


class LocalWindowError(RuntimeError):
    pass


# ------------------------------------------------------------------ Win32 常量
INPUT_MOUSE = 0
INPUT_KEYBOARD = 1
KEYEVENTF_EXTENDEDKEY = 0x0001
KEYEVENTF_KEYUP = 0x0002
KEYEVENTF_SCANCODE = 0x0008
MOUSEEVENTF_MOVE = 0x0001
MOUSEEVENTF_LEFTDOWN = 0x0002
MOUSEEVENTF_LEFTUP = 0x0004
MOUSEEVENTF_RIGHTDOWN = 0x0008
MOUSEEVENTF_RIGHTUP = 0x0010
MOUSEEVENTF_MIDDLEDOWN = 0x0020
MOUSEEVENTF_MIDDLEUP = 0x0040
MOUSEEVENTF_ABSOLUTE = 0x8000
SW_RESTORE = 9
SM_XVIRTUALSCREEN = 76
SM_YVIRTUALSCREEN = 77
SM_CXVIRTUALSCREEN = 78
SM_CYVIRTUALSCREEN = 79

MAPVK_VK_TO_VSC = 0

# 逻辑按键名 -> Windows 虚拟键码
VK_MAP: dict[str, int] = {
    "left": 0x25, "up": 0x26, "right": 0x27, "down": 0x28,
    "space": 0x20, "enter": 0x0D, "esc": 0x1B, "escape": 0x1B, "tab": 0x09,
    "shift": 0x10, "ctrl": 0x11, "control": 0x11, "alt": 0x12,
    "pgup": 0x21, "pageup": 0x21, "pgdn": 0x22, "pagedown": 0x22,
    "home": 0x24, "end": 0x23, "insert": 0x2D, "delete": 0x2E,
    "backspace": 0x08, "capslock": 0x14,
}
EXTENDED_VKS = {0x25, 0x26, 0x27, 0x28, 0x21, 0x22, 0x23, 0x24, 0x2D, 0x2E,
                 0x2C, 0x90, 0xA3, 0xA5}
for _i in range(1, 13):
    VK_MAP["f%d" % _i] = 0x6F + _i   # F1=0x70 ... F12=0x7B

ULONG_PTR = ctypes.c_size_t if IS_WINDOWS else ctypes.c_size_t

if IS_WINDOWS:
    class MOUSEINPUT(ctypes.Structure):
        _fields_ = [("dx", wt.LONG), ("dy", wt.LONG), ("mouseData", wt.DWORD),
                    ("dwFlags", wt.DWORD), ("time", wt.DWORD), ("dwExtraInfo", ULONG_PTR)]

    class KEYBDINPUT(ctypes.Structure):
        _fields_ = [("wVk", wt.WORD), ("wScan", wt.WORD), ("dwFlags", wt.DWORD),
                    ("time", wt.DWORD), ("dwExtraInfo", ULONG_PTR)]

    class HARDWAREINPUT(ctypes.Structure):
        _fields_ = [("uMsg", wt.DWORD), ("wParamL", wt.WORD), ("wParamH", wt.WORD)]

    class _INPUTUNION(ctypes.Union):
        _fields_ = [("mi", MOUSEINPUT), ("ki", KEYBDINPUT), ("hi", HARDWAREINPUT)]

    class INPUT(ctypes.Structure):
        _fields_ = [("type", wt.DWORD), ("union", _INPUTUNION)]

    WNDENUMPROC = ctypes.WINFUNCTYPE(wt.BOOL, wt.HWND, wt.LPARAM)
    try:
        user32.SendInput.argtypes = [wt.UINT, ctypes.POINTER(INPUT), ctypes.c_int]
        user32.SendInput.restype = wt.UINT
        user32.GetWindowTextW.argtypes = [wt.HWND, wt.LPWSTR, ctypes.c_int]
        user32.GetWindowTextW.restype = ctypes.c_int
        user32.GetClassNameW.argtypes = [wt.HWND, wt.LPWSTR, ctypes.c_int]
        user32.GetClassNameW.restype = ctypes.c_int
        user32.GetWindowTextLengthW.argtypes = [wt.HWND]
        user32.GetWindowTextLengthW.restype = ctypes.c_int
        user32.IsWindowVisible.argtypes = [wt.HWND]
        user32.IsWindowVisible.restype = wt.BOOL
        user32.IsWindow.argtypes = [wt.HWND]
        user32.IsWindow.restype = wt.BOOL
        user32.IsIconic.argtypes = [wt.HWND]
        user32.IsIconic.restype = wt.BOOL
        user32.ShowWindow.argtypes = [wt.HWND, ctypes.c_int]
        user32.ShowWindow.restype = wt.BOOL
        user32.SetForegroundWindow.argtypes = [wt.HWND]
        user32.SetForegroundWindow.restype = wt.BOOL
        user32.BringWindowToTop.argtypes = [wt.HWND]
        user32.BringWindowToTop.restype = wt.BOOL
        user32.GetForegroundWindow.argtypes = []
        user32.GetForegroundWindow.restype = wt.HWND
        user32.GetWindowThreadProcessId.argtypes = [wt.HWND, ctypes.POINTER(wt.DWORD)]
        user32.GetWindowThreadProcessId.restype = wt.DWORD
        kernel32.GetCurrentThreadId.argtypes = []
        kernel32.GetCurrentThreadId.restype = wt.DWORD
        user32.AttachThreadInput.argtypes = [wt.DWORD, wt.DWORD, wt.BOOL]
        user32.AttachThreadInput.restype = wt.BOOL
        user32.GetWindowRect.argtypes = [wt.HWND, ctypes.POINTER(wt.RECT)]
        user32.GetWindowRect.restype = wt.BOOL
        user32.GetClientRect.argtypes = [wt.HWND, ctypes.POINTER(wt.RECT)]
        user32.GetClientRect.restype = wt.BOOL
        user32.ClientToScreen.argtypes = [wt.HWND, ctypes.POINTER(wt.POINT)]
        user32.ClientToScreen.restype = wt.BOOL
        user32.MapVirtualKeyW.argtypes = [wt.UINT, wt.UINT]
        user32.MapVirtualKeyW.restype = wt.UINT
        user32.VkKeyScanW.argtypes = [wt.WCHAR]
        user32.VkKeyScanW.restype = ctypes.c_short
        user32.GetSystemMetrics.argtypes = [ctypes.c_int]
        user32.GetSystemMetrics.restype = ctypes.c_int
    except Exception:  # noqa: BLE001
        pass


def resolve_vk(key: str) -> int:
    """把逻辑按键名/单字符解析为 Windows 虚拟键码。"""
    k = str(key or "").strip().lower()
    if not k:
        raise LocalWindowError("empty key")
    if k in VK_MAP:
        return int(VK_MAP[k])
    if len(k) == 1:
        ch = k.upper()
        if "A" <= ch <= "Z":
            return ord(ch)
        if "0" <= ch <= "9":
            return ord(ch)
        if IS_WINDOWS:
            res = int(user32.VkKeyScanW(ch))
            if res != -1:
                return res & 0xFF
    raise LocalWindowError("unknown key: %s" % key)


def _win_text(fn, hwnd, buf_len: int = 512) -> str:
    try:
        buf = ctypes.create_unicode_buffer(buf_len)
        n = fn(hwnd, buf, buf_len)
        if n <= 0:
            return ""
        return str(buf.value)
    except Exception:  # noqa: BLE001
        return ""


def get_window_title(hwnd: int) -> str:
    if not IS_WINDOWS or not hwnd:
        return ""
    return _win_text(user32.GetWindowTextW, hwnd)


def get_window_class(hwnd: int) -> str:
    if not IS_WINDOWS or not hwnd:
        return ""
    return _win_text(user32.GetClassNameW, hwnd)


def get_window_pid(hwnd: int) -> int:
    if not IS_WINDOWS or not hwnd:
        return 0
    pid = wt.DWORD(0)
    try:
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        return int(pid.value)
    except Exception:  # noqa: BLE001
        return 0


def get_window_rect(hwnd: int) -> Optional[tuple[int, int, int, int]]:
    if not IS_WINDOWS or not hwnd:
        return None
    rc = wt.RECT()
    try:
        if not user32.GetWindowRect(hwnd, ctypes.byref(rc)):
            return None
        return int(rc.left), int(rc.top), int(rc.right), int(rc.bottom)
    except Exception:  # noqa: BLE001
        return None


def get_client_rect_screen(hwnd: int) -> Optional[tuple[int, int, int, int]]:
    if not IS_WINDOWS or not hwnd:
        return None
    rc = wt.RECT()
    pt = wt.POINT(0, 0)
    try:
        if not user32.GetClientRect(hwnd, ctypes.byref(rc)):
            return None
        if not user32.ClientToScreen(hwnd, ctypes.byref(pt)):
            return None
        return int(pt.x), int(pt.y), int(pt.x + rc.right), int(pt.y + rc.bottom)
    except Exception:  # noqa: BLE001
        return None


def enum_visible_windows() -> list[dict]:
    """枚举所有可见窗口的基本信息。"""
    out: list[dict] = []
    if not IS_WINDOWS:
        return out

    def _cb(hwnd, _lparam):
        try:
            if not user32.IsWindowVisible(hwnd):
                return True
            title = get_window_title(hwnd)
            if not title:
                return True
            rect = get_window_rect(hwnd) or (0, 0, 0, 0)
            area = max(0, rect[2] - rect[0]) * max(0, rect[3] - rect[1])
            out.append({
                "hwnd": int(hwnd), "title": title, "cls": get_window_class(hwnd),
                "pid": get_window_pid(hwnd), "rect": list(rect), "area": int(area),
                "foreground": bool(hwnd == user32.GetForegroundWindow()),
            })
        except Exception:  # noqa: BLE001
            pass
        return True

    try:
        user32.EnumWindows(WNDENUMPROC(_cb), 0)
    except Exception:  # noqa: BLE001
        pass
    return out


def find_window_by_keywords(keywords: list[str], class_contains: str = "",
                           windows: Optional[list[dict]] = None) -> Optional[dict]:
    """按标题关键词（不区分大小写）查找可见游戏窗口；优先前台，其次面积最大。"""
    kws = [str(k).strip().lower() for k in (keywords or []) if str(k).strip()]
    cc = str(class_contains or "").strip().lower()
    wins = windows if windows is not None else enum_visible_windows()
    cands = []
    for w in wins:
        title = str(w.get("title", "")).lower()
        cls = str(w.get("cls", "")).lower()
        if cc and cc not in cls:
            continue
        if kws and not any(k in title for k in kws):
            continue
        cands.append(w)
    if not cands:
        return None
    cands.sort(key=lambda w: (1 if w.get("foreground") else 0, int(w.get("area", 0))), reverse=True)
    return cands[0]


class LocalWindowHidClient:
    """本机窗口绑定 + 本地键鼠输入（SendInput 扫描码）。"""

    def __init__(self, cfg: dict | None = None, keywords: list[str] | None = None):
        cfg = dict(cfg or {})
        self.keywords = [str(k) for k in (keywords or cfg.get("title_keywords") or ["冒险岛怀旧服", "冒险岛"])]
        self.class_contains = str(cfg.get("class_contains", "") or "")
        self.focus_on_input = bool(cfg.get("focus_on_input", True))
        self.require_foreground = bool(cfg.get("require_foreground", False))
        self.mouse_mode = "absolute"
        self.hwnd: Optional[int] = None
        self.window_title = ""
        self.window_class = ""
        self.last_error = ""
        self.human_active = False
        self._listeners: list[Callable[[bool], None]] = []
        self._lock = threading.RLock()
        self._down_keys: set[str] = set()
        self._down_buttons: set[str] = set()
        self._closed = False
        self._stats = {
            "key_writes": 0, "key_ms_sum": 0.0, "key_ms_last": 0.0, "key_ms_max": 0.0,
            "send_input_count": 0, "send_input_events": 0,
            "send_input_ms_last": 0.0, "send_input_ms_max": 0.0,
            "event_ms_max": 0.0, "event_gap_ms_max": 0.0, "errors": 0,
            "focus_calls": 0, "rebinds": 0,
        }

    # ------------------------------------------------------------ lifecycle
    def connect(self) -> None:
        self._closed = False
        self.bind_window()
        if self.hwnd is None:
            self.last_error = "未找到匹配窗口: %s" % ",".join(self.keywords)

    def close(self) -> None:
        self._closed = True
        try:
            self.release_all()
        except Exception:  # noqa: BLE001
            pass
        self.hwnd = None

    def set_human_listener(self, fn: Callable[[bool], None] | None) -> None:
        self._listeners = [fn] if fn else []

    def set_mouse_mode(self, mode: str) -> None:
        self.mouse_mode = str(mode or "absolute")

    def bind_window(self, keywords: list[str] | None = None) -> dict:
        """重新按标题关键词自动绑定本机窗口。"""
        if keywords:
            self.keywords = [str(k) for k in keywords]
        if not IS_WINDOWS:
            self.last_error = "local_window 仅支持 Windows"
            return self.window_info()
        w = find_window_by_keywords(self.keywords, self.class_contains)
        if w is None:
            self.hwnd = None
            self.window_title = ""
            self.window_class = ""
            self.last_error = "未找到匹配窗口: %s" % ",".join(self.keywords)
            return self.window_info()
        self.hwnd = int(w["hwnd"])
        self.window_title = str(w.get("title", ""))
        self.window_class = str(w.get("cls", ""))
        self.last_error = ""
        self._stats["rebinds"] += 1
        return self.window_info()

    def window_info(self) -> dict:
        hwnd = self.hwnd
        alive = bool(IS_WINDOWS and hwnd and user32.IsWindow(hwnd))
        rect = get_window_rect(hwnd) if alive else None
        client = get_client_rect_screen(hwnd) if alive else None
        fg = bool(IS_WINDOWS and alive and user32.GetForegroundWindow() == hwnd)
        return {
            "bound": alive,
            "hwnd": int(hwnd) if alive else None,
            "title": self.window_title if alive else "",
            "class": self.window_class if alive else "",
            "pid": get_window_pid(hwnd) if alive else 0,
            "rect": list(rect) if rect else None,
            "client_rect": list(client) if client else None,
            "foreground": fg,
            "keywords": list(self.keywords),
        }

    def status(self) -> dict:
        info = self.window_info()
        out = {
            "mode": "local_window",
            "backend": "local_window",
            "connected": bool(info["bound"]),
            "bound": bool(info["bound"]),
            "last_error": self.last_error,
            "window": info,
            "human_active": False,
        }
        out.update(self.send_stats())
        return out

    # ------------------------------------------------------------ internal
    def _send_stats(self) -> dict:
        return self._stats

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

    def _ensure_window(self) -> int:
        if self.hwnd and IS_WINDOWS and user32.IsWindow(self.hwnd):
            return int(self.hwnd)
        # 窗口失效时自动重新绑定
        self.bind_window()
        if not self.hwnd:
            raise LocalWindowError(self.last_error or "local window not bound")
        return int(self.hwnd)

    def _force_foreground(self, hwnd: int) -> bool:
        if not IS_WINDOWS:
            return False
        try:
            if user32.GetForegroundWindow() == hwnd:
                return True
            self._stats["focus_calls"] += 1
            if user32.IsIconic(hwnd):
                user32.ShowWindow(hwnd, SW_RESTORE)
            fg = user32.GetForegroundWindow()
            cur_tid = kernel32.GetCurrentThreadId()
            fg_tid = user32.GetWindowThreadProcessId(fg, None) if fg else 0
            attached = False
            if fg_tid and fg_tid != cur_tid:
                attached = bool(user32.AttachThreadInput(cur_tid, fg_tid, True))
            try:
                user32.BringWindowToTop(hwnd)
                user32.SetForegroundWindow(hwnd)
            finally:
                if attached:
                    try:
                        user32.AttachThreadInput(cur_tid, fg_tid, False)
                    except Exception:  # noqa: BLE001
                        pass
            time.sleep(0.01)
            return bool(user32.GetForegroundWindow() == hwnd)
        except Exception as exc:  # noqa: BLE001
            self.last_error = "focus failed: %r" % (exc,)
            return False

    def _prepare_input(self) -> int:
        hwnd = self._ensure_window()
        if self.focus_on_input:
            ok = self._force_foreground(hwnd)
            if not ok:
                msg = "无法将绑定窗口切到前台 (hwnd=%s)" % hwnd
                self.last_error = msg
                if self.require_foreground:
                    raise LocalWindowError(msg)
        return hwnd

    def _send_key_event(self, vk: int, down: bool) -> bool:
        if not IS_WINDOWS:
            raise LocalWindowError("local_window 仅支持 Windows")
        scan = int(user32.MapVirtualKeyW(int(vk), MAPVK_VK_TO_VSC)) & 0xFF
        flags = KEYEVENTF_SCANCODE
        if not down:
            flags |= KEYEVENTF_KEYUP
        if int(vk) in EXTENDED_VKS:
            flags |= KEYEVENTF_EXTENDEDKEY
        inp = INPUT(type=INPUT_KEYBOARD)
        inp.union.ki = KEYBDINPUT(wVk=0 if scan else int(vk), wScan=scan, dwFlags=flags,
                                  time=0, dwExtraInfo=0)
        sent = user32.SendInput(1, ctypes.byref(inp), ctypes.sizeof(INPUT))
        if int(sent) != 1:
            self._stats["errors"] += 1
            self.last_error = "SendInput key failed vk=0x%02X" % int(vk)
            return False
        return True

    def _send_mouse_event(self, flags: int, dx: int = 0, dy: int = 0,
                          mouse_data: int = 0) -> bool:
        if not IS_WINDOWS:
            raise LocalWindowError("local_window 仅支持 Windows")
        inp = INPUT(type=INPUT_MOUSE)
        inp.union.mi = MOUSEINPUT(dx=int(dx), dy=int(dy), mouseData=int(mouse_data),
                                  dwFlags=int(flags), time=0, dwExtraInfo=0)
        sent = user32.SendInput(1, ctypes.byref(inp), ctypes.sizeof(INPUT))
        if int(sent) != 1:
            self._stats["errors"] += 1
            self.last_error = "SendInput mouse failed flags=0x%X" % int(flags)
            return False
        return True

    def _key_down_locked(self, key: str) -> bool:
        vk = resolve_vk(key)
        t0 = time.perf_counter()
        ok = self._send_key_event(vk, True)
        self._note_key_ms((time.perf_counter() - t0) * 1000.0)
        if ok:
            self._down_keys.add(str(key))
        return ok

    def _key_up_locked(self, key: str) -> bool:
        vk = resolve_vk(key)
        t0 = time.perf_counter()
        ok = self._send_key_event(vk, False)
        self._note_key_ms((time.perf_counter() - t0) * 1000.0)
        self._down_keys.discard(str(key))
        return ok

    # ------------------------------------------------------------- public
    def key_down(self, key: str) -> None:
        with self._lock:
            self._prepare_input()
            if not self._key_down_locked(key):
                raise LocalWindowError(self.last_error or "key_down failed")

    def key_up(self, key: str) -> None:
        with self._lock:
            # 抬起键不需要强制抢焦点，避免把窗口切走后键卡住
            vk = resolve_vk(key)
            t0 = time.perf_counter()
            ok = self._send_key_event(vk, False)
            self._note_key_ms((time.perf_counter() - t0) * 1000.0)
            self._down_keys.discard(str(key))
            if not ok:
                raise LocalWindowError(self.last_error or "key_up failed")

    def press(self, key: str, duration_ms: int = 60) -> None:
        self.key_down(key)
        try:
            time.sleep(max(0, duration_ms) / 1000.0)
        finally:
            self.key_up(key)

    def release_all(self) -> None:
        with self._lock:
            for k in list(self._down_keys):
                try:
                    self._send_key_event(resolve_vk(k), False)
                except Exception:  # noqa: BLE001
                    pass
                self._down_keys.discard(k)
            for b in list(self._down_buttons):
                flags = {
                    "left": MOUSEEVENTF_LEFTUP,
                    "right": MOUSEEVENTF_RIGHTUP,
                    "middle": MOUSEEVENTF_MIDDLEUP,
                }.get(str(b).lower(), MOUSEEVENTF_LEFTUP)
                try:
                    self._send_mouse_event(flags)
                except Exception:  # noqa: BLE001
                    pass
                self._down_buttons.discard(b)

    def _mouse_button_flags(self, button: str) -> tuple[int, int]:
        b = str(button or "left").lower()
        if b == "right":
            return MOUSEEVENTF_RIGHTDOWN, MOUSEEVENTF_RIGHTUP
        if b == "middle":
            return MOUSEEVENTF_MIDDLEDOWN, MOUSEEVENTF_MIDDLEUP
        return MOUSEEVENTF_LEFTDOWN, MOUSEEVENTF_LEFTUP

    def mouse_down(self, button: str = "left") -> None:
        with self._lock:
            self._prepare_input()
            dn, _up = self._mouse_button_flags(button)
            if not self._send_mouse_event(dn):
                raise LocalWindowError(self.last_error or "mouse_down failed")
            self._down_buttons.add(str(button or "left").lower())

    def mouse_up(self, button: str = "left") -> None:
        with self._lock:
            _dn, up = self._mouse_button_flags(button)
            if not self._send_mouse_event(up):
                raise LocalWindowError(self.last_error or "mouse_up failed")
            self._down_buttons.discard(str(button or "left").lower())

    def move_abs(self, x: int, y: int, width: int, height: int, noreply: bool = False) -> None:
        """把给定逻辑坐标 (x,y)/(width,height) 映射到绑定窗口客户区屏幕坐标。"""
        with self._lock:
            hwnd = self._prepare_input()
            cl = get_client_rect_screen(hwnd)
            if cl is None:
                raise LocalWindowError("无法获取绑定窗口客户区")
            cw = max(1, cl[2] - cl[0])
            ch = max(1, cl[3] - cl[1])
            lw = max(1, int(width or cw))
            lh = max(1, int(height or ch))
            fx = max(0.0, min(1.0, float(x) / float(lw)))
            fy = max(0.0, min(1.0, float(y) / float(lh)))
            sx = int(round(cl[0] + fx * max(0, cw - 1)))
            sy = int(round(cl[1] + fy * max(0, ch - 1)))
            vx = int(user32.GetSystemMetrics(SM_XVIRTUALSCREEN))
            vy = int(user32.GetSystemMetrics(SM_YVIRTUALSCREEN))
            vw = max(1, int(user32.GetSystemMetrics(SM_CXVIRTUALSCREEN)))
            vh = max(1, int(user32.GetSystemMetrics(SM_CYVIRTUALSCREEN)))
            nx = int(round((sx - vx) * 65535.0 / max(1, vw - 1)))
            ny = int(round((sy - vy) * 65535.0 / max(1, vh - 1)))
            nx = max(0, min(65535, nx))
            ny = max(0, min(65535, ny))
            if not self._send_mouse_event(MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE, nx, ny):
                raise LocalWindowError(self.last_error or "move_abs failed")

    def click(self, button: str = "left", x: int | None = None, y: int | None = None,
              width: int | None = None, height: int | None = None, hold_ms: int = 30) -> None:
        if x is not None and y is not None:
            self.move_abs(int(x), int(y), int(width or 1), int(height or 1))
        self.mouse_down(button)
        try:
            time.sleep(max(0, int(hold_ms)) / 1000.0)
        finally:
            self.mouse_up(button)

    def send_input(self, events: list[dict]) -> None:
        """顺序执行事件数组（键盘/鼠标/sleep_ms），语义与飞易来 send_input 一致。"""
        t_all = time.perf_counter()
        ev_max = 0.0
        gap_max = 0.0
        prev_end = None
        n_ev = 0
        try:
            with self._lock:
                active_events = [e for e in (events or [])
                                 if isinstance(e, dict) and "sleep_ms" not in e]
                prepared = False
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
                    if not prepared and active_events:
                        self._prepare_input()
                        prepared = True
                    op = ev.get("op")
                    if op == "key_down":
                        if not self._key_down_locked(str(ev.get("key"))):
                            raise LocalWindowError(self.last_error or "key_down failed")
                    elif op == "key_up":
                        if not self._key_up_locked(str(ev.get("key"))):
                            raise LocalWindowError(self.last_error or "key_up failed")
                    elif op == "release_all":
                        self.release_all()
                    elif op == "move_abs":
                        self.move_abs(int(ev.get("x", 0)), int(ev.get("y", 0)),
                                      int(ev.get("width", 0)), int(ev.get("height", 0)))
                    elif op == "mouse_down":
                        dn, _up = self._mouse_button_flags(str(ev.get("button", "left")))
                        if not self._send_mouse_event(dn):
                            raise LocalWindowError(self.last_error or "mouse_down failed")
                        self._down_buttons.add(str(ev.get("button", "left")).lower())
                    elif op == "mouse_up":
                        _dn, up = self._mouse_button_flags(str(ev.get("button", "left")))
                        if not self._send_mouse_event(up):
                            raise LocalWindowError(self.last_error or "mouse_up failed")
                        self._down_buttons.discard(str(ev.get("button", "left")).lower())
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
