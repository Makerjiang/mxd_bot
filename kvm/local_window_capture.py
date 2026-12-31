"""单机模式：直接采集本机绑定的游戏窗口画面（无需采集卡）。

与 DirectCaptureGrabber / KvmFrameGrabber 保持相同接口，RuntimeEngine 可直接复用。
采集优先使用 PrintWindow(PW_CLIENTONLY|PW_RENDERFULLCONTENT)，失败或全黑时回退
窗口 DC BitBlt / 屏幕客户区 BitBlt。
"""
from __future__ import annotations

import ctypes
import threading
import time
from typing import Optional

import cv2
import numpy as np

from kvm.local_window_client import (
    IS_WINDOWS, LocalWindowError, find_window_by_keywords,
    get_client_rect_screen, get_window_pid, get_window_rect,
)

if IS_WINDOWS:
    import ctypes.wintypes as wt
    user32 = ctypes.windll.user32
    gdi32 = ctypes.windll.gdi32
else:  # pragma: no cover
    wt = None
    user32 = None
    gdi32 = None

SRCCOPY = 0x00CC0020
CAPTUREBLT = 0x40000000
PW_CLIENTONLY = 0x00000001
PW_RENDERFULLCONTENT = 0x00000002
DIB_RGB_COLORS = 0
BI_RGB = 0

if IS_WINDOWS:
    HANDLE = ctypes.c_void_p
    HDC = ctypes.c_void_p
    HBITMAP = ctypes.c_void_p
    HGDIOBJ = ctypes.c_void_p

    class BITMAPINFOHEADER(ctypes.Structure):
        _fields_ = [
            ("biSize", wt.DWORD), ("biWidth", wt.LONG), ("biHeight", wt.LONG),
            ("biPlanes", wt.WORD), ("biBitCount", wt.WORD),
            ("biCompression", wt.DWORD), ("biSizeImage", wt.DWORD),
            ("biXPelsPerMeter", wt.LONG), ("biYPelsPerMeter", wt.LONG),
            ("biClrUsed", wt.DWORD), ("biClrImportant", wt.DWORD),
        ]

    class BITMAPINFO(ctypes.Structure):
        _fields_ = [("bmiHeader", BITMAPINFOHEADER), ("bmiColors", wt.DWORD * 3)]

    try:
        user32.GetDC.argtypes = [wt.HWND]
        user32.GetDC.restype = HDC
        user32.ReleaseDC.argtypes = [wt.HWND, HDC]
        user32.ReleaseDC.restype = ctypes.c_int
        user32.PrintWindow.argtypes = [wt.HWND, HDC, wt.UINT]
        user32.PrintWindow.restype = wt.BOOL
        user32.GetClientRect.argtypes = [wt.HWND, ctypes.POINTER(wt.RECT)]
        user32.GetClientRect.restype = wt.BOOL
        gdi32.CreateCompatibleDC.argtypes = [HDC]
        gdi32.CreateCompatibleDC.restype = HDC
        gdi32.DeleteDC.argtypes = [HDC]
        gdi32.DeleteDC.restype = wt.BOOL
        gdi32.CreateCompatibleBitmap.argtypes = [HDC, ctypes.c_int, ctypes.c_int]
        gdi32.CreateCompatibleBitmap.restype = HBITMAP
        gdi32.SelectObject.argtypes = [HDC, HGDIOBJ]
        gdi32.SelectObject.restype = HGDIOBJ
        gdi32.DeleteObject.argtypes = [HGDIOBJ]
        gdi32.DeleteObject.restype = wt.BOOL
        gdi32.BitBlt.argtypes = [HDC, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                 HDC, ctypes.c_int, ctypes.c_int, wt.DWORD]
        gdi32.BitBlt.restype = wt.BOOL
        gdi32.GetDIBits.argtypes = [HDC, HBITMAP, wt.UINT, wt.UINT, ctypes.c_void_p,
                                    ctypes.POINTER(BITMAPINFO), wt.UINT]
        gdi32.GetDIBits.restype = ctypes.c_int
    except Exception:  # noqa: BLE001
        pass


def _is_blank(frame: Optional[np.ndarray]) -> bool:
    if frame is None or frame.size == 0:
        return True
    try:
        return float(frame.std()) < 0.8 and float(frame.mean()) < 4.0
    except Exception:  # noqa: BLE001
        return True


def _read_dib(mem_dc, hbmp, w: int, h: int) -> Optional[np.ndarray]:
    bmi = BITMAPINFO()
    bmi.bmiHeader.biSize = ctypes.sizeof(BITMAPINFOHEADER)
    bmi.bmiHeader.biWidth = int(w)
    bmi.bmiHeader.biHeight = -int(h)
    bmi.bmiHeader.biPlanes = 1
    bmi.bmiHeader.biBitCount = 32
    bmi.bmiHeader.biCompression = BI_RGB
    buf = (ctypes.c_ubyte * (w * h * 4))()
    lines = gdi32.GetDIBits(mem_dc, hbmp, 0, int(h), ctypes.cast(buf, ctypes.c_void_p),
                            ctypes.byref(bmi), DIB_RGB_COLORS)
    if int(lines) <= 0:
        return None
    arr = np.frombuffer(buf, dtype=np.uint8).reshape(h, w, 4)
    return arr[:, :, :3].copy()


def _grab_window_frame(hwnd: int, black_fallback: bool = True,
                       method: str = "auto") -> np.ndarray:
    """抓取绑定窗口客户区，返回 BGR ndarray。"""
    if not IS_WINDOWS:
        raise LocalWindowError("local_window 采集仅支持 Windows")
    if not hwnd or not user32.IsWindow(hwnd):
        raise LocalWindowError("绑定窗口句柄无效")
    rc = wt.RECT()
    if not user32.GetClientRect(hwnd, ctypes.byref(rc)):
        raise LocalWindowError("无法获取窗口客户区大小")
    w = int(rc.right - rc.left)
    h = int(rc.bottom - rc.top)
    if w <= 0 or h <= 0:
        raise LocalWindowError("窗口客户区尺寸为 0")
    if w > 7680 or h > 4320:
        raise LocalWindowError("窗口客户区尺寸异常: %dx%d" % (w, h))

    src_dc = None
    scr_dc = None
    mem_dc = None
    bmp = None
    old_obj = None
    try:
        src_dc = user32.GetDC(hwnd)
        if not src_dc:
            raise LocalWindowError("GetDC(window) 失败")
        mem_dc = gdi32.CreateCompatibleDC(src_dc)
        bmp = gdi32.CreateCompatibleBitmap(src_dc, w, h)
        if not mem_dc or not bmp:
            raise LocalWindowError("创建 GDI 位图失败")
        old_obj = gdi32.SelectObject(mem_dc, bmp)

        meth = str(method or "auto").lower()
        drew = False
        if meth in ("auto", "printwindow", "print"):
            flags = PW_CLIENTONLY | PW_RENDERFULLCONTENT
            ok = user32.PrintWindow(hwnd, mem_dc, flags)
            if ok:
                drew = True
            if meth == "printwindow" and not ok:
                ok2 = user32.PrintWindow(hwnd, mem_dc, PW_CLIENTONLY)
                drew = bool(ok2)
        frame = _read_dib(mem_dc, bmp, w, h)

        if (not drew or _is_blank(frame)) and meth in ("auto", "bitblt", "windowdc"):
            ok = gdi32.BitBlt(mem_dc, 0, 0, w, h, src_dc, 0, 0, SRCCOPY | CAPTUREBLT)
            if ok:
                frame2 = _read_dib(mem_dc, bmp, w, h)
                if not _is_blank(frame2) or _is_blank(frame):
                    frame = frame2
                    drew = True

        if _is_blank(frame) and black_fallback and meth == "auto":
            cl = get_client_rect_screen(hwnd)
            if cl is not None:
                cw = max(1, cl[2] - cl[0])
                ch = max(1, cl[3] - cl[1])
                scr_dc = user32.GetDC(0)
                if scr_dc:
                    ok = gdi32.BitBlt(mem_dc, 0, 0, min(w, cw), min(h, ch),
                                      scr_dc, cl[0], cl[1], SRCCOPY | CAPTUREBLT)
                    if ok:
                        frame_s = _read_dib(mem_dc, bmp, w, h)
                        if not _is_blank(frame_s):
                            frame = frame_s
        if frame is None or frame.size == 0:
            raise LocalWindowError("窗口画面抓取失败")
        return frame
    finally:
        if mem_dc and old_obj:
            try:
                gdi32.SelectObject(mem_dc, old_obj)
            except Exception:  # noqa: BLE001
                pass
        if bmp:
            try:
                gdi32.DeleteObject(bmp)
            except Exception:  # noqa: BLE001
                pass
        if mem_dc:
            try:
                gdi32.DeleteDC(mem_dc)
            except Exception:  # noqa: BLE001
                pass
        if src_dc:
            try:
                user32.ReleaseDC(hwnd, src_dc)
            except Exception:  # noqa: BLE001
                pass
        if scr_dc:
            try:
                user32.ReleaseDC(0, scr_dc)
            except Exception:  # noqa: BLE001
                pass


class LocalWindowGrabber:
    """绑定本机游戏窗口并在后台线程持续采集客户区画面。"""

    def __init__(self, title_keywords: list[str] | None = None,
                 class_contains: str = "", capture_method: str = "auto",
                 black_fallback: bool = True, target_fps: float = 30.0,
                 work_size: tuple[int, int] | None = None):
        self.keywords = [str(k) for k in (title_keywords or ["冒险岛怀旧服", "冒险岛"])]
        self.class_contains = str(class_contains or "")
        self.capture_method = str(capture_method or "auto")
        self.black_fallback = bool(black_fallback)
        self.target_fps = float(target_fps or 30.0)
        self.work_size = tuple(work_size) if work_size else None
        self._pause_event = threading.Event()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._latest: Optional[np.ndarray] = None
        self._latest_raw: Optional[np.ndarray] = None
        self._meta: dict = {}
        self._seq = 0
        self._frame_times: list[float] = []
        self.frame_count = 0
        self.last_error = ""
        self.last_read_ts = 0.0
        self.hwnd: Optional[int] = None
        self.window_title = ""
        self.window_class = ""

    def start(self) -> "LocalWindowGrabber":
        if self._thread and self._thread.is_alive():
            return self
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run, name="LocalWindowGrabber", daemon=True)
        self._thread.start()
        return self

    def stop(self, timeout: float = 1.5) -> None:
        self._stop_event.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=timeout)

    def set_paused(self, paused: bool) -> None:
        if paused:
            self._pause_event.set()
        else:
            self._pause_event.clear()

    @property
    def paused(self) -> bool:
        return self._pause_event.is_set()

    @property
    def capture_fps(self) -> float:
        now = time.monotonic()
        with self._lock:
            if self.paused:
                return 0.0
            self._frame_times = [t for t in self._frame_times if now - t <= 1.0]
            return float(len(self._frame_times))

    @property
    def stalled(self) -> bool:
        if self.last_read_ts <= 0:
            return False
        return (time.monotonic() - self.last_read_ts) > max(1.0, 120.0 / max(1.0, self.target_fps))

    def get_latest(self):
        with self._lock:
            if self._latest is None:
                return None
            return self._latest, dict(self._meta)

    def get_raw_latest(self):
        with self._lock:
            if self._latest_raw is None:
                return None
            return self._latest_raw, dict(self._meta)

    @property
    def frame_size(self) -> tuple[int, int] | None:
        with self._lock:
            if self._latest is None:
                return None
            return (self._latest.shape[1], self._latest.shape[0])

    def bind_window(self, keywords: list[str] | None = None) -> dict:
        if keywords:
            self.keywords = [str(k) for k in keywords]
        if not IS_WINDOWS:
            self.last_error = "local_window 采集仅支持 Windows"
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
        return self.window_info()

    def window_info(self) -> dict:
        hwnd = self.hwnd
        alive = bool(IS_WINDOWS and hwnd and user32.IsWindow(hwnd))
        rect = get_window_rect(hwnd) if alive else None
        client = get_client_rect_screen(hwnd) if alive else None
        return {
            "bound": alive, "hwnd": int(hwnd) if alive else None,
            "title": self.window_title if alive else "",
            "class": self.window_class if alive else "",
            "pid": get_window_pid(hwnd) if alive else 0,
            "rect": list(rect) if rect else None,
            "client_rect": list(client) if client else None,
            "keywords": list(self.keywords),
        }

    def _ensure_hwnd(self) -> int:
        if self.hwnd and IS_WINDOWS and user32.IsWindow(self.hwnd):
            return int(self.hwnd)
        self.bind_window()
        if not self.hwnd:
            raise LocalWindowError(self.last_error or "未绑定本机游戏窗口")
        return int(self.hwnd)

    def read_raw(self, cancel_event: threading.Event | None = None, timeout_s: float = 2.0):
        try:
            hwnd = self._ensure_hwnd()
            frame = _grab_window_frame(hwnd, self.black_fallback, self.capture_method)
            meta = {"seq": 1, "width": int(frame.shape[1]), "height": int(frame.shape[0]),
                    "timestamp_ns": time.time_ns(), "source": "local_window",
                    "hwnd": int(hwnd), "title": self.window_title}
            return frame, meta
        except Exception as exc:  # noqa: BLE001
            self.last_error = "%s: %s" % (type(exc).__name__, exc)
            return None

    def _run(self) -> None:
        period = 1.0 / max(1.0, self.target_fps)
        next_t = time.monotonic()
        while not self._stop_event.is_set():
            if self._pause_event.is_set():
                time.sleep(0.02)
                next_t = time.monotonic()
                continue
            try:
                hwnd = self._ensure_hwnd()
                raw = _grab_window_frame(hwnd, self.black_fallback, self.capture_method)
                frame = raw
                if self.work_size and (raw.shape[1], raw.shape[0]) != self.work_size:
                    frame = cv2.resize(raw, self.work_size, interpolation=cv2.INTER_AREA)
                now = time.monotonic()
                self._seq += 1
                meta = {"seq": self._seq, "width": int(frame.shape[1]),
                        "height": int(frame.shape[0]), "timestamp_ns": time.time_ns(),
                        "source": "local_window", "hwnd": int(hwnd),
                        "title": self.window_title}
                with self._lock:
                    self._latest = frame
                    self._latest_raw = raw
                    self._meta = meta
                    self._frame_times.append(now)
                    if len(self._frame_times) > 240:
                        self._frame_times = self._frame_times[-240:]
                self.frame_count += 1
                self.last_read_ts = now
                self.last_error = ""
            except Exception as exc:  # noqa: BLE001
                self.last_error = "%s: %s" % (type(exc).__name__, exc)
                self.hwnd = None if (IS_WINDOWS and self.hwnd and not user32.IsWindow(self.hwnd)) else self.hwnd
            next_t += period
            sleep_s = next_t - time.monotonic()
            if sleep_s > 0:
                self._stop_event.wait(sleep_s)
            else:
                next_t = time.monotonic()
