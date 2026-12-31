"""Direct capture-card grabber (OpenCV DirectShow/MSMF), no LKVM streaming gateway.

Exposes the same runtime surface as KvmFrameGrabber so RuntimeEngine can use it unchanged.
"""
from __future__ import annotations

import threading
import time

import cv2


class DirectCaptureGrabber:
    def __init__(self, index: int = 0, driver: str = "dshow", width: int = 1920,
                 height: int = 1080, fps: int = 60, pixel_format: str = "MJPG",
                 target_fps: float = 60.0, work_size: tuple[int, int] | None = None):
        self.index = int(index)
        self.driver = str(driver or "dshow").lower()
        self.width = int(width)
        self.height = int(height)
        self.fps = int(fps)
        self.pixel_format = str(pixel_format or "")
        self.target_fps = float(target_fps)
        self.work_size = tuple(work_size) if work_size else None
        self._pause_event = threading.Event()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._latest = None
        self._latest_raw = None
        self._meta: dict = {}
        self._seq = 0
        self._frame_times: list[float] = []
        self.frame_count = 0
        self.last_error: str = ""
        self.last_read_ts = 0.0
        self._cap = None

    # ---- lifecycle ----
    def start(self) -> "DirectCaptureGrabber":
        if self._thread and self._thread.is_alive():
            return self
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run, name="DirectCaptureGrabber", daemon=True)
        self._thread.start()
        return self

    def stop(self, timeout: float = 1.5) -> None:
        self._stop_event.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=timeout)
        self._release_cap()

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
        return (time.monotonic() - self.last_read_ts) > max(1.0, 2.0 / max(1.0, self.target_fps) * 60)

    def get_latest(self):
        with self._lock:
            if self._latest is None:
                return None
            return self._latest, dict(self._meta)

    def get_raw_latest(self):
        """Full-resolution frame before work_size resize (used for title-bar OCR)."""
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

    def _open(self):
        api = cv2.CAP_DSHOW if self.driver in ("dshow", "directshow") else cv2.CAP_MSMF
        cap = cv2.VideoCapture(self.index, api)
        if not cap.isOpened():
            cap.release()
            raise RuntimeError("capture card #%d cannot be opened (offline or busy)" % self.index)
        if self.pixel_format:
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*self.pixel_format))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        cap.set(cv2.CAP_PROP_FPS, self.fps)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap

    def _release_cap(self) -> None:
        with self._lock:
            cap, self._cap = self._cap, None
        if cap is not None:
            try:
                cap.release()
            except Exception:  # noqa: BLE001
                pass

    def read_raw(self, cancel_event: threading.Event | None = None, timeout_s: float = 2.0):
        """Single-shot read for diagnostics; honors cancel_event."""
        cap = None
        try:
            cap = self._open()
            t0 = time.monotonic()
            while time.monotonic() - t0 <= timeout_s:
                if cancel_event is not None and cancel_event.is_set():
                    return None
                ok, frame = cap.read()
                if ok and frame is not None:
                    meta = {"seq": 1, "width": int(frame.shape[1]), "height": int(frame.shape[0]),
                            "timestamp_ns": time.time_ns(), "source": "directshow"}
                    return frame, meta
                time.sleep(0.01)
            return None
        finally:
            if cap is not None:
                try:
                    cap.release()
                except Exception:  # noqa: BLE001
                    pass

    # ---- capture loop ----
    def _run(self) -> None:
        backoff = 0.5
        while not self._stop_event.is_set():
            try:
                if self._pause_event.is_set():
                    time.sleep(0.02)
                    continue
                cap = self._open()
                with self._lock:
                    self._cap = cap
                ok, frame = cap.read()
                if not ok or frame is None:
                    raise RuntimeError("capture card opened but no first frame")
                self.last_error = ""
                backoff = 0.5
                misses = 0
                while not self._stop_event.is_set():
                    if self._pause_event.is_set():
                        time.sleep(0.02)
                        continue
                    ok, frame = cap.read()
                    if not ok or frame is None:
                        misses += 1
                        if misses >= 150:
                            raise RuntimeError("continuous frame drops; capture card disconnected")
                        time.sleep(0.005)
                        continue
                    misses = 0
                    raw = frame
                    if self.work_size and (frame.shape[1], frame.shape[0]) != self.work_size:
                        frame = cv2.resize(frame, self.work_size, interpolation=cv2.INTER_AREA)
                    now = time.monotonic()
                    self._seq += 1
                    meta = {"seq": self._seq, "width": int(frame.shape[1]),
                            "height": int(frame.shape[0]), "timestamp_ns": time.time_ns(),
                            "source": "directshow"}
                    with self._lock:
                        self._latest = frame
                        self._latest_raw = raw
                        self._meta = meta
                        self._frame_times.append(now)
                        if len(self._frame_times) > 240:
                            self._frame_times = self._frame_times[-240:]
                    self.frame_count += 1
                    self.last_read_ts = now
            except Exception as exc:  # noqa: BLE001
                self.last_error = "%s: %s" % (type(exc).__name__, exc)
                self._release_cap()
                if self._stop_event.wait(backoff):
                    break
                backoff = min(backoff * 2, 5.0)
            finally:
                self._release_cap()
