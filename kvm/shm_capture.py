"""Read-only LKVM shared-memory frame client + background grabber.

Strict rules:
- always attach with SharedMemory(name=..., create=False), only close() the local handle
- never write to SHM, never unlink it
- anti-tear: header H1 -> copy slot payload -> header H2 (Case A or Case B)
"""
from __future__ import annotations

import struct
import threading
import time

import cv2
import numpy as np
from multiprocessing.shared_memory import SharedMemory

cv2.setNumThreads(1)

HEADER_STRUCT = struct.Struct("<4sIIIIIIIQQI12x")
HEADER_SIZE = HEADER_STRUCT.size          # 64
SHM_MAGIC = b"LKVM"
SHM_VERSION = 1
FMT_YUY2, FMT_BGR, FMT_NV12 = 0, 1, 2
FMT_NAMES = {FMT_YUY2: "YUY2", FMT_BGR: "BGR", FMT_NV12: "NV12"}


class ShmFrameError(RuntimeError):
    pass


def expected_data_len(fmt: int, width: int, height: int) -> int:
    if fmt == FMT_YUY2:
        return width * height * 2
    if fmt == FMT_BGR:
        return width * height * 3
    if fmt == FMT_NV12:
        return width * height * 3 // 2
    raise ShmFrameError(f"unknown fmt_code={fmt}")


def decode_frame(payload: bytes, fmt: int, width: int, height: int) -> np.ndarray:
    """Decode raw slot payload to BGR ndarray."""
    arr = np.frombuffer(payload, dtype=np.uint8)
    if fmt == FMT_BGR:
        return arr.reshape(height, width, 3).copy()
    if fmt == FMT_YUY2:
        return cv2.cvtColor(arr.reshape(height, width, 2), cv2.COLOR_YUV2BGR_YUY2)
    if fmt == FMT_NV12:
        return cv2.cvtColor(arr.reshape(height * 3 // 2, width), cv2.COLOR_YUV2BGR_NV12)
    raise ShmFrameError(f"unknown fmt_code={fmt}")


def _validate_header(h: tuple, buf_size: int | None = None) -> None:
    (magic, version, slot_size, active, width, height, fmt, data_len, seq, ts, pid) = h
    if magic != SHM_MAGIC:
        raise ShmFrameError(f"bad magic {magic!r}")
    if version != SHM_VERSION:
        raise ShmFrameError(f"unsupported version {version}")
    if active not in (0, 1):
        raise ShmFrameError(f"bad active_slot {active}")
    if width <= 0 or height <= 0:
        raise ShmFrameError(f"bad dimensions {width}x{height}")
    exp = expected_data_len(fmt, width, height)
    if data_len != exp:
        raise ShmFrameError(f"data_len {data_len} != expected {exp} for {FMT_NAMES.get(fmt, fmt)}")
    if slot_size < data_len:
        raise ShmFrameError(f"slot_size {slot_size} < data_len {data_len}")
    if buf_size is not None and buf_size < HEADER_SIZE + 2 * slot_size:
        raise ShmFrameError(f"shm size {buf_size} < header + 2*slot_size")


class ShmFrameReader:
    """Attach (read-only) to the LKVM SHM double-buffer and read clean frames."""

    def __init__(self, name: str = "LocalKVM_Frame_v1"):
        self.name = name
        self._shm = SharedMemory(name=name, create=False)
        self._size = len(self._shm.buf)
        try:
            h = self._read_header()
            _validate_header(h, self._size)
        except Exception:
            self._shm.close()
            raise
        self.last_seq = 0

    def _read_header(self) -> tuple:
        return HEADER_STRUCT.unpack_from(self._shm.buf, 0)

    def read(self) -> tuple[np.ndarray, dict] | None:
        """Return (bgr_frame, meta) for a new clean frame, or None if seq unchanged."""
        buf = self._shm.buf
        h1 = self._read_header()
        _validate_header(h1, self._size)
        raw1 = bytes(buf[0:HEADER_SIZE])
        _, _, slot_size, active, width, height, fmt, data_len, seq, ts, pid = h1

        # producer restart -> reset last_seq automatically
        if seq < self.last_seq:
            self.last_seq = 0
        if seq != 0 and seq == self.last_seq:
            return None

        offset = HEADER_SIZE + (0 if active == 0 else slot_size)
        payload = bytes(buf[offset:offset + data_len])
        h2 = self._read_header()
        raw2 = bytes(buf[0:HEADER_SIZE])
        unchanged = raw2[:48] == raw1[:48]
        rotated = (h2[8] == h1[8] + 1 and h2[3] == 1 - h1[3]
                   and h2[4] == h1[4] and h2[5] == h1[5] and h2[6] == h1[6])
        if not (unchanged or rotated):
            # torn read: retry next call
            return None

        frame = decode_frame(payload, fmt, width, height)
        self.last_seq = seq
        meta = {"seq": seq, "width": width, "height": height, "fmt": fmt,
                "timestamp_ns": ts, "writer_pid": pid, "slot": active}
        return frame, meta

    def close(self) -> None:
        """Close only the local handle. Never unlink shared memory."""
        try:
            self._shm.close()
        except Exception:  # noqa: BLE001
            pass


class KvmFrameGrabber:
    """Background polling grabber with pause/resume support (60 Hz default)."""

    def __init__(self, shm_name: str = "LocalKVM_Frame_v1", target_fps: float = 60.0,
                 work_size: tuple[int, int] | None = None):
        self.shm_name = shm_name
        self.target_fps = float(target_fps)
        self.work_size = tuple(work_size) if work_size else None
        self._pause_event = threading.Event()   # set == paused
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._reader: ShmFrameReader | None = None
        self._latest: np.ndarray | None = None
        self._meta: dict = {}
        self._seq = 0
        self._frame_times: list[float] = []
        self.frame_count = 0
        self.last_error: str = ""
        self.last_read_ts = 0.0
        self._shm_ready = threading.Event()

    # ---- lifecycle ----
    def start(self) -> "KvmFrameGrabber":
        if self._thread and self._thread.is_alive():
            return self
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run, name="KvmFrameGrabber", daemon=True)
        self._thread.start()
        return self

    def stop(self, timeout: float = 1.5) -> None:
        self._stop_event.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=timeout)
        with self._lock:
            reader, self._reader = self._reader, None
        if reader is not None:
            reader.close()

    def set_paused(self, paused: bool) -> None:
        """Pause polling/decoding immediately without closing/unlinking SHM."""
        if paused:
            self._pause_event.set()
        else:
            self._pause_event.clear()

    @property
    def paused(self) -> bool:
        return self._pause_event.is_set()

    # ---- status ----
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

    def get_latest(self) -> tuple[np.ndarray, dict] | None:
        with self._lock:
            if self._latest is None:
                return None
            return self._latest, dict(self._meta)

    @property
    def frame_size(self) -> tuple[int, int] | None:
        with self._lock:
            if self._latest is None:
                return None
            return (self._latest.shape[1], self._latest.shape[0])

    def read_raw(self, cancel_event: threading.Event | None = None, timeout_s: float = 2.0):
        """Standalone single-shot read honoring cancel_event (used by tools/tests)."""
        reader = ShmFrameReader(self.shm_name)
        t0 = time.monotonic()
        try:
            while True:
                if cancel_event is not None and cancel_event.is_set():
                    return None
                if time.monotonic() - t0 > timeout_s:
                    return None
                res = reader.read()
                if res is not None:
                    return res
                time.sleep(0.004)
        finally:
            reader.close()

    # ---- loop ----
    def _run(self) -> None:
        period = 1.0 / max(1.0, self.target_fps)
        next_t = time.monotonic()
        while not self._stop_event.is_set():
            if self._pause_event.is_set():
                # paused: no polling/decoding; brief sleep; report nothing
                time.sleep(0.02)
                next_t = time.monotonic()
                continue
            try:
                if self._reader is None:
                    self._reader = ShmFrameReader(self.shm_name)
                    self._shm_ready.set()
                res = self._reader.read()
            except Exception as exc:  # noqa: BLE001
                self.last_error = repr(exc)
                if self._reader is not None:
                    try:
                        self._reader.close()
                    except Exception:  # noqa: BLE001
                        pass
                    self._reader = None
                time.sleep(0.2)
                continue
            if res is not None:
                frame, meta = res
                if self.work_size and (frame.shape[1], frame.shape[0]) != self.work_size:
                    frame = cv2.resize(frame, self.work_size, interpolation=cv2.INTER_AREA)
                now = time.monotonic()
                with self._lock:
                    self._latest = frame
                    self._meta = meta
                    self._seq = meta.get("seq", self._seq)
                    self._frame_times.append(now)
                    if len(self._frame_times) > 240:
                        self._frame_times = self._frame_times[-240:]
                self.frame_count += 1
                self.last_read_ts = now
            next_t += period
            delay = next_t - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            else:
                next_t = time.monotonic()
