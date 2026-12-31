"""Isolated OCR worker (background thread or process wrapper) so slow OCR never stalls 30/60 Hz loops."""
from __future__ import annotations

import queue
import threading
import time
from dataclasses import dataclass
from typing import Callable

import numpy as np


@dataclass
class OcrItem:
    text: str
    score: float = 1.0


def _rapidocr_engine_factory() -> Callable[[np.ndarray], list[OcrItem]]:
    import onnxruntime as ort
    import rapidocr_onnxruntime.utils as rutils
    from rapidocr_onnxruntime import RapidOCR  # optional heavy dependency

    # RapidOCR constructs ORT sessions with default thread pools (all cores + busy-spin).
    # Pin its three sessions to one sequential non-spinning thread; OCR latency is unchanged
    # while CPU drops from ~10 cores per call to ~1 core.
    orig_session_options = rutils.SessionOptions

    def _tuned_session_options(*args, **kwargs):
        so = orig_session_options(*args, **kwargs)
        try:
            so.intra_op_num_threads = 1
            so.inter_op_num_threads = 1
            so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            so.add_session_config_entry("session.intra_op.allow_spinning", "0")
        except Exception:  # noqa: BLE001
            pass
        return so

    rutils.SessionOptions = _tuned_session_options
    try:
        engine = RapidOCR()
    finally:
        rutils.SessionOptions = orig_session_options

    def run(img: np.ndarray) -> list[OcrItem]:
        out, _ = engine(img)
        items: list[OcrItem] = []
        for row in (out or []):
            # row: [box(4x2), text, score]
            try:
                text = str(row[1])
                score = float(row[2])
            except Exception:  # noqa: BLE001
                continue
            items.append(OcrItem(text=text, score=score))
        return items

    return run


class OcrWorker:
    """Submit images, poll results; latest-wins queue (old jobs dropped when backed up).

    Use inline factory for tests / custom engines. RapidOCR engine is loaded lazily in the
    worker thread so module import stays cheap.
    """

    def __init__(self, engine_factory: Callable[[], Callable[[np.ndarray], list[OcrItem]]] | None = None,
                 max_pending: int = 2, result_ttl_s: float = 5.0):
        self._engine_factory = engine_factory or _rapidocr_engine_factory
        self._engine: Callable[[np.ndarray], list[OcrItem]] | None = None
        self._engine_err = ""
        self._pending: queue.Queue = queue.Queue(maxsize=max(1, max_pending))
        self._results: dict[int, tuple[float, list[OcrItem]]] = {}
        self._res_lock = threading.Lock()
        self._job_id = 0
        self._job_lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._started = threading.Event()
        self.result_ttl_s = float(result_ttl_s)
        self.processed = 0
        self.dropped = 0

    # ---- lifecycle ----
    def start(self) -> "OcrWorker":
        if self._thread and self._thread.is_alive():
            return self
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="OcrWorker", daemon=True)
        self._thread.start()
        self._started.wait(timeout=0.05)
        return self

    def stop(self, timeout: float = 1.0) -> None:
        self._stop.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=timeout)

    @property
    def last_error(self) -> str:
        return self._engine_err

    # ---- API ----
    def submit(self, img: np.ndarray) -> int | None:
        """Queue an OCR job; returns job id or None if worker unavailable."""
        if img is None or getattr(img, "size", 0) == 0:
            return None
        if self._thread is None or not self._thread.is_alive():
            return None
        with self._job_lock:
            self._job_id += 1
            jid = self._job_id
        item = (jid, np.ascontiguousarray(img))
        while True:
            try:
                self._pending.put_nowait(item)
                return jid
            except queue.Full:
                # drop oldest pending job (latest-wins) then retry
                self.dropped += 1
                try:
                    self._pending.get_nowait()
                except queue.Empty:
                    pass

    def poll(self, job_id: int) -> list[OcrItem] | None:
        with self._res_lock:
            got = self._results.pop(job_id, None)
        if got is None:
            return None
        ts, items = got
        if time.monotonic() - ts > self.result_ttl_s:
            return None
        return items

    def _run(self) -> None:
        self._started.set()
        while not self._stop.is_set():
            try:
                job = self._pending.get(timeout=0.05)
            except queue.Empty:
                continue
            if job is None:
                continue
            jid, img = job
            try:
                if self._engine is None:
                    self._engine = self._engine_factory()
                items = self._engine(img) or []
                self.processed += 1
            except Exception as exc:  # noqa: BLE001
                self._engine_err = repr(exc)
                items = []
            with self._res_lock:
                self._results[jid] = (time.monotonic(), items)
                # prune stale
                now = time.monotonic()
                for k in [k for k, (ts, _) in self._results.items() if now - ts > self.result_ttl_s]:
                    self._results.pop(k, None)
