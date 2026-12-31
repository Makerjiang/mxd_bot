"""Status bar reader: HP/MP color bars at ~10 Hz + OCR at 0.4-0.5 Hz with max calibration."""
from __future__ import annotations

import re
import time
from dataclasses import dataclass

import cv2
import numpy as np

from map_data.map_reader import clamp_title_roi

cv2.setNumThreads(1)

_HP_RE = re.compile(r"HP\D{0,4}(\d{1,7})\s*/\s*(\d{1,7})", re.IGNORECASE)
_MP_RE = re.compile(r"MP\D{0,4}(\d{1,7})\s*/\s*(\d{1,7})", re.IGNORECASE)
_PAIR_RE = re.compile(r"(\d{1,7})\s*/\s*(\d{1,7})")


@dataclass
class StatusReading:
    hp_pct: float | None = None
    mp_pct: float | None = None
    hp_num: int | None = None
    hp_max: int | None = None
    mp_num: int | None = None
    mp_max: int | None = None
    ts: float = 0.0
    calibrated: bool = False
    ocr_text: str = ""


def parse_status_text(text: str) -> dict:
    """Extract hp/mp numerator/denominator from OCR text."""
    out = {"hp_num": None, "hp_max": None, "mp_num": None, "mp_max": None}
    if not text:
        return out
    s = str(text)
    m = _HP_RE.search(s)
    if m:
        out["hp_num"], out["hp_max"] = int(m.group(1)), int(m.group(2))
    m = _MP_RE.search(s)
    if m:
        out["mp_num"], out["mp_max"] = int(m.group(1)), int(m.group(2))
    if out["hp_num"] is None or out["mp_num"] is None:
        pairs = [(int(a), int(b)) for a, b in _PAIR_RE.findall(s)]
        if out["hp_num"] is None and pairs:
            out["hp_num"], out["hp_max"] = pairs[0]
        if out["mp_num"] is None and len(pairs) >= 2:
            out["mp_num"], out["mp_max"] = pairs[1]
    return out


class StatusBarReader:
    def __init__(self, roi_norm: tuple[float, float, float, float] = (0.0, 0.92, 1.0, 0.08),
                 color_hz: float = 10.0, ocr_hz: float = 0.5,
                 hp_max_calib_interval_s: float = 10.0, ocr_fn=None):
        self.roi_norm = tuple(float(v) for v in roi_norm)
        self.color_period = 1.0 / max(0.1, float(color_hz))
        self.ocr_period = 1.0 / max(0.05, float(ocr_hz)) if ocr_hz else float("inf")
        self.hp_max_calib_interval_s = float(hp_max_calib_interval_s)
        self.ocr_fn = ocr_fn
        self._hp_max_px = 0.0
        self._mp_max_px = 0.0
        self._hp_max_px_ts = 0.0
        self._mp_max_px_ts = 0.0
        self._last_color_t = -1e9
        self._last_ocr_t = -1e9
        self.color_reads = 0
        self.ocr_calls = 0
        self.reading = StatusReading()

    # ---- bars ----
    @staticmethod
    def _run_px(crop_hsv: np.ndarray, kind: str) -> float:
        h, s, v = crop_hsv[:, :, 0], crop_hsv[:, :, 1], crop_hsv[:, :, 2]
        if kind == "hp":
            color = ((h <= 10) | (h >= 170)) & (s >= 110) & (v >= 90)
        else:
            color = (h >= 95) & (h <= 132) & (s >= 110) & (v >= 90)
        if not color.any():
            return 0.0
        col_cov = color.mean(axis=0)
        cols = col_cov > 0.22
        if not cols.any():
            return 0.0
        # contiguous run starting from the first active column (allow 2px gaps)
        idx = np.flatnonzero(cols)
        start = int(idx[0])
        run = 1
        gap = 0
        for x in range(start + 1, cols.shape[0]):
            if cols[x]:
                run = x - start + 1
                gap = 0
            else:
                gap += 1
                if gap > 2:
                    break
        return float(run)

    def _read_color(self, crop_bgr: np.ndarray, now: float) -> None:
        if now - self._last_color_t < self.color_period - 1e-9:
            return
        self._last_color_t = now
        self.color_reads += 1
        hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
        hp_run = self._run_px(hsv, "hp")
        mp_run = self._run_px(hsv, "mp")
        if hp_run > 0:
            if now - self._hp_max_px_ts > self.hp_max_calib_interval_s:
                # new calibration epoch: restart from this sample
                self._hp_max_px = hp_run
                self._hp_max_px_ts = now
            else:
                self._hp_max_px = max(self._hp_max_px, hp_run)
            self.reading.hp_pct = min(100.0, 100.0 * hp_run / max(1.0, self._hp_max_px))
        if mp_run > 0:
            if now - self._mp_max_px_ts > self.hp_max_calib_interval_s:
                self._mp_max_px = mp_run
                self._mp_max_px_ts = now
            else:
                self._mp_max_px = max(self._mp_max_px, mp_run)
            self.reading.mp_pct = min(100.0, 100.0 * mp_run / max(1.0, self._mp_max_px))
        if self._hp_max_px > 0 and self._mp_max_px > 0:
            self.reading.calibrated = True
        self.reading.ts = now

    # ---- OCR ----
    def _read_ocr(self, crop_bgr: np.ndarray, now: float) -> None:
        if self.ocr_fn is None or now - self._last_ocr_t < self.ocr_period - 1e-9:
            return
        self._last_ocr_t = now
        self.ocr_calls += 1
        try:
            res = self.ocr_fn(crop_bgr)
        except Exception:  # noqa: BLE001
            res = None
        if res is None:
            return
        if isinstance(res, str):
            text = res
        else:
            parts = []
            for it in res:
                if isinstance(it, str):
                    parts.append(it)
                elif isinstance(it, dict):
                    parts.append(str(it.get("text", "")))
                elif hasattr(it, "text"):
                    parts.append(str(it.text))
                else:
                    try:
                        parts.append(str(it[0]))
                    except Exception:  # noqa: BLE001
                        pass
            text = " ".join(parts)
        self.reading.ocr_text = text
        parsed = parse_status_text(text)
        if parsed["hp_num"] is not None:
            self.reading.hp_num, self.reading.hp_max = parsed["hp_num"], parsed["hp_max"]
        if parsed["mp_num"] is not None:
            self.reading.mp_num, self.reading.mp_max = parsed["mp_num"], parsed["mp_max"]
        self.reading.ts = now

    def read(self, frame_bgr: np.ndarray, now: float | None = None) -> StatusReading:
        now = time.monotonic() if now is None else float(now)
        if frame_bgr is None or getattr(frame_bgr, "size", 0) == 0:
            return self.reading
        # roi_norm is (x1, y1, w, h) in normalized frame coordinates
        fh, fw = frame_bgr.shape[:2]
        rx, ry, rw, rh = self.roi_norm
        x1 = max(0, min(fw - 2, int(rx * fw)))
        y1 = max(0, min(fh - 2, int(ry * fh)))
        x2 = max(x1 + 1, min(fw, int((rx + rw) * fw)))
        y2 = max(y1 + 1, min(fh, int((ry + rh) * fh)))
        crop = frame_bgr[y1:y2, x1:x2]
        if crop.size == 0:
            return self.reading
        self._read_color(crop, now)
        self._read_ocr(crop, now)
        return self.reading
