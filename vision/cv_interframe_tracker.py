"""Lightweight CV inter-frame motion candidates that supplement the CNN detector."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

cv2.setNumThreads(1)


@dataclass
class CvCandidate:
    x1: float
    y1: float
    x2: float
    y2: float
    conf: float

    @property
    def cx(self) -> float:
        return (self.x1 + self.x2) / 2.0

    @property
    def cy(self) -> float:
        return (self.y1 + self.y2) / 2.0


class CvInterframeTracker:
    """Running-background difference to find moving entities between CNN frames."""

    def __init__(self, thresh: int = 26, min_area: int = 40, max_area_frac: float = 0.12,
                 bg_alpha: float = 0.08, warmup_frames: int = 12, max_candidates: int = 24):
        self.thresh = int(thresh)
        self.min_area = int(min_area)
        self.max_area_frac = float(max_area_frac)
        self.bg_alpha = float(bg_alpha)
        self.warmup_frames = int(warmup_frames)
        self.max_candidates = int(max_candidates)
        self._bg: np.ndarray | None = None
        self._seen = 0

    def reset(self) -> None:
        self._bg = None
        self._seen = 0

    def update(self, frame_bgr: np.ndarray) -> list[CvCandidate]:
        if frame_bgr is None or frame_bgr.size == 0:
            return []
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
        if self._bg is None or self._bg.shape != gray.shape:
            self._bg = gray.copy()
            self._seen = 0
            return []
        self._seen += 1
        diff = np.abs(gray - self._bg)
        motion = (diff > self.thresh).astype(np.uint8) * 255
        # slowly adapt background everywhere so static scenery converges
        self._bg = (1.0 - self.bg_alpha) * self._bg + self.bg_alpha * gray
        if self._seen <= 2:
            return []
        kernel = np.ones((3, 3), np.uint8)
        motion = cv2.morphologyEx(motion, cv2.MORPH_OPEN, kernel)
        motion = cv2.dilate(motion, kernel, iterations=1)
        contours, _ = cv2.findContours(motion, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        h, w = gray.shape[:2]
        max_area = self.max_area_frac * w * h
        out: list[CvCandidate] = []
        for c in contours:
            x, y, bw, bh = cv2.boundingRect(c)
            area = bw * bh
            if area < self.min_area or area > max_area:
                continue
            region = diff[y:y + bh, x:x + bw]
            thr_px = float((region > self.thresh).sum()) / max(1.0, area)
            if thr_px < 0.15:
                continue
            conf = float(min(1.0, 0.35 + min(0.5, area / max_area) + thr_px * 0.4))
            out.append(CvCandidate(float(x), float(y), float(x + bw), float(y + bh), conf))
        out.sort(key=lambda c: -c.conf)
        return out[:self.max_candidates]
