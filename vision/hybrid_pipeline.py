"""Single-consumer hybrid vision pipeline: YOLO detections + CV candidates -> tracked object list.

- one loop/tick consumes each frame once, capped at target_fps (30 fps default)
- boxes are produced in work-grid coordinates
- UI regions (excluded_rects_norm) are filtered out
- oversized "boss" blobs filtered by area fraction / label blacklist
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from vision.cv_interframe_tracker import CvInterframeTracker
from vision.target_filter import make_target_filter
from vision.yolo_detector import Detection


@dataclass
class TrackedObject:
    id: int
    x1: float
    y1: float
    x2: float
    y2: float
    conf: float
    source: str = "yolo"          # "yolo" | "cv" | "hybrid"
    label: str = ""
    age: int = 1
    first_seen: float = 0.0

    @property
    def cx(self) -> float:
        return (self.x1 + self.x2) / 2.0

    @property
    def cy(self) -> float:
        return (self.y1 + self.y2) / 2.0

    @property
    def width(self) -> float:
        return self.x2 - self.x1

    @property
    def height(self) -> float:
        return self.y2 - self.y1


def _iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    xx1, yy1 = max(a[0], b[0]), max(a[1], b[1])
    xx2, yy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, xx2 - xx1) * max(0.0, yy2 - yy1)
    if inter <= 0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / max(1e-9, area_a + area_b - inter)


def _inside_any_rect(box: tuple[float, float, float, float], rects: list[tuple[float, float, float, float]],
                     frame_w: int, frame_h: int) -> bool:
    cx = (box[0] + box[2]) / 2.0 / max(1.0, frame_w)
    cy = (box[1] + box[3]) / 2.0 / max(1.0, frame_h)
    for (rx1, ry1, rx2, ry2) in rects:
        if rx1 <= cx <= rx2 and ry1 <= cy <= ry2:
            return True
    return False


class HybridVisionPipeline:
    def __init__(self, detector=None, tracker: CvInterframeTracker | None = None,
                 cfg: dict | None = None, work_size: tuple[int, int] = (1280, 720)):
        cfg = cfg or {}
        self.detector = detector
        self.tracker = tracker if tracker is not None else CvInterframeTracker()
        self.target_fps = float(cfg.get("target_fps", 30))
        self.work_w, self.work_h = int(cfg.get("work_width", work_size[0])), int(cfg.get("work_height", work_size[1]))
        self.exclude_rects = [tuple(map(float, r)) for r in (cfg.get("exclude_rects_norm") or [])]
        self.max_area_frac = float(cfg.get("max_area_frac", 0.22))
        self.exclude_labels = set(cfg.get("exclude_labels") or [])
        self.merge_iou = float(cfg.get("merge_iou", 0.25))
        self.cv_min_conf = float(cfg.get("cv_min_conf", 0.45))
        self.use_cv = bool(cfg.get("use_cv", True))
        self.target_filter = make_target_filter(cfg.get("target_filter"))

        self.objects: list[TrackedObject] = []
        self._next_id = 1
        self._last_t = -1e9
        self._last_boxes: list[tuple[TrackedObject, tuple[float, float, float, float]]] = []
        self.frames_processed = 0
        self.detector_calls = 0
        self.last_process_ms = 0.0
        self.last_error = ""

    def _assign_ids(self, raw: list[tuple[tuple[float, float, float, float], float, str, str]],
                    now: float) -> list[TrackedObject]:
        """Greedy IoU association against previous objects for stable ids."""
        prev = [(o, (o.x1, o.y1, o.x2, o.y2)) for o in self.objects]
        used_prev: set[int] = set()
        result: list[TrackedObject] = []
        for box, conf, src, label in sorted(raw, key=lambda t: -t[1]):
            best_i, best_iou = -1, 0.0
            for i, (po, pbox) in enumerate(prev):
                if i in used_prev:
                    continue
                v = _iou(box, pbox)
                if v > best_iou:
                    best_iou, best_i = v, i
            if best_i >= 0 and best_iou >= 0.3:
                po = prev[best_i][0]
                used_prev.add(best_i)
                result.append(TrackedObject(id=po.id, x1=box[0], y1=box[1], x2=box[2], y2=box[3],
                                            conf=conf, source=src, label=label,
                                            age=po.age + 1, first_seen=po.first_seen))
            else:
                result.append(TrackedObject(id=self._next_id, x1=box[0], y1=box[1],
                                            x2=box[2], y2=box[3], conf=conf, source=src,
                                            label=label, age=1, first_seen=now))
                self._next_id += 1
        return result

    def process(self, frame_bgr: np.ndarray, now: float | None = None) -> list[TrackedObject]:
        """Consume one work-grid frame; returns tracked objects (cached between fps ticks)."""
        now = time.monotonic() if now is None else float(now)
        if now - self._last_t < (1.0 / max(1.0, self.target_fps)) - 1e-9:
            return self.objects
        self._last_t = now
        t0 = time.perf_counter()
        if frame_bgr is None or getattr(frame_bgr, "size", 0) == 0:
            return self.objects
        fh, fw = frame_bgr.shape[:2]
        dets: list[Detection] = []
        if self.detector is not None:
            try:
                self.detector_calls += 1
                dets = self.detector.detect(frame_bgr) or []
            except Exception as exc:  # noqa: BLE001
                self.last_error = repr(exc)
                dets = []
        cv_cands = []
        if self.use_cv and self.tracker is not None:
            try:
                cv_cands = self.tracker.update(frame_bgr) or []
            except Exception as exc:  # noqa: BLE001
                self.last_error = repr(exc)
                cv_cands = []

        raw: list[tuple[tuple[float, float, float, float], float, str, str]] = []
        det_boxes = []
        for d in dets:
            box = (float(d.x1), float(d.y1), float(d.x2), float(d.y2))
            area_frac = max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1]) / max(1.0, fw * fh)
            if area_frac > self.max_area_frac:
                continue                      # boss / giant blob filter
            if d.label and d.label in self.exclude_labels:
                continue
            if _inside_any_rect(box, self.exclude_rects, fw, fh):
                continue
            det_boxes.append(box)
            raw.append((box, float(d.conf), "yolo", d.label or ""))
        for c in cv_cands:
            if c.conf < self.cv_min_conf:
                continue
            box = (float(c.x1), float(c.y1), float(c.x2), float(c.y2))
            area_frac = max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1]) / max(1.0, fw * fh)
            if area_frac > self.max_area_frac:
                continue
            if _inside_any_rect(box, self.exclude_rects, fw, fh):
                continue
            matched = any(_iou(box, db) >= self.merge_iou for db in det_boxes)
            if matched:
                # mark matching YOLO objects as hybrid by adding a hybrid sibling entry (same box)
                raw.append((box, float(c.conf), "hybrid", ""))
            else:
                raw.append((box, float(c.conf), "cv", ""))

        # de-duplicate hybrid duplicates: keep yolo box + upgrade source to hybrid when iou matched
        merged: list[tuple[tuple[float, float, float, float], float, str, str]] = []
        used_hybrid: set[int] = set()
        for i, (box, conf, src, label) in enumerate(raw):
            if src == "hybrid":
                continue
            best_src = src
            for j, (hbox, hconf, hsrc, hlabel) in enumerate(raw):
                if hsrc != "hybrid" or j in used_hybrid:
                    continue
                if _iou(box, hbox) >= self.merge_iou:
                    used_hybrid.add(j)
                    best_src = "hybrid"
                    break
            merged.append((box, conf, best_src, label))
        # any hybrid leftover without a base box -> keep as cv
        for j, (hbox, hconf, hsrc, hlabel) in enumerate(raw):
            if hsrc == "hybrid" and j not in used_hybrid:
                merged.append((hbox, hconf, "cv", hlabel))

        objects = self._assign_ids(merged, now)
        if self.target_filter is not None:
            objects = self.target_filter.apply(objects, fw, fh, now)
        self.objects = objects
        self.frames_processed += 1
        self.last_process_ms = (time.perf_counter() - t0) * 1000.0
        return self.objects

    def stats(self) -> dict:
        return {"frames": self.frames_processed, "detector_calls": self.detector_calls,
                "objects": len(self.objects), "last_ms": round(self.last_process_ms, 2),
                "error": self.last_error,
                "filter": self.target_filter.snapshot() if self.target_filter is not None else None}
