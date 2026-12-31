"""Target filtering for vision objects: confidence, size, ROI, source and temporal stability.

Reduces false positives in towns / desktops (pets, NPCs, UI windows). Disabled when cfg is empty.
"""
from __future__ import annotations


def _iou_box(a, b) -> float:
    xx1, yy1 = max(a[0], b[0]), max(a[1], b[1])
    xx2, yy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, xx2 - xx1) * max(0.0, yy2 - yy1)
    if inter <= 0:
        return 0.0
    aa = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    ab = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / max(1e-9, aa + ab - inter)


class TargetFilter:
    def __init__(self, cfg: dict | None = None):
        cfg = cfg or {}
        self.enabled = bool(cfg.get("enabled", True))
        self.min_conf = float(cfg.get("min_conf", 0.55))
        self.min_w = float(cfg.get("min_width_px", 14))
        self.min_h = float(cfg.get("min_height_px", 18))
        self.min_area = float(cfg.get("min_area_px", 260))
        self.max_w_frac = float(cfg.get("max_width_frac", 0.35))
        self.max_h_frac = float(cfg.get("max_height_frac", 0.45))
        roi = cfg.get("roi_norm") or [0.0, 0.0, 1.0, 1.0]
        self.roi = tuple(float(v) for v in roi[:4]) if len(roi) >= 4 else (0.0, 0.0, 1.0, 1.0)
        self.stable_frames = max(1, int(cfg.get("stable_frames", 2)))
        self.drop_cv_only = bool(cfg.get("drop_cv_only", True))
        self._tracks: list[dict] = []       # {"box": tuple, "hits": int, "last": float}
        self.counters = {"in": 0, "out": 0, "rej_conf": 0, "rej_size": 0,
                         "rej_roi": 0, "rej_source": 0, "rej_unstable": 0}

    def reset(self) -> None:
        self._tracks = []

    def reset_stats(self) -> None:
        for k in self.counters:
            self.counters[k] = 0

    def snapshot(self) -> dict:
        return dict(self.counters, tracks=len(self._tracks), stable_frames=self.stable_frames)

    def _stage1(self, obj, fw: int, fh: int) -> str:
        """Return reject reason or '' when the object passes static filters."""
        if not self.enabled:
            return ""
        if float(obj.conf) < self.min_conf:
            return "rej_conf"
        w = float(obj.width)
        h = float(obj.height)
        area = w * h
        if w < self.min_w or h < self.min_h or area < self.min_area:
            return "rej_size"
        if w > self.max_w_frac * fw or h > self.max_h_frac * fh:
            return "rej_size"
        if self.drop_cv_only and obj.source == "cv":
            return "rej_source"
        cx = obj.cx / max(1.0, float(fw))
        cy = obj.cy / max(1.0, float(fh))
        rx1, ry1, rx2, ry2 = self.roi
        if not (rx1 <= cx <= rx2 and ry1 <= cy <= ry2):
            return "rej_roi"
        return ""

    def apply(self, objects: list, fw: int, fh: int, now: float) -> list:
        if not self.enabled:
            self.counters["in"] += len(objects)
            self.counters["out"] += len(objects)
            return list(objects)
        passing: list = []
        for obj in objects:
            self.counters["in"] += 1
            reason = self._stage1(obj, fw, fh)
            if reason:
                self.counters[reason] += 1
            else:
                passing.append(obj)
        if self.stable_frames <= 1:
            self._tracks = [{"box": (o.x1, o.y1, o.x2, o.y2), "hits": 1, "last": now} for o in passing]
            self.counters["out"] += len(passing)
            return passing
        used: set[int] = set()
        new_tracks: list[dict] = []
        out: list = []
        for obj in passing:
            box = (obj.x1, obj.y1, obj.x2, obj.y2)
            best_i, best_v = -1, 0.0
            for i, tr in enumerate(self._tracks):
                if i in used:
                    continue
                v = _iou_box(box, tr["box"])
                if v > best_v:
                    best_v, best_i = v, i
            if best_i >= 0 and best_v >= 0.2:
                used.add(best_i)
                hits = int(self._tracks[best_i]["hits"]) + 1
            else:
                hits = 1
            new_tracks.append({"box": box, "hits": hits, "last": now})
            if hits >= self.stable_frames:
                out.append(obj)
                self.counters["out"] += 1
            else:
                self.counters["rej_unstable"] += 1
        self._tracks = new_tracks
        return out


def make_target_filter(cfg: dict | None) -> TargetFilter | None:
    if not isinstance(cfg, dict) or not cfg:
        return None
    if not cfg.get("enabled", True):
        return None
    return TargetFilter(cfg)
