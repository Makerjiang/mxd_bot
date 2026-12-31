"""边缘检测怪物兜底识别（参考本地边缘检测资料的 HSV 画像 + 轮廓 + 0.3x 模板双门槛）。

定位：YOLO 为主识别；本模块作为可选兜底，只追加与 YOLO 框无重叠的候选，不替代 YOLO。
- 模板目录：支持 doc03 风格子目录 `<name>/mob.png` 或 `<name>/mob_global.png`
- 画像目录：可选 `*.json`，含 `hsv_ranges`/`hsv_lower`+`hsv_upper` 与面积阈值
- 缺模板/画像时 available=False，调用方保持原逻辑，不报错、不占用推理
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Optional

import cv2
import numpy as np

cv2.setNumThreads(1)


@dataclass
class EdgeDetection:
    x1: float
    y1: float
    x2: float
    y2: float
    conf: float
    label: str
    score_color: float = 0.0
    score_template: float = 0.0


@dataclass
class EdgeTemplate:
    name: str
    gray: np.ndarray
    mask: np.ndarray
    coarse_gray: np.ndarray
    coarse_mask: np.ndarray
    w: int
    h: int
    cw: int
    ch: int
    hsv_ranges: list = field(default_factory=list)


def _imread_bgra(path: str) -> Optional[np.ndarray]:
    try:
        raw = np.fromfile(path, dtype=np.uint8)
        if raw.size == 0:
            return None
        return cv2.imdecode(raw, cv2.IMREAD_UNCHANGED)
    except Exception:  # noqa: BLE001
        return None


def _parse_hsv_ranges(obj: dict) -> list[tuple[np.ndarray, np.ndarray]]:
    ranges = []
    if isinstance(obj.get("hsv_ranges"), list):
        for item in obj["hsv_ranges"]:
            try:
                lo, hi = item if isinstance(item, (list, tuple)) and len(item) == 2 else (item.get("lo"), item.get("hi"))
                ranges.append((np.array(lo, dtype=np.uint8), np.array(hi, dtype=np.uint8)))
            except Exception:  # noqa: BLE001
                continue
    if obj.get("hsv_lower") is not None and obj.get("hsv_upper") is not None:
        ranges.append((np.array(obj["hsv_lower"], dtype=np.uint8),
                       np.array(obj["hsv_upper"], dtype=np.uint8)))
    return ranges


class EdgeMonsterDetector:
    def __init__(self, templates_dir: str | None = None, profiles_dir: str | None = None,
                 coarse_scale: float = 0.3, coarse_thresh: float = 0.55,
                 fine_thresh: float = 0.62, color_thresh: float = 0.35,
                 nms_iou: float = 0.35, max_templates: int = 24,
                 max_detect: int = 20, suppress_iou: float = 0.3,
                 min_contour_area: int = 60, max_contour_area: int = 60000):
        self.templates_dir = templates_dir or ""
        self.profiles_dir = profiles_dir or ""
        self.coarse_scale = float(coarse_scale)
        self.coarse_thresh = float(coarse_thresh)
        self.fine_thresh = float(fine_thresh)
        self.color_thresh = float(color_thresh)
        self.nms_iou = float(nms_iou)
        self.max_templates = int(max_templates)
        self.max_detect = int(max_detect)
        self.suppress_iou = float(suppress_iou)
        self.min_contour_area = int(min_contour_area)
        self.max_contour_area = int(max_contour_area)
        self.templates: list[EdgeTemplate] = []
        self.profiles: list[dict] = []
        self.available = False
        self.reason = "not_loaded"
        self.last_ms = 0.0
        self.load()

    # ---- loading ----
    def load(self) -> None:
        self.templates = []
        self.profiles = []
        profile_map: dict[str, list] = {}
        if self.profiles_dir and os.path.isdir(self.profiles_dir):
            for name in sorted(os.listdir(self.profiles_dir)):
                if not name.lower().endswith(".json"):
                    continue
                p = os.path.join(self.profiles_dir, name)
                try:
                    with open(p, "r", encoding="utf-8-sig") as fh:
                        data = json.load(fh)
                    if not isinstance(data, dict):
                        continue
                    ranges = _parse_hsv_ranges(data)
                    if not ranges:
                        continue
                    pname = str(data.get("name") or os.path.splitext(name)[0])
                    rec = {"name": pname, "ranges": ranges,
                           "min_area": int(data.get("min_area", self.min_contour_area)),
                           "max_area": int(data.get("max_area", self.max_contour_area))}
                    self.profiles.append(rec)
                    profile_map[pname] = ranges
                except Exception:  # noqa: BLE001
                    continue
        if self.templates_dir and os.path.isdir(self.templates_dir):
            entries = sorted(os.listdir(self.templates_dir))
            for name in entries:
                if len(self.templates) >= self.max_templates:
                    break
                sub = os.path.join(self.templates_dir, name)
                tname = name
                path = None
                if os.path.isdir(sub):
                    for cand in ("mob.png", "mob_global.png"):
                        cp = os.path.join(sub, cand)
                        if os.path.isfile(cp):
                            path = cp
                            break
                elif name.lower().endswith(".png"):
                    path = sub
                if not path:
                    continue
                img = _imread_bgra(path)
                if img is None or img.shape[0] < 6 or img.shape[1] < 6:
                    continue
                if img.ndim == 2:
                    gray = img
                    alpha = None
                elif img.shape[2] == 4:
                    alpha = img[..., 3]
                    gray = cv2.cvtColor(img[..., :3], cv2.COLOR_BGR2GRAY)
                else:
                    alpha = None
                    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                mask = (alpha > 50).astype(np.uint8) * 255 if alpha is not None else np.full(gray.shape, 255, np.uint8)
                if float(cv2.countNonZero(mask)) < 12:
                    continue
                cw = max(3, int(round(gray.shape[1] * self.coarse_scale)))
                ch = max(3, int(round(gray.shape[0] * self.coarse_scale)))
                cg = cv2.resize(gray, (cw, ch), interpolation=cv2.INTER_AREA)
                cm = cv2.resize(mask, (cw, ch), interpolation=cv2.INTER_NEAREST)
                self.templates.append(EdgeTemplate(
                    name=os.path.splitext(tname)[0], gray=gray, mask=mask,
                    coarse_gray=cg, coarse_mask=cm, w=gray.shape[1], h=gray.shape[0],
                    cw=cw, ch=ch, hsv_ranges=profile_map.get(os.path.splitext(tname)[0], [])))
        self.available = bool(self.templates or self.profiles)
        if not self.available:
            self.reason = "no_templates_or_profiles"
        else:
            self.reason = ""

    def status(self) -> dict:
        return {
            "available": bool(self.available),
            "reason": self.reason,
            "templates": len(self.templates),
            "profiles": len(self.profiles),
            "last_ms": round(self.last_ms, 2),
        }

    # ---- helpers ----
    def _color_boxes(self, frame_bgr: np.ndarray) -> list[EdgeDetection]:
        if frame_bgr is None or frame_bgr.size == 0 or not self.profiles:
            return []
        hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
        out: list[EdgeDetection] = []
        for prof in self.profiles:
            mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
            for lo, hi in prof["ranges"]:
                mask |= cv2.inRange(hsv, lo, hi)
            if cv2.countNonZero(mask) == 0:
                continue
            k = np.ones((3, 3), np.uint8)
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)
            cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for c in cnts:
                area = cv2.contourArea(c)
                if area < prof["min_area"] or area > prof["max_area"]:
                    continue
                x, y, w, h = cv2.boundingRect(c)
                if w < 6 or h < 6:
                    continue
                area_ratio = area / max(1.0, float(w * h))
                if area_ratio < max(0.2, self.color_thresh * 0.5):
                    continue
                score_c = min(1.0, max(0.0, 0.5 * area_ratio + 0.5 * min(1.0, area / max(1.0, float(prof["min_area"]) * 4))))
                out.append(EdgeDetection(float(x), float(y), float(x + w), float(y + h),
                                         score_c, prof["name"], score_color=score_c))
        return self._nms(out)

    def _template_boxes(self, frame_bgr: np.ndarray) -> list[EdgeDetection]:
        if frame_bgr is None or frame_bgr.size == 0 or not self.templates:
            return []
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY) if frame_bgr.ndim == 3 else frame_bgr
        fh, fw = gray.shape[:2]
        cw = max(8, int(round(fw * self.coarse_scale)))
        ch = max(8, int(round(fh * self.coarse_scale)))
        cgray = cv2.resize(gray, (cw, ch), interpolation=cv2.INTER_AREA)
        out: list[EdgeDetection] = []
        for tpl in self.templates:
            if tpl.cw >= cw or tpl.ch >= ch:
                continue
            res = _match_masked(cgray, tpl.coarse_gray, tpl.coarse_mask)
            _, maxv, _, maxloc = cv2.minMaxLoc(res)
            if not np.isfinite(maxv) or maxv < self.coarse_thresh:
                continue
            # refine in a local full-res ROI
            cx = int(maxloc[0] / self.coarse_scale)
            cy = int(maxloc[1] / self.coarse_scale)
            pad = 8
            rx1 = max(0, cx - pad)
            ry1 = max(0, cy - pad)
            rx2 = min(fw, cx + tpl.w + pad)
            ry2 = min(fh, cy + tpl.h + pad)
            if rx2 - rx1 < tpl.w or ry2 - ry1 < tpl.h:
                continue
            roi = gray[ry1:ry2, rx1:rx2]
            fres = _match_masked(roi, tpl.gray, tpl.mask)
            if fres.size == 0:
                continue
            _, fscore, _, floc = cv2.minMaxLoc(fres)
            if not np.isfinite(fscore) or fscore < self.fine_thresh:
                continue
            x = float(rx1 + floc[0])
            y = float(ry1 + floc[1])
            conf = float(fscore)
            if tpl.hsv_ranges:
                sub = frame_bgr[int(y):int(y + tpl.h), int(x):int(x + tpl.w)]
                if sub.size == 0:
                    continue
                hsv = cv2.cvtColor(sub, cv2.COLOR_BGR2HSV)
                cm = np.zeros(hsv.shape[:2], dtype=np.uint8)
                for lo, hi in tpl.hsv_ranges:
                    cm |= cv2.inRange(hsv, lo, hi)
                ratio = float(cv2.countNonZero(cm & tpl.mask)) / max(1.0, float(cv2.countNonZero(tpl.mask)))
                if ratio < self.color_thresh:
                    continue
                conf = 0.6 * conf + 0.4 * ratio
            out.append(EdgeDetection(x, y, x + tpl.w, y + tpl.h, conf, tpl.name))
        return self._nms(out)

    def _nms(self, dets: list[EdgeDetection]) -> list[EdgeDetection]:
        dets = sorted(dets, key=lambda d: d.conf, reverse=True)
        kept: list[EdgeDetection] = []
        for d in dets:
            ab = (d.x1, d.y1, d.x2, d.y2)
            drop = False
            for k in kept:
                if _iou(ab, (k.x1, k.y1, k.x2, k.y2)) >= self.nms_iou:
                    drop = True
                    break
            if not drop:
                kept.append(d)
            if len(kept) >= self.max_detect:
                break
        return kept

    def detect(self, frame_bgr: np.ndarray, exclude_boxes: list | None = None) -> list[EdgeDetection]:
        """Return edge detections not overlapping YOLO boxes >= suppress_iou."""
        if not self.available or frame_bgr is None or frame_bgr.size == 0:
            return []
        import time as _time
        t0 = _time.perf_counter()
        dets = self._color_boxes(frame_bgr) + self._template_boxes(frame_bgr)
        dets = self._nms(dets)
        suppressed = list(exclude_boxes or [])
        out: list[EdgeDetection] = []
        for d in dets:
            box = (d.x1, d.y1, d.x2, d.y2)
            if any(_iou(box, _norm_existing(b)) >= self.suppress_iou for b in suppressed):
                continue
            out.append(d)
        self.last_ms = (_time.perf_counter() - t0) * 1000.0
        return out[:self.max_detect]


def _match_masked(image: np.ndarray, tpl: np.ndarray, mask: np.ndarray | None) -> np.ndarray:
    """TM_CCOEFF_NORMED matching; avoid OpenCV full-255 mask inf bug."""
    if mask is None:
        res = cv2.matchTemplate(image, tpl, cv2.TM_CCOEFF_NORMED)
    elif int(cv2.countNonZero(mask)) >= int(mask.size):
        res = cv2.matchTemplate(image, tpl, cv2.TM_CCOEFF_NORMED)
    else:
        res = cv2.matchTemplate(image, tpl, cv2.TM_CCOEFF_NORMED, mask=mask)
    res = np.nan_to_num(res, nan=0.0, posinf=0.0, neginf=0.0)
    res = np.clip(res, 0.0, 1.0)
    return res


def _norm_existing(b) -> tuple[float, float, float, float]:
    if hasattr(b, "x1"):
        return (float(b.x1), float(b.y1), float(b.x2), float(b.y2))
    if isinstance(b, (list, tuple)) and len(b) == 4:
        if all(v <= 1.0 for v in b):
            return tuple(float(v) for v in b)  # normalized; caller should pass pixel boxes
        return tuple(float(v) for v in b)
    return (0.0, 0.0, 0.0, 0.0)


def _iou(a, b) -> float:
    xx1, yy1 = max(a[0], b[0]), max(a[1], b[1])
    xx2, yy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, xx2 - xx1) * max(0.0, yy2 - yy1)
    if inter <= 0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / max(1e-9, area_a + area_b - inter)


def build_edge_detector(cfg: dict | None) -> EdgeMonsterDetector | None:
    cfg = cfg or {}
    if not cfg.get("enabled", False):
        return None
    return EdgeMonsterDetector(
        templates_dir=cfg.get("templates_dir") or None,
        profiles_dir=cfg.get("profiles_dir") or None,
        coarse_scale=float(cfg.get("coarse_scale", 0.3)),
        coarse_thresh=float(cfg.get("coarse_thresh", 0.55)),
        fine_thresh=float(cfg.get("fine_thresh", 0.62)),
        color_thresh=float(cfg.get("color_thresh", 0.35)),
        nms_iou=float(cfg.get("nms_iou", 0.35)),
        max_templates=int(cfg.get("max_templates", 24)),
        max_detect=int(cfg.get("max_detect", 20)),
        suppress_iou=float(cfg.get("suppress_iou", 0.3)),
        min_contour_area=int(cfg.get("min_contour_area", 60)),
        max_contour_area=int(cfg.get("max_contour_area", 60000)),
    )
