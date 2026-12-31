"""Doc 03: multi-scale monster template matching + MOT tracking + attack freshness gate.

Components:
- auto_extract_anchor_feature (Sobel gradient energy anchor)
- MonsterTemplateMatcher (pyramid coarse->fine matching, alpha masks, NMS 0.35, exclusion masks)
- TrackedMob (inertial prediction, EMA smoothing, lifecycle)
- MonsterTarget / MonsterDetectionBatch
- is_fresh_attack_observation (hard freshness gate)
- MobMOTTracker (greedy association, miss counting)
- TargetLocker (attack box + facing priority + hold latch 150ms)
- AsyncMonsterDetector (worker pool + generation guard)
"""
from __future__ import annotations

import os
import time
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from typing import Any, Optional, Tuple

import cv2
import numpy as np

NMS_THRESHOLD = 0.35
ATTACK_OBSERVATION_MAX_AGE_SEC = 0.50
ATTACK_OBSERVATION_MAX_MISSES = 20
HOLD_LATCH_SEC = 0.15


def auto_extract_anchor_feature(gray: np.ndarray, alpha: Optional[np.ndarray] = None) -> Tuple[int, int, int, int]:
    """Sobel gradient-energy anchor on upper 75% of the sprite (doc 03 section 3.2)."""
    h, w = gray.shape[:2]
    mask = (alpha > 50).astype(np.float32) if alpha is not None else np.ones((h, w), dtype=np.float32)
    eroded_mask = cv2.erode(mask, np.ones((3, 3), np.uint8))
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = np.sqrt(gx ** 2 + gy ** 2) * eroded_mask
    fw = max(16, int(w * 0.32))
    fh = max(14, int(h * 0.32))
    fw = min(fw, w)
    fh = min(fh, h)
    upper = max(1, int(h * 0.75))
    valid_grad = grad_mag[:upper, :]
    kernel = np.ones((fh, fw), dtype=np.float32)
    energy_map = cv2.filter2D(valid_grad, -1, kernel, borderType=cv2.BORDER_CONSTANT)
    _, _, _, max_loc = cv2.minMaxLoc(energy_map)
    fx = max(0, min(w - fw, max_loc[0] - fw // 2))
    fy = max(0, min(h - fh, max_loc[1] - fh // 2))
    return int(fx), int(fy), int(fw), int(fh)


@dataclass
class MonsterDetection:
    name: str
    bbox: Tuple[int, int, int, int]
    score: float

    @property
    def cx(self) -> float:
        return float(self.bbox[0]) + float(self.bbox[2]) / 2.0

    @property
    def cy(self) -> float:
        return float(self.bbox[1]) + float(self.bbox[3]) / 2.0


@dataclass(frozen=True)
class MonsterDetectionBatch:
    detections: Tuple[MonsterDetection, ...] = ()
    generation: int = 0
    timestamp: float = 0.0
    proc_time_ms: float = 0.0


@dataclass
class TrackedMob:
    track_id: int
    name: str
    bbox: Tuple[int, int, int, int]
    cx: float
    cy: float
    w: float
    h: float
    score: float
    vx: float = 0.0
    vy: float = 0.0
    hits: int = 1
    time_since_update_sec: float = 0.0
    last_update_ts: float = field(default_factory=time.perf_counter)
    last_track_ts: float = field(default_factory=time.perf_counter)
    consecutive_full_scan_misses: int = 0
    attack_observation_hard_timeout_sec: float = ATTACK_OBSERVATION_MAX_AGE_SEC
    attack_observation_hard_timeout_enabled: bool = True

    def predict(self, dt_sec: float) -> None:
        dt = max(0.0, float(dt_sec))
        decay = max(0.2, 1.0 - dt * 3.0)
        self.cx += self.vx * dt * 60.0 * decay
        self.cy += self.vy * dt * 60.0 * decay
        self.bbox = (int(self.cx - self.w / 2), int(self.cy - self.h / 2), int(self.w), int(self.h))
        self.time_since_update_sec += dt
        self.last_track_ts += dt

    def update(self, det_bbox: Tuple[int, int, int, int], det_score: float,
               det_name: str, current_ts: float) -> None:
        new_w, new_h = float(det_bbox[2]), float(det_bbox[3])
        new_cx = float(det_bbox[0]) + new_w / 2.0
        new_cy = float(det_bbox[1]) + new_h / 2.0
        dt = max(0.005, float(current_ts) - float(self.last_update_ts))
        inst_vx = (new_cx - self.cx) / (dt * 60.0)
        inst_vy = (new_cy - self.cy) / (dt * 60.0)
        self.vx = 0.35 * self.vx + 0.65 * inst_vx
        self.vy = 0.35 * self.vy + 0.65 * inst_vy
        self.cx = 0.75 * new_cx + 0.25 * self.cx
        self.cy = 0.75 * new_cy + 0.25 * self.cy
        self.w = 0.7 * new_w + 0.3 * self.w
        self.h = 0.7 * new_h + 0.3 * self.h
        self.bbox = (int(self.cx - self.w / 2), int(self.cy - self.h / 2), int(self.w), int(self.h))
        self.score = float(det_score)
        self.name = det_name or self.name
        self.hits += 1
        self.time_since_update_sec = 0.0
        self.last_update_ts = float(current_ts)
        self.last_track_ts = float(current_ts)
        self.consecutive_full_scan_misses = 0


@dataclass
class MonsterTarget:
    name: str
    bbox: Tuple[int, int, int, int]
    center: Tuple[int, int]
    score: float
    distance: float
    is_in_attack_range: bool = False
    relative_direction: str = "right"
    track_id: Optional[int] = None
    last_update_ts: float = 0.0
    last_track_ts: float = 0.0
    consecutive_full_scan_misses: int = 0
    is_fresh_for_attack: bool = False


def is_fresh_attack_observation(target: Any, now: Optional[float] = None) -> bool:
    """Doc 03 section 6 hard gate."""
    current = time.perf_counter() if now is None else float(now)
    last_update = float(getattr(target, "last_update_ts", 0.0))
    obs_age = current - last_update
    max_age = float(getattr(target, "attack_observation_hard_timeout_sec", ATTACK_OBSERVATION_MAX_AGE_SEC))
    if obs_age > max_age:
        return False
    track_age = current - float(getattr(target, "last_track_ts", 0.0))
    if track_age <= 0.30 and obs_age <= max_age:
        return True
    misses = int(getattr(target, "consecutive_full_scan_misses", 0))
    return misses <= ATTACK_OBSERVATION_MAX_MISSES and obs_age <= max_age


def _iou_xywh(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> float:
    ax1, ay1, aw, ah = a
    bx1, by1, bw, bh = b
    ax2, ay2 = ax1 + aw, ay1 + ah
    bx2, by2 = bx1 + bw, by1 + bh
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0:
        return 0.0
    union = max(1e-9, aw * ah + bw * bh - inter)
    return inter / union


def nms_detections(detections: list[MonsterDetection], iou_thr: float = NMS_THRESHOLD,
                   max_keep: int = 50) -> list[MonsterDetection]:
    order = sorted(detections, key=lambda d: -d.score)
    kept: list[MonsterDetection] = []
    for det in order:
        if any(_iou_xywh(det.bbox, k.bbox) > iou_thr for k in kept):
            continue
        kept.append(det)
        if len(kept) >= max_keep:
            break
    return kept


def _imread_bgra(path: str) -> Optional[np.ndarray]:
    try:
        raw = np.fromfile(path, dtype=np.uint8)
        if raw.size == 0:
            return None
        return cv2.imdecode(raw, cv2.IMREAD_UNCHANGED)
    except Exception:  # noqa: BLE001
        return None


class MonsterTemplateMatcher:
    """Coarse (0.6x) -> fine (full res) masked template matching with NMS."""

    def __init__(self, templates_dir: str, scale: float = 1.41,
                 coarse_scale: float = 0.6, coarse_thresh: float = 0.55,
                 fine_thresh: float = 0.62, nms_iou: float = NMS_THRESHOLD,
                 template_scales: Tuple[float, ...] = (0.9, 1.0, 1.1),
                 max_peaks_per_template: int = 4):
        self.templates_dir = str(templates_dir)
        self.scale = float(scale)
        self.coarse_scale = float(coarse_scale)
        self.coarse_thresh = float(coarse_thresh)
        self.fine_thresh = float(fine_thresh)
        self.nms_iou = float(nms_iou)
        self.template_scales = tuple(float(s) for s in template_scales)
        self.max_peaks_per_template = int(max_peaks_per_template)
        self.templates: list[dict] = []
        self.anchors: dict[str, Tuple[int, int, int, int]] = {}
        self._load_templates()

    def _make_variant(self, base_gray: np.ndarray, base_mask: np.ndarray, factor: float) -> Optional[dict]:
        w = max(4, int(round(base_gray.shape[1] * factor)))
        h = max(4, int(round(base_gray.shape[0] * factor)))
        if w >= base_gray.shape[1] and h >= base_gray.shape[0] and factor == 1.0:
            gray = base_gray
            mask = base_mask
        else:
            gray = cv2.resize(base_gray, (w, h), interpolation=cv2.INTER_AREA if factor < 1 else cv2.INTER_LINEAR)
            mask = cv2.resize(base_mask, (w, h), interpolation=cv2.INTER_NEAREST)
        cw = max(3, int(round(w * self.coarse_scale)))
        ch = max(3, int(round(h * self.coarse_scale)))
        c_gray = cv2.resize(gray, (cw, ch), interpolation=cv2.INTER_AREA)
        c_mask = cv2.resize(mask, (cw, ch), interpolation=cv2.INTER_NEAREST)
        return {"gray": gray, "mask": mask, "coarse_gray": c_gray, "coarse_mask": c_mask,
                "w": w, "h": h, "cw": cw, "ch": ch}

    def _load_templates(self) -> None:
        self.templates = []
        self.anchors = {}
        if not os.path.isdir(self.templates_dir):
            return
        for name in sorted(os.listdir(self.templates_dir)):
            sub = os.path.join(self.templates_dir, name)
            if not os.path.isdir(sub):
                continue
            local_png = os.path.join(sub, "mob.png")
            global_png = os.path.join(sub, "mob_global.png")
            path = local_png if os.path.isfile(local_png) else global_png
            if not os.path.isfile(path):
                continue
            img = _imread_bgra(path)
            if img is None or img.shape[0] < 6 or img.shape[1] < 6:
                continue
            if img.ndim == 2:
                gray = img
                alpha = None
            elif img.shape[2] == 4:
                alpha = img[..., 3].copy()
                gray = cv2.cvtColor(img[..., :3], cv2.COLOR_BGR2GRAY)
            else:
                alpha = None
                gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            mask = (alpha > 50).astype(np.uint8) * 255 if alpha is not None else np.full(gray.shape, 255, np.uint8)
            if alpha is not None:
                self.anchors[name] = auto_extract_anchor_feature(gray, alpha)
            else:
                self.anchors[name] = (0, 0, gray.shape[1], gray.shape[0])
            for ts in self.template_scales:
                v = self._make_variant(gray, mask, float(ts) * self.scale)
                if v is None:
                    continue
                v["name"] = name
                v["scale"] = float(ts) * self.scale
                self.templates.append(v)

    @staticmethod
    def _top_peaks(res: np.ndarray, min_score: float, k: int, sx: int, sy: int) -> list[tuple[float, int, int]]:
        out: list[tuple[float, int, int]] = []
        rh, rw = res.shape[:2]
        for _ in range(k):
            _, score, _, xy = cv2.minMaxLoc(res)
            if score < min_score:
                break
            x, y = int(xy[0]), int(xy[1])
            out.append((float(score), x, y))
            res[max(0, y - sy):min(rh, y + sy + 1), max(0, x - sx):min(rw, x + sx + 1)] = -1.0
        return out

    def detect(self, frame_bgr: np.ndarray, exclude_rects_norm: Optional[list] = None,
               max_detect: int = 40) -> list[MonsterDetection]:
        if frame_bgr is None or frame_bgr.size == 0 or not self.templates:
            return []
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY) if frame_bgr.ndim == 3 else frame_bgr
        fh, fw = gray.shape[:2]
        allowed = np.full((fh, fw), 255, dtype=np.uint8)
        for r in list(exclude_rects_norm or []):
            try:
                x1, y1, x2, y2 = [float(v) for v in r[:4]]
            except Exception:  # noqa: BLE001
                continue
            xa, ya, xb, yb = max(0, int(x1 * fw)), max(0, int(y1 * fh)), min(fw, int(x2 * fw)), min(fh, int(y2 * fh))
            if xb > xa and yb > ya:
                allowed[ya:yb, xa:xb] = 0
        coarse = cv2.resize(gray, (max(1, int(round(fw * self.coarse_scale))),
                                   max(1, int(round(fh * self.coarse_scale)))), interpolation=cv2.INTER_AREA)
        c_allowed = cv2.resize(allowed, (coarse.shape[1], coarse.shape[0]), interpolation=cv2.INTER_NEAREST)
        raw: list[MonsterDetection] = []
        for tpl in self.templates:
            cg, cm = tpl["coarse_gray"], tpl["coarse_mask"]
            if cg.shape[0] >= coarse.shape[0] or cg.shape[1] >= coarse.shape[1]:
                continue
            try:
                c_res = cv2.matchTemplate(coarse, cg, cv2.TM_CCORR_NORMED, mask=cm)
            except cv2.error:
                continue
            if c_res.size == 0:
                continue
            c_res = c_res.copy()
            ca = c_allowed[:c_res.shape[0], :c_res.shape[1]]
            c_res[ca == 0] = -1.0
            peaks = self._top_peaks(c_res, self.coarse_thresh, self.max_peaks_per_template,
                                    max(1, cg.shape[1] // 2), max(1, cg.shape[0] // 2))
            fg, fm = tpl["gray"], tpl["mask"]
            tw, th = tpl["w"], tpl["h"]
            for _score, px, py in peaks:
                fx = int(round(px / self.coarse_scale))
                fy = int(round(py / self.coarse_scale))
                pad = 4
                x1, y1 = max(0, fx - pad), max(0, fy - pad)
                x2, y2 = min(fw, fx + tw + pad), min(fh, fy + th + pad)
                if x2 - x1 < tw or y2 - y1 < th:
                    continue
                roi = gray[y1:y2, x1:x2]
                try:
                    f_res = cv2.matchTemplate(roi, fg, cv2.TM_CCORR_NORMED, mask=fm)
                except cv2.error:
                    continue
                if f_res.size == 0:
                    continue
                _, f_score, _, f_xy = cv2.minMaxLoc(f_res)
                if float(f_score) < self.fine_thresh:
                    continue
                bx, by = x1 + int(f_xy[0]), y1 + int(f_xy[1])
                if allowed[min(fh - 1, by + th // 2), min(fw - 1, bx + tw // 2)] == 0:
                    continue
                raw.append(MonsterDetection(name=tpl["name"], bbox=(int(bx), int(by), int(tw), int(th)),
                                            score=float(f_score)))
        kept = nms_detections(raw, iou_thr=self.nms_iou, max_keep=max_detect)
        return kept

    def detect_batch(self, frame_bgr: np.ndarray, generation: int = 0,
                     exclude_rects_norm: Optional[list] = None,
                     timestamp: Optional[float] = None) -> MonsterDetectionBatch:
        t0 = time.perf_counter()
        dets = self.detect(frame_bgr, exclude_rects_norm=exclude_rects_norm)
        proc_ms = (time.perf_counter() - t0) * 1000.0
        return MonsterDetectionBatch(detections=tuple(dets), generation=int(generation),
                                     timestamp=time.perf_counter() if timestamp is None else float(timestamp),
                                     proc_time_ms=proc_ms)


class AsyncMonsterDetector:
    """Background worker pool with generation guard; consumer only gets the latest batch."""

    def __init__(self, matcher: MonsterTemplateMatcher, max_workers: int = 4,
                 exclude_rects_norm: Optional[list] = None):
        self.matcher = matcher
        self.exclude_rects_norm = exclude_rects_norm
        self._pool = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="mob-detect")
        self._lock = threading.Lock()
        self._latest: Optional[MonsterDetectionBatch] = None
        self._gen = 0

    def submit(self, frame_bgr: np.ndarray, generation: Optional[int] = None) -> int:
        with self._lock:
            if generation is None:
                self._gen += 1
                generation = self._gen
            elif generation > self._gen:
                self._gen = generation
            gen = int(generation)
        frame = frame_bgr.copy() if frame_bgr is not None else None

        def _work():
            batch = self.matcher.detect_batch(frame, generation=gen,
                                              exclude_rects_norm=self.exclude_rects_norm)
            with self._lock:
                if self._latest is None or batch.generation >= self._latest.generation:
                    self._latest = batch
            return batch

        self._pool.submit(_work)
        return gen

    def latest(self) -> Optional[MonsterDetectionBatch]:
        with self._lock:
            return self._latest

    def bump_generation(self) -> int:
        with self._lock:
            self._gen += 1
            return self._gen

    def close(self) -> None:
        self._pool.shutdown(wait=False)


class MobMOTTracker:
    def __init__(self, tracker_buffer_ms: float = 120.0, match_dist_px: float = 65.0):
        self.tracker_buffer_sec = max(0.0, float(tracker_buffer_ms)) / 1000.0
        self.match_dist_px = float(match_dist_px)
        self.tracks: list[TrackedMob] = []
        self._next_id = 1
        self.last_scan_count = 0

    def reset(self) -> None:
        self.tracks = []
        self._next_id = 1

    def update(self, detections: list, now: Optional[float] = None) -> list[TrackedMob]:
        current = time.perf_counter() if now is None else float(now)
        dets: list[MonsterDetection] = []
        for d in detections or []:
            if isinstance(d, MonsterDetection):
                dets.append(d)
            elif isinstance(d, dict):
                dets.append(MonsterDetection(name=str(d.get("name", "")),
                                             bbox=tuple(int(v) for v in d["bbox"]),
                                             score=float(d.get("score", 0.0))))
        self.last_scan_count = len(dets)
        for tr in self.tracks:
            dt = max(0.0, current - tr.last_track_ts)
            if dt > 0:
                tr.predict(dt)
        pairs = []
        for ti, tr in enumerate(self.tracks):
            for di, det in enumerate(dets):
                dist = ((tr.cx - det.cx) ** 2 + (tr.cy - det.cy) ** 2) ** 0.5
                iou = _iou_xywh(tr.bbox, det.bbox)
                if dist < self.match_dist_px or iou > 0.2:
                    pairs.append((dist, -iou, ti, di))
        pairs.sort()
        used_t: set[int] = set()
        used_d: set[int] = set()
        for _dist, _niou, ti, di in pairs:
            if ti in used_t or di in used_d:
                continue
            used_t.add(ti)
            used_d.add(di)
            det = dets[di]
            self.tracks[ti].update(det.bbox, det.score, det.name, current)
        for ti, tr in enumerate(self.tracks):
            if ti not in used_t:
                tr.consecutive_full_scan_misses += 1
        for di, det in enumerate(dets):
            if di in used_d:
                continue
            w, h = float(det.bbox[2]), float(det.bbox[3])
            self.tracks.append(TrackedMob(
                track_id=self._next_id, name=det.name, bbox=tuple(int(v) for v in det.bbox),
                cx=det.cx, cy=det.cy, w=w, h=h, score=det.score,
                last_update_ts=current, last_track_ts=current))
            self._next_id += 1
        kept: list[TrackedMob] = []
        for tr in self.tracks:
            expired = tr.time_since_update_sec > self.tracker_buffer_sec
            if expired or tr.consecutive_full_scan_misses >= 3:
                continue
            kept.append(tr)
        self.tracks = kept
        return self.tracks

    def build_targets(self, player_pos: Tuple[float, float], attack_box: Optional[Tuple[float, float, float, float]],
                      facing: int = 1, now: Optional[float] = None) -> list[MonsterTarget]:
        current = time.perf_counter() if now is None else float(now)
        px, py = float(player_pos[0]), float(player_pos[1])
        out: list[MonsterTarget] = []
        for tr in self.tracks:
            cx, cy = int(round(tr.cx)), int(round(tr.cy))
            inside = False
            if attack_box is not None:
                bx, by, bw, bh = [float(v) for v in attack_box]
                inside = bx <= tr.cx <= bx + bw and by <= tr.cy <= by + bh
            fresh = is_fresh_attack_observation(tr, current)
            out.append(MonsterTarget(
                name=tr.name, bbox=tuple(int(v) for v in tr.bbox), center=(cx, cy),
                score=float(tr.score),
                distance=float(((tr.cx - px) ** 2 + (tr.cy - py) ** 2) ** 0.5),
                is_in_attack_range=bool(inside),
                relative_direction="right" if tr.cx >= px else "left",
                track_id=tr.track_id, last_update_ts=tr.last_update_ts,
                last_track_ts=tr.last_track_ts,
                consecutive_full_scan_misses=tr.consecutive_full_scan_misses,
                is_fresh_for_attack=bool(fresh)))
        return out


class TargetLocker:
    def __init__(self, hold_sec: float = HOLD_LATCH_SEC):
        self.hold_sec = float(hold_sec)
        self._locked_id: Optional[int] = None
        self._locked_until: float = 0.0

    def reset(self) -> None:
        self._locked_id = None
        self._locked_until = 0.0

    def select(self, targets: list[MonsterTarget], facing: int, now: float) -> Optional[MonsterTarget]:
        if self._locked_id is not None and now < self._locked_until:
            for t in targets:
                if t.track_id == self._locked_id and t.is_fresh_for_attack:
                    return t
        candidates = [t for t in targets if t.is_in_attack_range and t.is_fresh_for_attack]
        if not candidates:
            return None
        want_dir = "right" if facing >= 0 else "left"
        candidates.sort(key=lambda t: (0 if t.relative_direction == want_dir else 1, t.distance))
        best = candidates[0]
        self._locked_id = best.track_id
        self._locked_until = now + self.hold_sec
        return best


class MonsterPipeline:
    """Facade combining matcher, MOT tracker, freshness targets and hold latch."""

    def __init__(self, matcher: Optional[MonsterTemplateMatcher] = None,
                 tracker: Optional[MobMOTTracker] = None, locker: Optional[TargetLocker] = None):
        self.matcher = matcher
        self.tracker = tracker if tracker is not None else MobMOTTracker()
        self.locker = locker if locker is not None else TargetLocker()

    def process(self, frame_bgr: np.ndarray, player_pos: Tuple[float, float],
                attack_box: Optional[Tuple[float, float, float, float]], facing: int = 1,
                now: Optional[float] = None, generation: int = 0,
                exclude_rects_norm: Optional[list] = None) -> dict:
        current = time.perf_counter() if now is None else float(now)
        t0 = time.perf_counter()
        dets: list[MonsterDetection] = []
        if self.matcher is not None:
            dets = self.matcher.detect(frame_bgr, exclude_rects_norm=exclude_rects_norm)
        self.tracker.update(dets, now=current)
        targets = self.tracker.build_targets(player_pos, attack_box, facing=facing, now=current)
        locked = self.locker.select(targets, facing, current)
        proc_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "batch": MonsterDetectionBatch(detections=tuple(dets), generation=int(generation),
                                           timestamp=current, proc_time_ms=proc_ms),
            "targets": targets,
            "locked_target": locked,
            "proc_time_ms": proc_ms,
        }
