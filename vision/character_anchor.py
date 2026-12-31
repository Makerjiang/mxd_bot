"""Main-viewport character identification (doc 02).

Supports:
- user box-selected nameplate / costume template with feet anchor mapping
- adaptive HSV colour fingerprint extraction
- multi-part overlapping decomposition + consensus voting for occlusion recovery
- multi-candidate disambiguation (template score + colour mismatch + screen-centre prior)
"""
from __future__ import annotations

import json
import os
import time

import cv2
import numpy as np

DEFAULT_DISAMBIGUATION = {"score": 0.55, "color": 0.35, "center": 0.25}


def _imread_unicode(path: str) -> np.ndarray | None:
    try:
        raw = np.fromfile(path, dtype=np.uint8)
        if raw.size == 0:
            return None
        return cv2.imdecode(raw, cv2.IMREAD_COLOR)
    except Exception:  # noqa: BLE001
        return None


def _imwrite_unicode(path: str, img: np.ndarray) -> bool:
    try:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        ok, buf = cv2.imencode(".png", img)
        if not ok:
            return False
        buf.tofile(path)
        return True
    except Exception:  # noqa: BLE001
        return False


def extract_color_fingerprint(template_bgr: np.ndarray) -> dict:
    """HSV colour fingerprint per doc 02 section 3.2."""
    hsv = cv2.cvtColor(template_bgr, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    bg = (v >= 35) & ~((s < 30) & (v > 200))
    if int(bg.sum()) < max(8, template_bgr.shape[0] * template_bgr.shape[1] // 20):
        bg = np.ones(h.shape, dtype=bool)
    h_dom = int(np.median(h[bg]))
    s_dom = int(np.median(s[bg]))
    v_dom = int(np.median(v[bg]))
    return {
        "h": h_dom, "s": s_dom, "v": v_dom,
        "hue_min": max(0, h_dom - 18), "hue_max": min(179, h_dom + 18),
        "sat_min": max(25, s_dom - 75), "val_min": max(35, v_dom - 75),
    }


class CharacterAnchor:
    def __init__(self, template_path: str, meta_path: str,
                 threshold: float = 0.80, runner_margin: float = 0.06,
                 default_exclude_rects_norm: list | None = None,
                 part_min_score: float = 0.60, part_cluster_px: float = 6.0):
        self.template_path = str(template_path)
        self.meta_path = str(meta_path)
        self.threshold = float(threshold)
        self.runner_margin = float(runner_margin)
        self.default_exclude_rects_norm = default_exclude_rects_norm or []
        self.part_min_score = float(part_min_score)
        self.part_cluster_px = float(part_cluster_px)
        self.template: np.ndarray | None = None
        self.meta: dict = {}
        self._parts: list[dict] = []
        self._scaled_cache: dict = {}
        self._load()

    @property
    def configured(self) -> bool:
        return self.template is not None and bool(self.meta)

    @property
    def color_fingerprint(self) -> dict:
        fp = self.meta.get("color_fingerprint")
        if isinstance(fp, dict) and "h" in fp:
            return fp
        if self.template is not None:
            return extract_color_fingerprint(self.template)
        return {}

    def _load(self) -> None:
        if os.path.exists(self.template_path) and os.path.exists(self.meta_path):
            tpl = _imread_unicode(self.template_path)
            try:
                with open(self.meta_path, "r", encoding="utf-8-sig") as fh:
                    meta = json.load(fh)
            except Exception:  # noqa: BLE001
                meta = {}
            if tpl is not None and tpl.size > 0 and meta:
                self.template = tpl
                self.meta = dict(meta)
                if "color_fingerprint" not in self.meta:
                    self.meta["color_fingerprint"] = extract_color_fingerprint(tpl)
                self._build_parts()
                return
        self.template = None
        self.meta = {}
        self._parts = []

    def reload(self) -> None:
        self._load()

    def clear(self) -> None:
        self.template = None
        self.meta = {}
        self._parts = []
        for p in (self.template_path, self.meta_path):
            try:
                if os.path.exists(p):
                    os.remove(p)
            except OSError:
                pass

    def _parts_for_template(self, tpl: np.ndarray) -> list[dict]:
        parts: list[dict] = []
        if tpl is None or tpl.size == 0:
            return parts
        th, tw = tpl.shape[:2]
        hh = th // 2
        bw = max(1, int(round(tw * 0.4)))

        def _rect(x1, y1, x2, y2):
            return int(max(0, x1)), int(max(0, y1)), int(min(tw, x2)), int(min(th, y2))

        specs = [
            ("left", _rect(0, 0, tw // 2, th)),
            ("right", _rect(tw // 2, 0, tw, th)),
            ("mid", _rect(tw // 4, 0, tw - tw // 4, th)),
            ("top_left", _rect(0, 0, bw, hh)),
            ("top_mid", _rect(tw // 2 - bw // 2, 0, tw // 2 + bw - bw // 2, hh)),
            ("top_right", _rect(tw - bw, 0, tw, hh)),
            ("bottom_left", _rect(0, hh, bw, th)),
            ("bottom_mid", _rect(tw // 2 - bw // 2, hh, tw // 2 + bw - bw // 2, th)),
            ("bottom_right", _rect(tw - bw, hh, tw, th)),
        ]
        for name, (x1, y1, x2, y2) in specs:
            pw, ph = x2 - x1, y2 - y1
            if pw < 6 or ph < 6:
                continue
            crop = tpl[y1:y2, x1:x2].copy()
            if float(crop.std()) < 3.0:
                continue
            parts.append({"name": name, "tpl": crop, "ox": x1, "oy": y1})
        return parts

    def _build_parts(self) -> None:
        self._parts = self._parts_for_template(self.template) if self.template is not None else []
        self._scaled_cache = {}

    def _offset_for_template(self, tpl: np.ndarray, scale_x: float = 1.0,
                             scale_y: float = 1.0) -> list[float]:
        off = self.meta.get("offset") or [tpl.shape[1] / 2.0, tpl.shape[0] - 1.0]
        try:
            return [float(off[0]) * scale_x, float(off[1]) * scale_y]
        except Exception:  # noqa: BLE001
            return [tpl.shape[1] / 2.0, tpl.shape[0] - 1.0]

    def _active_for_frame(self, fh: int, fw: int) -> dict | None:
        """匹配当前画幅；画幅比例一致但分辨率变化时自动缩放模板，避免换电脑后定位失效/偏移。"""
        if self.template is None or self.template.size == 0:
            return None
        th, tw = self.template.shape[:2]
        fs = self.meta.get("frame_size")
        if isinstance(fs, (list, tuple)) and len(fs) == 2:
            try:
                exp_h, exp_w = float(fs[0]), float(fs[1])
            except (TypeError, ValueError):
                exp_h = exp_w = 0.0
            if exp_h > 0 and exp_w > 0:
                tol_h = max(6.0, exp_h * 0.03)
                tol_w = max(6.0, exp_w * 0.03)
                if abs(fh - exp_h) <= tol_h and abs(fw - exp_w) <= tol_w:
                    return {"tpl": self.template, "offset": self._offset_for_template(self.template),
                            "parts": self._parts, "scaled": False}
                ar_exp = exp_w / exp_h
                ar_now = fw / max(1.0, float(fh))
                # 画幅比例差异过大（如宽高比变化明显）拒绝，避免错误缩放误匹配
                if abs(ar_now - ar_exp) / max(1e-6, ar_exp) > 0.08:
                    return None
                sx = fw / exp_w
                sy = fh / exp_h
                if not (0.35 <= sx <= 2.6 and 0.35 <= sy <= 2.6):
                    return None
                key = (int(fh), int(fw))
                cached = self._scaled_cache.get(key)
                if cached is not None:
                    return cached
                nw = max(4, int(round(tw * sx)))
                nh = max(4, int(round(th * sy)))
                if nw >= fw or nh >= fh:
                    return None
                interp = cv2.INTER_AREA if sx < 1.0 else cv2.INTER_CUBIC
                tpl = cv2.resize(self.template, (nw, nh), interpolation=interp)
                active = {
                    "tpl": tpl,
                    "offset": self._offset_for_template(tpl, sx, sy),
                    "parts": self._parts_for_template(tpl),
                    "scaled": True,
                }
                self._scaled_cache = {key: active}
                return active
        return {"tpl": self.template, "offset": self._offset_for_template(self.template),
                "parts": self._parts, "scaled": False}

    def calibrate(self, frame: np.ndarray, rect_px: tuple[int, int, int, int],
                  feet_px: tuple[float, float] | None = None,
                  extra_meta: dict | None = None) -> dict:
        if frame is None or frame.size == 0 or frame.ndim != 3:
            raise ValueError("无可用于标定的画面")
        fh, fw = frame.shape[:2]
        x, y, w, h = [int(v) for v in rect_px]
        x = max(0, min(fw - 1, x))
        y = max(0, min(fh - 1, y))
        w = max(1, min(fw - x, w))
        h = max(1, min(fh - y, h))
        if w < 8 or h < 8:
            raise ValueError("框选角色特征区域过小（至少 8x8 像素）")
        tpl = frame[y:y + h, x:x + w].copy()
        if float(tpl.std()) < 5.0:
            raise ValueError("框选区域颜色过于单一，请框住角色名牌或明显服饰特征")
        if feet_px is None:
            feet_px = (x + w / 2.0, y + h - 1.0)
        offset = np.array([float(feet_px[0]) - x, float(feet_px[1]) - y], dtype=np.float32)
        if not _imwrite_unicode(self.template_path, tpl):
            raise ValueError("保存角色特征模板失败")
        meta = {
            "template_size": [int(w), int(h)],
            "frame_size": [int(fh), int(fw)],
            "offset": [float(offset[0]), float(offset[1])],
            "threshold": self.threshold,
            "runner_margin": self.runner_margin,
            "color_fingerprint": extract_color_fingerprint(tpl),
            "updated_at": int(time.time()),
        }
        if extra_meta:
            meta.update(extra_meta)
        os.makedirs(os.path.dirname(os.path.abspath(self.meta_path)), exist_ok=True)
        with open(self.meta_path, "w", encoding="utf-8") as fh:
            json.dump(meta, fh, ensure_ascii=False, indent=2)
        self.template = tpl
        self.meta = meta
        self._build_parts()
        return self.status()

    def _scene_mask(self, shape: tuple[int, int], exclude_rects_norm: list | None) -> np.ndarray:
        h, w = shape
        allowed = np.full((h, w), 255, dtype=np.uint8)
        rects = list(self.default_exclude_rects_norm) + list(exclude_rects_norm or [])
        for r in rects:
            try:
                x1 = int(float(r[0]) * w)
                y1 = int(float(r[1]) * h)
                x2 = int(float(r[2]) * w)
                y2 = int(float(r[3]) * h)
            except Exception:  # noqa: BLE001
                continue
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)
            if x2 > x1 and y2 > y1:
                allowed[y1:y2, x1:x2] = 0
        return allowed

    def _color_mismatch(self, patch_bgr: np.ndarray) -> float:
        fp = self.color_fingerprint
        if not fp or patch_bgr is None or patch_bgr.size == 0:
            return 0.0
        hsv = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2HSV)
        h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
        bg = ~((v < 35) | ((s < 30) & (v > 200)))
        if int(bg.sum()) == 0:
            return 1.0
        dh = np.abs(h.astype(np.int16) - int(fp.get("h", 0)))
        dh = np.minimum(dh, 180 - dh)
        mine = dh <= 18
        mval = (s >= max(25, int(fp.get("s", 0)) - 75)) & (v >= max(35, int(fp.get("v", 0)) - 75))
        matched = (mine & mval & bg).sum()
        return float(max(0.0, min(1.0, 1.0 - float(matched) / float(bg.sum()))))

    def _top_candidates(self, result: np.ndarray, k: int, min_score: float,
                        sx: int, sy: int) -> list[tuple[float, int, int]]:
        out: list[tuple[float, int, int]] = []
        rh, rw = result.shape[:2]
        for _ in range(k):
            _, score, _, xy = cv2.minMaxLoc(result)
            if score < min_score:
                break
            x, y = int(xy[0]), int(xy[1])
            out.append((float(score), x, y))
            result[max(0, y - sy):min(rh, y + sy + 1),
                   max(0, x - sx):min(rw, x + sx + 1)] = -1.0
        return out

    def _make_result(self, frame: np.ndarray, x: int, y: int, score: float,
                     source: str, parts_used: list | None = None,
                     extra: dict | None = None, active: dict | None = None) -> dict:
        tpl = (active or {}).get("tpl", self.template)
        th, tw = tpl.shape[:2]
        fh, fw = frame.shape[:2]
        offset = (active or {}).get("offset") or self._offset_for_template(tpl)
        feet_x = float(x) + float(offset[0])
        feet_y = float(y) + float(offset[1])
        mismatch = self._color_mismatch(frame[y:y + th, x:x + tw])
        cx = x + tw / 2.0
        cy = y + th / 2.0
        diag = (fw * fw + fh * fh) ** 0.5 or 1.0
        center_prior = (((cx - fw / 2.0) ** 2 + (cy - fh / 2.0) ** 2) ** 0.5) / diag
        out = {
            "screen": [feet_x, feet_y],
            "center": [cx, cy],
            "score": float(score),
            "runner_score": float(score),
            "bbox": [int(x), int(y), int(tw), int(th)],
            "feature_bbox": [int(x), int(y), int(tw), int(th)],
            "color_mismatch": round(float(mismatch), 4),
            "center_distance_norm": round(float(center_prior), 4),
            "source": source,
            "parts_used": list(parts_used or []),
        }
        if extra:
            out.update(extra)
        return out

    def _detect_parts(self, frame: np.ndarray, allowed: np.ndarray,
                      active: dict | None = None) -> dict | None:
        parts = (active or {}).get("parts") or self._parts
        if not parts:
            return None
        tpl_a = (active or {}).get("tpl", self.template)
        th, tw = tpl_a.shape[:2]
        fh, fw = frame.shape[:2]
        votes = []
        for part in parts:
            pt = part["tpl"]
            ph, pw = pt.shape[:2]
            if ph >= fh or pw >= fw:
                continue
            try:
                res = cv2.matchTemplate(frame, pt, cv2.TM_CCOEFF_NORMED)
            except cv2.error:
                continue
            am = allowed[:res.shape[0], :res.shape[1]]
            res = res.copy()
            res[am == 0] = -1.0
            cands = self._top_candidates(res, 3, self.part_min_score,
                                         max(1, pw // 2), max(1, ph // 2))
            for score, x, y in cands:
                pcx = x - part["ox"] + tw / 2.0
                pcy = y - part["oy"] + th / 2.0
                votes.append({"cx": pcx, "cy": pcy, "score": score, "name": part["name"]})
        if len(votes) < 2:
            return None
        clusters: list[dict] = []
        for v in votes:
            placed = False
            for c in clusters:
                if ((v["cx"] - c["cx"]) ** 2 + (v["cy"] - c["cy"]) ** 2) ** 0.5 <= self.part_cluster_px:
                    n = len(c["votes"])
                    c["cx"] = (c["cx"] * n + v["cx"]) / (n + 1)
                    c["cy"] = (c["cy"] * n + v["cy"]) / (n + 1)
                    c["votes"].append(v)
                    placed = True
                    break
            if not placed:
                clusters.append({"cx": v["cx"], "cy": v["cy"], "votes": [v]})
        best = None
        for c in clusters:
            names = sorted({v["name"] for v in c["votes"]})
            if len(names) < 2:
                continue
            avg = sum(v["score"] for v in c["votes"]) / len(c["votes"])
            top = max(v["score"] for v in c["votes"])
            key = (len(names), round(avg, 4), -abs(c["cx"] - fw / 2.0))
            if best is None or key > best["key"]:
                best = {"key": key, "c": c, "names": names, "avg": avg, "top": top}
        if best is None:
            return None
        c = best["c"]
        x = int(round(c["cx"] - tw / 2.0))
        y = int(round(c["cy"] - th / 2.0))
        x = max(0, min(fw - tw, x))
        y = max(0, min(fh - th, y))
        return self._make_result(frame, x, y, min(1.0, max(best["avg"], best["top"] * 0.95)),
                                 "character_anchor_parts", parts_used=best["names"],
                                 extra={"vote_count": len(best["names"])}, active=active)

    def detect(self, frame: np.ndarray, exclude_rects_norm: list | None = None) -> dict | None:
        if self.template is None or not self.meta or frame is None or frame.ndim != 3:
            return None
        fh, fw = frame.shape[:2]
        if float(self.template.std()) < 5.0:
            return None
        active = self._active_for_frame(fh, fw)
        if active is None:
            return None
        tpl_use = active.get("tpl", self.template)
        th, tw = tpl_use.shape[:2]
        if th >= fh or tw >= fw:
            return None
        allowed = self._scene_mask((fh, fw), exclude_rects_norm)
        if th > 0 and tw > 0:
            allowed = cv2.erode(allowed, np.ones((min(th, 7), min(tw, 7)), np.uint8), anchor=(0, 0))
        try:
            result = cv2.matchTemplate(frame, tpl_use, cv2.TM_CCOEFF_NORMED)
        except cv2.error:
            result = None
        chosen = None
        if result is not None:
            res = result.copy()
            am = allowed[:res.shape[0], :res.shape[1]]
            res[am == 0] = -1.0
            cands = self._top_candidates(res, 4, self.threshold, max(1, tw // 2), max(1, th // 2))
            if cands:
                scored = []
                w = DEFAULT_DISAMBIGUATION
                for score, x, y in cands:
                    patch = frame[y:y + th, x:x + tw]
                    mismatch = self._color_mismatch(patch)
                    cx = x + tw / 2.0
                    cy = y + th / 2.0
                    diag = (fw * fw + fh * fh) ** 0.5 or 1.0
                    center_d = ((cx - fw / 2.0) ** 2 + (cy - fh / 2.0) ** 2) ** 0.5 / diag
                    cost = w["score"] * (1.0 - score) + w["color"] * mismatch + w["center"] * center_d
                    scored.append((cost, score, x, y, mismatch, center_d))
                scored.sort(key=lambda t: t[0])
                if len(scored) == 1:
                    best = scored[0]
                    res2 = res.copy()
                    res2[max(0, best[3] - max(1, th // 2)):best[3] + max(1, th // 2) + 1,
                         max(0, best[2] - max(1, tw // 2)):best[2] + max(1, tw // 2) + 1] = -1.0
                    runner = float(res2.max()) if res2.size else -1.0
                    runner = max(runner, 0.0)
                    if best[1] - runner >= self.runner_margin:
                        chosen = self._make_result(
                            frame, best[2], best[3], best[1], "character_anchor",
                            extra={"runner_score": round(runner, 4), "cost": round(best[0], 4),
                                   "candidate_count": 1}, active=active)
                else:
                    best = scored[0]
                    second_score = scored[1][1]
                    if best[1] - second_score >= 0.0 and best[0] < scored[1][0]:
                        chosen = self._make_result(
                            frame, best[2], best[3], best[1], "character_anchor_disambiguated",
                            extra={"runner_score": round(second_score, 4), "cost": round(best[0], 4),
                                   "candidate_count": len(scored)}, active=active)
        if chosen is None:
            chosen = self._detect_parts(frame, allowed, active=active)
        if chosen is not None and active.get("scaled"):
            chosen["scaled_template"] = True
        return chosen

    def status(self) -> dict:
        if not self.configured:
            return {"configured": False}
        return {
            "configured": True,
            "frame_size": self.meta.get("frame_size"),
            "template_size": self.meta.get("template_size"),
            "standard": self.meta.get("standard", "auto"),
            "threshold": self.threshold,
            "color_fingerprint": self.color_fingerprint,
            "parts": len(self._parts),
            "updated_at": self.meta.get("updated_at", 0),
            "template_path": self.template_path,
        }
