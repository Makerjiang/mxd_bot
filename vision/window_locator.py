"""Auto-locate the game window by OCR-scanning the top-left title bar text (冒险岛怀旧服).

Algorithm:
  1. Find the bright (white) title-bar band in the top-left search ROI.
  2. OCR the left part of that band (upscaled) and match the expected title keywords.
  3. Use title-bar extents as left/right/top and the wallpaper run below as bottom.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class WindowLocateResult:
    ok: bool
    crop_norm: tuple[float, float, float, float] | None = None
    text: str = ""
    score: float = 0.0
    rect_px: tuple[int, int, int, int] | None = None
    reason: str = ""


class GameWindowLocator:
    def __init__(self, cfg: dict | None = None, ocr_fn=None):
        cfg = cfg or {}
        self.keywords = [str(k) for k in cfg.get("keywords", ["冒险岛怀旧服", "冒险岛"])]
        roi = cfg.get("search_roi_norm") or [0.0, 0.0, 0.85, 0.25]
        self.search_roi = tuple(float(v) for v in roi[:4])
        self.min_score = float(cfg.get("min_score", 0.45))
        self.ocr_scale = max(1, int(cfg.get("ocr_scale", 3)))
        self._ocr_fn = ocr_fn
        self._engine = None
        self.last_error = ""

    # ---- OCR ----
    def _ocr(self, image) -> list[dict]:
        try:
            fn = self._ocr_fn
            if fn is None:
                if self._engine is None:
                    from rapidocr import RapidOCR
                    self._engine = RapidOCR()
                fn = self._engine
            out = fn(image)
        except Exception as exc:  # noqa: BLE001
            self.last_error = repr(exc)
            return []
        txts = getattr(out, "txts", None) or []
        scores = getattr(out, "scores", None) or []
        boxes = getattr(out, "boxes", None) or []
        res = []
        for i, t in enumerate(txts):
            s = float(scores[i]) if i < len(scores) and scores[i] is not None else 1.0
            box = boxes[i] if i < len(boxes) else None
            res.append({"text": str(t).strip(), "score": s, "box": box})
        return res

    # ---- CV ----
    def _find_title_band(self, frame) -> tuple[int, int, int, int] | None:
        h, w = frame.shape[:2]
        sx1 = max(0, min(w - 1, int(self.search_roi[0] * w)))
        sy1 = max(0, min(h - 1, int(self.search_roi[1] * h)))
        sx2 = max(sx1 + 1, min(w, int(self.search_roi[2] * w)))
        sy2 = max(sy1 + 1, min(h, int(self.search_roi[3] * h)))
        area = frame[sy1:sy2, sx1:sx2]
        b = area[:, :, 0].astype(np.int16)
        g = area[:, :, 1].astype(np.int16)
        r = area[:, :, 2].astype(np.int16)
        white = (b > 205) & (g > 205) & (r > 205)
        row_frac = white.mean(axis=1)
        # contiguous bright rows at least 12 px tall
        runs: list[tuple[int, int]] = []
        start = None
        for i, v in enumerate(row_frac):
            if v > 0.30 and start is None:
                start = i
            elif v <= 0.30 and start is not None:
                if i - start >= 12:
                    runs.append((start, i - 1))
                start = None
        if start is not None and len(row_frac) - start >= 12:
            runs.append((start, len(row_frac) - 1))
        best = None
        for ry0, ry1 in runs:
            band = white[ry0:ry1 + 1, :]
            col_frac = band.mean(axis=0)
            cols = [x for x in range(band.shape[1]) if col_frac[x] > 0.6]
            if len(cols) < 20:
                continue
            x0, x1 = min(cols), max(cols)
            span = x1 - x0 + 1
            if span < 0.15 * w:
                continue
            if best is None or span > best[2]:
                best = (sx1 + x0, sy1 + ry0, sx1 + x1, sy1 + ry1)
        return best

    def _match_keyword(self, text: str, score: float) -> tuple[bool, str, float]:
        if score < self.min_score:
            return False, text, score
        for kw in self.keywords:
            if kw and kw in text:
                return True, kw, score
        # tolerate one dropped/extra character in OCR results for the primary keyword
        if self.keywords:
            k0 = self.keywords[0]
            if k0 and len(k0) >= 3:
                overlap = sum(1 for ch in k0 if ch in text)
                if overlap >= max(2, len(k0) - 2):
                    return True, k0, score
        return False, text, score

    def _detect_bottom(self, frame, x0: int, x1: int, title_bottom: int) -> int:
        h, w = frame.shape[:2]
        b = frame[:, :, 0].astype(np.int16)
        g = frame[:, :, 1].astype(np.int16)
        r = frame[:, :, 2].astype(np.int16)
        blue = (b > 130) & (b > r + 45) & (g < 200) & (r < 150)
        cx0 = max(0, x0 + 20)
        cx1 = min(w, x1 - 20)
        if cx1 - cx0 < 10:
            cx0, cx1 = max(0, x0), min(w, x1)
        row_blue = blue[:, cx0:cx1].mean(axis=1)
        min_start = min(h - 1, title_bottom + 40)
        max_start = int(h * 0.95)
        run_start = None
        for y in range(min_start, h):
            if y < max_start and row_blue[y] > 0.85:
                if run_start is None:
                    run_start = y
            else:
                if run_start is not None and y - run_start >= 30:
                    return run_start - 1
                run_start = None
        if run_start is not None and h - run_start >= 25:
            return run_start - 1
        # fallback: typical game aspect ratio (~16:9 excluding title bar)
        width = x1 - x0
        return min(int(h * 0.95), title_bottom + int(width * 0.582))

    # ---- public ----
    def locate(self, frame) -> WindowLocateResult:
        self.last_error = ""
        if frame is None or getattr(frame, "size", 0) == 0:
            return WindowLocateResult(False, reason="no_frame")
        h, w = frame.shape[:2]
        band = self._find_title_band(frame)
        if band is None:
            return WindowLocateResult(False, reason="title_bar_not_found")
        bx0, by0, bx1, by1 = band
        band_h = by1 - by0 + 1
        # OCR left part of title bar (window icon + title text), upscaled
        text_w = min(220, bx1 - bx0 + 1)
        matched_text, matched_score = "", 0.0
        candidates = []
        for scale in (self.ocr_scale, 4):
            crop = frame[max(0, by0 - 2):min(h, by1 + 3), bx0:bx0 + text_w]
            if crop.size == 0:
                continue
            up = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
            candidates.append(up)
        found = None
        for up in candidates:
            for item in self._ocr(up):
                ok, kw, sc = self._match_keyword(item["text"], item["score"])
                if ok:
                    found = item
                    matched_text = kw
                    matched_score = sc
                    break
            if found is not None:
                break
        if found is None:
            return WindowLocateResult(False, reason="title_text_not_matched")
        bottom = self._detect_bottom(frame, bx0, bx1, by1)
        # normalize window rect; keep small border margin on right/bottom
        x0 = max(0, bx0 - 2)
        y0 = max(0, by0 - 1)
        x1 = min(w, bx1 + 8)
        y1 = min(h, bottom + 2)
        norm = (round(x0 / w, 4), round(y0 / h, 4), round(x1 / w, 4), round(y1 / h, 4))
        # sanity checks
        if (norm[2] - norm[0]) < 0.1 or (norm[3] - norm[1]) < 0.1:
            return WindowLocateResult(False, reason="invalid_rect")
        return WindowLocateResult(True, crop_norm=norm, text=matched_text,
                                  score=matched_score, rect_px=(x0, y0, x1, y1))
