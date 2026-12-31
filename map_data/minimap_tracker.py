"""Minimap localization & world coordinate solver (per 01_小地图定位与世界坐标解算.md).

Pipeline:
  adaptive inner-box detection -> yellow-dot subpixel extraction (+red players/portals)
  -> grayscale canvas template scroll inversion -> canvas->world mapping
  -> InputAwareHorizontalKalman (quantized interval observations) -> platform/rope snapping.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import cv2
import numpy as np

from map_data.map_loader import MiniMapMeta

cv2.setNumThreads(1)


def half_up(x: float) -> int:
    """Standard half-up rounding: int(floor(x + 0.5))."""
    return int(math.floor(float(x) + 0.5))


# ---- legacy helpers kept for compatibility with older callers/tests ----
def scaled_minimap_size(meta: MiniMapMeta, dpi_scale: float = 1.0) -> tuple[int, int]:
    return half_up(meta.width * dpi_scale), half_up(meta.height * dpi_scale)


def world_from_native(meta: MiniMapMeta, nx: float, ny: float) -> tuple[float, float]:
    scale = float(2 ** int(meta.magnification))
    wx = (float(nx) + 0.5) * scale - float(meta.center_x)
    wy = float(ny) * scale - float(meta.center_y)
    return wx, wy


def native_from_world(meta: MiniMapMeta, wx: float, wy: float) -> tuple[float, float]:
    scale = float(2 ** int(meta.magnification))
    nx = (float(wx) + float(meta.center_x)) / scale - 0.5
    ny = (float(wy) + float(meta.center_y)) / scale
    return nx, ny


# ---------------------------------------------------------------------------
# 3. Adaptive minimap inner-box detection
# ---------------------------------------------------------------------------
def _refine_pure_dark_client_rect(roi_img: np.ndarray, outer_box: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    x, y, w, h = outer_box
    x = max(0, int(x))
    y = max(0, int(y))
    w = min(int(w), roi_img.shape[1] - x)
    h = min(int(h), roi_img.shape[0] - y)
    if w <= 0 or h <= 0:
        return (x, y, max(10, w), max(10, h))
    sub_bgr = roi_img[y:y + h, x:x + w]
    gray = cv2.cvtColor(sub_bgr, cv2.COLOR_BGR2GRAY)
    dark3 = (sub_bgr[:, :, 0] < 85) & (sub_bgr[:, :, 1] < 85) & (sub_bgr[:, :, 2] < 85)
    sh, sw = gray.shape
    def _is_border_row(idx: int) -> bool:
        return float(np.mean(gray[idx, :])) >= 90 or float(np.mean(dark3[idx, :])) < 0.45

    def _is_border_col(idx: int) -> bool:
        return float(np.mean(gray[:, idx])) >= 90 or float(np.mean(dark3[:, idx])) < 0.45

    edge_scan_y = min(16, max(2, sh // 8))
    top_in = 0
    while top_in < edge_scan_y and _is_border_row(top_in):
        top_in += 1
    bot_in = 0
    while bot_in < edge_scan_y and sh - 1 - bot_in > top_in and _is_border_row(sh - 1 - bot_in):
        bot_in += 1
    valid_rows = gray[top_in:max(top_in + 5, sh - bot_in), :]
    edge_scan_x = min(16, max(2, sw // 12))
    left_in = 0
    while left_in < edge_scan_x and _is_border_col(left_in):
        left_in += 1
    right_in = 0
    while right_in < edge_scan_x and sw - 1 - right_in > left_in and _is_border_col(sw - 1 - right_in):
        right_in += 1
    return (x + left_in, y + top_in,
            max(10, w - left_in - right_in), max(10, h - top_in - bot_in))


def find_minimap_inner_box(frame: np.ndarray, roi_w_frac: float = 0.40,
                           roi_h_frac: float = 0.35) -> tuple[int, int, int, int] | None:
    """Find the pure dark minimap canvas inside the top-left ROI. Returns (x, y, w, h)."""
    if frame is None or frame.size == 0 or frame.ndim != 3:
        return None
    fh, fw = frame.shape[:2]
    rw = max(1, int(fw * roi_w_frac))
    rh = max(1, int(fh * roi_h_frac))
    roi = frame[0:rh, 0:rw]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 30, 100)
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    x_min = max(1, int(fw * 0.002))
    x_max = max(24, int(fw * 0.06))
    y_min = max(30, int(fh * 0.04))
    y_max = max(y_min + 40, int(fh * 0.30))
    min_bw = max(80, int(fw * 0.075))
    min_bh = max(60, int(fh * 0.07))

    def _valid_box(b) -> tuple[float, int, int, int, int] | None:
        bx, by, bw, bh = b
        if bw < min_bw or bh < min_bh:
            return None
        if not (x_min - 1 <= bx <= x_max):
            return None
        if not (y_min - 8 <= by <= y_max):
            return None
        asp = bw / max(1.0, float(bh))
        if asp < 0.4 or asp > 3.0:
            return None
        if bx + bw > rw or by + bh > rh:
            return None
        sub = roi[by:by + bh, bx:bx + bw]
        b, g, r = sub[:, :, 0], sub[:, :, 1], sub[:, :, 2]
        dark = float(np.mean((b < 85) & (g < 85) & (r < 85)))
        mean_bgr = float(np.mean(sub))
        # The minimap canvas is a pure dark rect; the surrounding window/title chrome has
        # bright content and a much lower dark fraction. Require a mostly-dark rect so a
        # noisy outer contour can never win by area alone.
        if dark < 0.55 or mean_bgr >= 105:
            return None
        return (score := (dark, float(bw * bh) * dark), bx, by, bw, bh)

    best = None
    for c in contours:
        bx, by, bw, bh = cv2.boundingRect(c)
        if bw < min_bw or bh < min_bh:
            bx, by, bw, bh = cv2.boundingRect(c)
        if bw < min_bw or bh < min_bh:
            continue
        cand = _valid_box((bx, by, bw, bh))
        if cand and (best is None or cand[0] > best[0]):
            best = cand

    if best is None:
        # fallback: dark mask morphological closing
        dark_mask = ((roi[:, :, 0] < 85) & (roi[:, :, 1] < 85) & (roi[:, :, 2] < 85)).astype(np.uint8) * 255
        dark_mask = cv2.morphologyEx(dark_mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
        cs, _ = cv2.findContours(dark_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in cs:
            bx, by, bw, bh = cv2.boundingRect(c)
            cand = _valid_box((bx, by, bw, bh))
            if cand and (best is None or cand[0] > best[0]):
                best = cand
    if best is None:
        return None
    _score, bx, by, bw, bh = best
    rx, ry, rw2, rh2 = _refine_pure_dark_client_rect(roi, (bx, by, bw, bh))
    return int(rx), int(ry), int(rw2), int(rh2)


# ---------------------------------------------------------------------------
# 5. Localization: yellow dot, scroll inversion, canvas->world mapping
# ---------------------------------------------------------------------------
@dataclass
class LocalizeResult:
    found: bool
    native_x: float = 0.0          # viewport pixel x of dot
    native_y: float = 0.0
    screen_x: float = 0.0
    screen_y: float = 0.0
    wx: float = 0.0
    wy: float = 0.0
    confidence: float = 0.0
    view_offset: tuple[int, int] = (0, 0)
    scrolled: bool = False
    norm_x: float = 0.0
    norm_y: float = 0.0
    norm_pos: tuple[float, float] = (0.0, 0.0)
    pixel_pos: tuple[int, int] | None = None
    subpixel_pos: tuple[float, float] | None = None
    other_players: list[tuple[int, int]] = field(default_factory=list)
    portals: list[tuple[int, int]] = field(default_factory=list)
    canvas_size: tuple[int, int] = (0, 0)
    measurement_step_x: float = 0.0
    template_used: bool = False


class MiniMapLocalizer:
    """Locate player yellow dot on the minimap (canvas template optional)."""

    YELLOW_LO = np.array([22, 80, 185], dtype=np.uint8)
    YELLOW_HI = np.array([32, 255, 255], dtype=np.uint8)

    def __init__(self, meta: MiniMapMeta, canvas_bgr: np.ndarray | None,
                 dpi_scale: float = 1.0, diff_threshold: int = 45,
                 min_area: int = 5, max_area_frac: float = 0.02,
                 scroll_consensus_frames: int = 3, feet_offset: float = 56.0):
        self.meta = meta
        self.dpi_scale = float(dpi_scale)
        self.diff_threshold = int(diff_threshold)
        self.min_area = int(min_area)
        self.max_area_frac = float(max_area_frac)
        self.scroll_consensus_frames = max(1, int(scroll_consensus_frames))
        self._committed_offset: tuple[int, int] | None = None
        self._pending_offset: tuple[int, int] | None = None
        self._pending_count = 0
        self._dot_tpl: np.ndarray | None = None
        self._dot_tpl_mask: np.ndarray | None = None
        self._last_dot: tuple[float, float] | None = None
        self.canvas_bgr: np.ndarray | None = None
        self.full_gray: np.ndarray | None = None
        if canvas_bgr is not None and getattr(canvas_bgr, "size", 0) > 0:
            img = canvas_bgr
            if img.ndim == 2:
                img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
            self.canvas_bgr = img
            self.full_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        self.measurement_step_x = 0.0
        if self.canvas_bgr is not None:
            cw = self.canvas_bgr.shape[1]
            if cw > 0 and meta.width > 0:
                self.measurement_step_x = float(meta.width) / float(cw)

    def reset_calibration(self) -> None:
        self._committed_offset = None
        self._pending_offset = None
        self._pending_count = 0
        self._dot_tpl = None
        self._dot_tpl_mask = None
        self._last_dot = None

    # ---- scroll offset via grayscale template matching ----
    def _resolve_offset(self, roi_bgr: np.ndarray) -> tuple[tuple[int, int], bool, bool, float]:
        """Return (offset, scrolled, match_ok, score). Uses boolean match_ok (offset 0 is valid)."""
        rh, rw = roi_bgr.shape[:2]
        if self.full_gray is None:
            return (0, 0), False, False, 0.0
        th, tw = self.full_gray.shape[:2]
        if rh >= th - 2 and rw >= tw - 2 and rh <= th + 2 and rw <= tw + 2:
            self._committed_offset = (0, 0)
            return (0, 0), False, True, 1.0
        if rh > th or rw > tw:
            # ROI bigger than canvas (chrome included): center no-scroll mapping
            self._committed_offset = (0, 0)
            return (0, 0), False, True, 1.0
        crop_gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
        if rh == th and rw == tw:
            return (0, 0), False, True, 1.0
        try:
            res = cv2.matchTemplate(self.full_gray, crop_gray, cv2.TM_CCOEFF_NORMED)
            _, max_val, _, max_loc = cv2.minMaxLoc(res)
        except cv2.error:
            return (0, 0), False, False, 0.0
        # 亮色外框/窗口标题栏会拉高错误匹配；对 ROI 边缘亮像素占比做惩罚
        try:
            border = np.concatenate([
                crop_gray[:2, :].ravel(), crop_gray[-2:, :].ravel(),
                crop_gray[:, :2].ravel(), crop_gray[:, -2:].ravel()])
            bright_ratio = float(np.mean(border > 165)) if border.size else 0.0
        except Exception:  # noqa: BLE001
            bright_ratio = 0.0
        score = float(max_val) - 0.25 * bright_ratio
        if score < 0.30:
            return (0, 0), False, False, float(score)
        max_val = score
        cand = (int(max_loc[0]), int(max_loc[1]))
        if self._committed_offset is None:
            self._committed_offset = cand
            return cand, False, True, float(max_val)
        if cand == self._committed_offset:
            self._pending_offset = None
            self._pending_count = 0
            return cand, False, True, float(max_val)
        if cand == self._pending_offset:
            self._pending_count += 1
        else:
            self._pending_offset = cand
            self._pending_count = 1
        if self._pending_count >= self.scroll_consensus_frames:
            self._committed_offset = cand
            self._pending_offset = None
            self._pending_count = 0
            return cand, True, True, float(max_val)
        return self._committed_offset, False, True, float(max_val)

    def _fallback_offset(self, local_x: float, visible_w: int, canvas_w: int) -> int:
        """Doc 5.2 geometric fallback when template matching is unreliable."""
        if canvas_w <= visible_w:
            return 0
        if local_x <= visible_w * 0.45:
            return 0
        if local_x >= visible_w * 0.55:
            return canvas_w - visible_w
        ratio = (local_x - visible_w * 0.45) / max(1.0, visible_w * 0.10)
        return int(round((canvas_w - visible_w) * max(0.0, min(1.0, ratio))))

    # ---- auxiliary red players / blue portals ----
    @staticmethod
    def _extract_blobs(roi: np.ndarray, mask: np.ndarray, amin: int, amax: int) -> list[tuple[int, int]]:
        n, _labels, stats, cents = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
        out = []
        for i in range(1, n):
            area = int(stats[i, 4])
            if amin <= area <= amax:
                out.append((int(round(float(cents[i][0]))), int(round(float(cents[i][1])))))
        return out

    @staticmethod
    def _red_mask(roi: np.ndarray) -> np.ndarray:
        b, g, r = roi[:, :, 0], roi[:, :, 1], roi[:, :, 2]
        return (r > 180) & (g < 75) & (b < 75)

    @staticmethod
    def _blue_mask(roi: np.ndarray) -> np.ndarray:
        b, g, r = roi[:, :, 0], roi[:, :, 1], roi[:, :, 2]
        return (b > 180) & (g > 130) & (r < 100)

    # ---- yellow dot scoring ----
    @staticmethod
    def _dot_score(patch_bgr: np.ndarray, mask_w: np.ndarray | None = None) -> float:
        if patch_bgr is None or patch_bgr.size == 0:
            return 0.0
        h, w = patch_bgr.shape[:2]
        px = patch_bgr.astype(np.float32)
        mx = px.max(axis=2)
        core_ratio = float(np.mean(mx >= 235))
        std = float(np.mean(np.std(px, axis=(0, 1))))
        std_fit = max(0.0, 1.0 - std / 28.0)
        area = h * w
        area_fit = max(0.0, 1.0 - abs(area - 25.0) / 25.0)
        square_fit = 1.0 - min(1.0, abs(w - h) / max(1.0, float(max(w, h))))
        if mask_w is not None:
            density = float(np.mean(mask_w > 0))
        else:
            density = float(np.mean(mx >= 185))
        density_fit = max(0.0, min(1.0, density / 0.85))
        if h >= 2 and w >= 2:
            sym_lr = float(np.mean(np.abs(px[:, :, :] - px[:, ::-1, :]) <= 45))
            sym_ud = float(np.mean(np.abs(px[:, :, :] - px[::-1, :, :]) <= 45))
            symmetry = 0.5 * (sym_lr + sym_ud)
        else:
            symmetry = 0.0
        score = (1.35 * core_ratio + 1.00 * std_fit + 0.55 * area_fit +
                 0.35 * square_fit + 0.45 * density_fit + 0.55 * symmetry)
        return float(score)

    def _detect_yellow(self, roi: np.ndarray, fg: np.ndarray | None) -> tuple[tuple[float, float, float] | None, list[tuple[float, float]]]:
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        ymask = cv2.inRange(hsv, self.YELLOW_LO, self.YELLOW_HI) > 0
        if fg is not None:
            ymask = ymask & fg
        mask_u8 = ymask.astype(np.uint8)
        rh, rw = roi.shape[:2]
        raw_candidates: list[tuple[float, float]] = []
        best = None
        n, labels, stats, cents = cv2.connectedComponentsWithStats(mask_u8, connectivity=8)
        for i in range(1, n):
            x, y, bw, bh, area = (int(stats[i, 0]), int(stats[i, 1]), int(stats[i, 2]),
                                  int(stats[i, 3]), int(stats[i, 4]))
            if area < 4:
                continue
            if x <= 0 or y <= 0 or x + bw >= rw or y + bh >= rh:
                continue
            raw_candidates.append((float(cents[i][0]), float(cents[i][1])))
            if area <= 60 and 3 <= bw <= 7 and 3 <= bh <= 7:
                density = area / max(1.0, float(bw * bh))
                if density < 0.28:
                    continue
                patch = roi[y:y + bh, x:x + bw]
                sc = self._dot_score(patch, labels[y:y + bh, x:x + bw] == i)
                cx, cy = float(cents[i][0]), float(cents[i][1])
                if best is None or sc > best[0]:
                    best = (sc, cx, cy)
            elif area > 60 or bw > 8 or bh > 8:
                # glued component (yellow platform line): slide 5x5 / 6x6 windows
                win_sizes = [(5, 5), (6, 6), (5, 6), (6, 5)]
                sub_mask = (labels[y:y + bh, x:x + bw] == i)
                for ww, wh in win_sizes:
                    for sy in range(0, max(1, bh - wh + 1), 2):
                        for sx in range(0, max(1, bw - ww + 1), 2):
                            wm = sub_mask[sy:sy + wh, sx:sx + ww]
                            if wm.shape != (wh, ww):
                                continue
                            dens = float(np.mean(wm))
                            if dens < 0.28:
                                continue
                            patch = roi[y + sy:y + sy + wh, x + sx:x + sx + ww]
                            sc = self._dot_score(patch, wm)
                            cx = x + sx + (ww - 1) / 2.0
                            cy = y + sy + (wh - 1) / 2.0
                            if best is None or sc > best[0]:
                                best = (sc, float(cx), float(cy))
        # template tracking fallback (doc 4.1.4)
        if (best is None or best[0] < 0.55) and self._dot_tpl is not None and self._last_dot is not None:
            lx, ly = int(round(self._last_dot[0])), int(round(self._last_dot[1]))
            th_t, tw_t = self._dot_tpl.shape[:2]
            x0 = max(0, lx - 20)
            y0 = max(0, ly - 20)
            x1 = min(rw, lx + 20 + tw_t)
            y1 = min(rh, ly + 20 + th_t)
            crop = roi[y0:y1, x0:x1]
            if crop.shape[0] >= th_t and crop.shape[1] >= tw_t and crop.size > 0:
                try:
                    m = cv2.matchTemplate(crop, self._dot_tpl, cv2.TM_CCORR_NORMED,
                                          mask=self._dot_tpl_mask)
                    _, maxv, _, loc = cv2.minMaxLoc(m)
                    if maxv >= 0.92:
                        cx = x0 + loc[0] + (tw_t - 1) / 2.0
                        cy = y0 + loc[1] + (th_t - 1) / 2.0
                        if best is None or maxv * 1.5 > best[0]:
                            best = (float(maxv) * 1.5, float(cx), float(cy))
                except cv2.error:
                    pass
        return best, raw_candidates

    def locate(self, roi_bgr: np.ndarray) -> LocalizeResult:
        if roi_bgr is None or roi_bgr.size == 0:
            return LocalizeResult(found=False)
        roi = roi_bgr
        if roi.ndim == 2:
            roi = cv2.cvtColor(roi, cv2.COLOR_GRAY2BGR)
        rh, rw = roi.shape[:2]
        other_players = self._extract_blobs(roi, self._red_mask(roi), 2, 60)
        portals = self._extract_blobs(roi, self._blue_mask(roi), 4, 120)

        (ox, oy), scrolled, match_ok, _mscore = self._resolve_offset(roi)
        use_template = False
        canvas_patch = None
        if self.canvas_bgr is not None and match_ok:
            th, tw = self.canvas_bgr.shape[:2]
            if rh <= th and rw <= tw and ox + rw <= tw and oy + rh <= th:
                canvas_patch = self.canvas_bgr[oy:oy + rh, ox:ox + rw]
                use_template = True
        fg = None
        if use_template and canvas_patch is not None and canvas_patch.shape[:2] == (rh, rw):
            diff = np.abs(roi.astype(np.float32) - canvas_patch.astype(np.float32)).max(axis=2)
            fg = diff > self.diff_threshold

        best, raw_yellow = self._detect_yellow(roi, fg if fg is not None else None)
        # if template match failed and we have a canvas bigger than viewport, use doc 5.2 fallback
        if not match_ok and self.canvas_bgr is not None and raw_yellow:
            # choose candidate nearest to center-ish or first
            lx, ly = raw_yellow[0]
            tw = self.canvas_bgr.shape[1]
            th = self.canvas_bgr.shape[0]
            ox = self._fallback_offset(lx, rw, tw)
            oy = self._fallback_offset(ly, rh, th)
            scrolled = (ox > 0 or oy > 0)
            use_template = False
        if best is None:
            return LocalizeResult(found=False, view_offset=(ox, oy), scrolled=scrolled,
                                  other_players=other_players, portals=portals,
                                  template_used=use_template,
                                  canvas_size=((self.canvas_bgr.shape[1], self.canvas_bgr.shape[0])
                                               if self.canvas_bgr is not None else (rw, rh)))
        score, cx, cy = best
        cx = max(0.0, min(float(rw - 1), float(cx)))
        cy = max(0.0, min(float(rh - 1), float(cy)))
        # update dot template for tracking fallback
        ix, iy = int(round(cx)), int(round(cy))
        tx0, ty0 = max(0, ix - 3), max(0, iy - 3)
        tx1, ty1 = min(rw, tx0 + 7), min(rh, ty0 + 7)
        if tx1 - tx0 >= 3 and ty1 - ty0 >= 3:
            self._dot_tpl = roi[ty0:ty1, tx0:tx1].copy()
            self._dot_tpl_mask = np.full(self._dot_tpl.shape[:2], 255, dtype=np.uint8)
            self._last_dot = (cx, cy)

        norm_x = cx / max(1.0, float(rw))
        norm_y = cy / max(1.0, float(rh))
        if self.canvas_bgr is not None and use_template:
            canvas_w, canvas_h = self.canvas_bgr.shape[1], self.canvas_bgr.shape[0]
        elif self.canvas_bgr is not None and match_ok:
            canvas_w, canvas_h = self.canvas_bgr.shape[1], self.canvas_bgr.shape[0]
        else:
            canvas_w, canvas_h = rw, rh
        canvas_x = float(ox) + cx
        canvas_y = float(oy) + cy
        step_x = float(self.meta.width) / max(1.0, float(canvas_w))
        step_y = float(self.meta.height) / max(1.0, float(canvas_h))
        # 格点中心反算：X 方向 +0.5 格居中，避免半格系统性横偏；Y 保持裸格点
        wx = (canvas_x + 0.5) * step_x - float(self.meta.center_x)
        wy = canvas_y * step_y - float(self.meta.center_y)
        self.measurement_step_x = step_x
        return LocalizeResult(
            found=True, native_x=cx, native_y=cy, screen_x=cx, screen_y=cy,
            wx=float(wx), wy=float(wy), confidence=float(score),
            view_offset=(int(ox), int(oy)), scrolled=bool(scrolled),
            norm_x=norm_x, norm_y=norm_y, norm_pos=(norm_x, norm_y),
            pixel_pos=(ix, iy), subpixel_pos=(cx, cy),
            other_players=other_players, portals=portals,
            canvas_size=(int(canvas_w), int(canvas_h)),
            measurement_step_x=self.measurement_step_x, template_used=use_template)


# ---------------------------------------------------------------------------
# 7. Input-aware horizontal Kalman with quantized interval observations
# ---------------------------------------------------------------------------
class InputAwareHorizontalKalman:
    def __init__(self, v_max: float = 125.0, measurement_step_px: float = 32.0,
                 push_accel: float = 1500.0, drag_accel: float = 900.0,
                 process_accel_noise: float = 520.0, measurement_noise_floor: float = 4.0):
        self.v_max = float(v_max)
        self.measurement_step_px = max(1.0, float(measurement_step_px))
        self.push_accel = float(push_accel)
        self.drag_accel = float(drag_accel)
        self.process_accel_noise = float(process_accel_noise)
        self.measurement_noise_floor = float(measurement_noise_floor)
        self.x: float | None = None
        self.v = 0.0
        self.p = self.measurement_noise_floor
        self._last_raw: float | None = None
        self._last_raw_change_t = 0.0

    def reset(self) -> None:
        self.x = None
        self.v = 0.0
        self.p = self.measurement_noise_floor
        self._last_raw = None
        self._last_raw_change_t = 0.0

    def reanchor(self, raw_wx: float) -> None:
        self.x = float(raw_wx)
        self.v = 0.0
        self.p = self.measurement_noise_floor

    def apply_tap_impulse(self, impulse_s: float) -> None:
        """轻点脉冲直接注入卡尔曼位置估计（signed seconds * v_max）。"""
        if self.x is None:
            return
        self.x += float(impulse_s) * self.v_max

    def predict(self, dt: float, dir_cmd: int = 0) -> None:
        dt = max(0.0, min(0.25, float(dt)))
        if self.x is None:
            return
        if dt <= 0.0:
            return
        d = 1 if dir_cmd > 0 else (-1 if dir_cmd < 0 else 0)
        if d != 0:
            self.v += d * self.push_accel * dt
        else:
            if self.v > 0:
                self.v = max(0.0, self.v - self.drag_accel * dt)
            elif self.v < 0:
                self.v = min(0.0, self.v + self.drag_accel * dt)
        self.v = max(-self.v_max, min(self.v_max, self.v))
        self.x += self.v * dt
        self.p += (self.process_accel_noise * dt) ** 2

    def update_quantized(self, raw_wx: float, now: float, dir_cmd: int = 0) -> float:
        """Quantized interval observation; returns innovation magnitude."""
        raw = float(raw_wx)
        now = float(now)
        if self._last_raw is None or abs(raw - self._last_raw) > 1e-6:
            self._last_raw = raw
            self._last_raw_change_t = now
        if self.x is None:
            self.reanchor(raw)
            return 0.0
        half = self.measurement_step_px * 0.5
        lo, hi = raw - half, raw + half
        reanchor_thresh = max(60.0, self.measurement_step_px * 2.25)
        if self.x < lo:
            innovation = lo - self.x
            if innovation >= reanchor_thresh:
                self.reanchor(raw)
                return innovation
            r = self.measurement_noise_floor
            s = self.p + r
            k = self.p / s if s > 0 else 0.0
            self.x += k * innovation
            self.x = max(lo, min(hi, self.x))
            self.p = (1.0 - k) * self.p
        elif self.x > hi:
            innovation = self.x - hi
            if innovation >= reanchor_thresh:
                self.reanchor(raw)
                return innovation
            r = self.measurement_noise_floor
            s = self.p + r
            k = self.p / s if s > 0 else 0.0
            self.x -= k * innovation
            self.x = max(lo, min(hi, self.x))
            self.p = (1.0 - k) * self.p
        else:
            innovation = 0.0
        # stable quantized observation while stopped -> vx = 0 constraint after 150ms
        if dir_cmd == 0 and (now - self._last_raw_change_t) >= 0.150:
            self.v = 0.0
        return innovation


class Kalman1D:
    """Legacy constant-velocity 1D Kalman filter (kept for compatibility)."""

    def __init__(self, x: float = 0.0, q: float = 40.0, r: float = 25.0, max_v: float = 420.0):
        self.x = float(x)
        self.v = 0.0
        self.p = 100.0
        self.q = float(q)
        self.r = float(r)
        self.max_v = float(max_v)

    def predict(self, dt: float, target_v: float | None = None) -> None:
        if dt <= 0:
            return
        if target_v is not None:
            self.v = 0.55 * self.v + 0.45 * float(target_v)
        else:
            self.v *= max(0.0, 1.0 - 1.5 * dt)
        self.v = max(-self.max_v, min(self.max_v, self.v))
        self.x += self.v * dt
        self.p += self.q * dt

    def update(self, z: float) -> float:
        s = self.p + self.r
        k = self.p / s if s > 0 else 0.0
        innov = float(z) - self.x
        self.x += k * innov
        self.p = (1.0 - k) * self.p
        return innov


@dataclass
class TrackerState:
    wx: float
    wy: float
    vx: float
    vy: float
    found: bool = False
    anchored_rope: bool = False
    raw_wx: float = 0.0
    raw_wy: float = 0.0
    scrolled: bool = False
    norm_pos: tuple[float, float] = (0.0, 0.0)
    other_players: list[tuple[int, int]] = field(default_factory=list)
    portals: list[tuple[int, int]] = field(default_factory=list)


class MiniMapTracker:
    """Localizer + InputAwareHorizontalKalman + rope X anchoring; Y uses raw world coordinate."""

    def __init__(self, meta: MiniMapMeta, canvas_bgr: np.ndarray | None = None,
                 walk_speed: float = 125.0, dpi_scale: float = 1.0,
                 localizer: MiniMapLocalizer | None = None,
                 rope_anchor_px: float = 8.0, obs_lag_sec: float = 0.115):
        self.meta = meta
        self.walk_speed = float(walk_speed)
        self.obs_lag_sec = float(obs_lag_sec)
        self.localizer = localizer or MiniMapLocalizer(meta, canvas_bgr, dpi_scale=dpi_scale)
        step = self.localizer.measurement_step_x or max(1.0, float(meta.width) / 64.0)
        # 绳上 X 锚定容差至少覆盖一个量化步长，避免格点抖动导致永远判不到绳中心
        self.rope_anchor_px = max(float(rope_anchor_px), float(step))
        self.kx = InputAwareHorizontalKalman(v_max=self.walk_speed, measurement_step_px=step)
        self.ky = None
        self._latest: LocalizeResult | None = None
        self._latest_ts = 0.0
        self._last_wy = 0.0
        self._last_dir = 0
        self._ladder_prev: int | None = None
        self._initialized = False

    def observe(self, roi_bgr: np.ndarray, now: float | None = None) -> LocalizeResult:
        res = self.localizer.locate(roi_bgr)
        if res.found:
            self._latest = res
            self._latest_ts = time.monotonic() if now is None else float(now)
            if res.measurement_step_x > 0:
                self.kx.measurement_step_px = max(1.0, float(res.measurement_step_x))
            if not self._initialized:
                self.kx.reanchor(res.wx)
                self._last_wy = res.wy
                self._initialized = True
        return res

    def reset_transient_on_resume(self) -> None:
        self.kx.v = 0.0
        self.kx.p = self.kx.measurement_noise_floor
        self.kx._last_raw = None
        self.kx._last_raw_change_t = 0.0
        self._ladder_prev = None

    def apply_tap_impulse(self, impulse_s: float) -> None:
        self.kx.apply_tap_impulse(impulse_s)

    def reset_calibration(self) -> None:
        self.localizer.reset_calibration()
        self.kx.reset()
        self._latest = None
        self._latest_ts = 0.0
        self._last_wy = 0.0
        self._ladder_prev = None
        self._initialized = False

    def step(self, dt: float, dir_cmd: int = 0, exec_state: str = "IDLE",
             ladder_id: int | None = None, rope_x: float | None = None,
             tap_impulse_s: float = 0.0, now: float | None = None,
             max_obs_age_s: float = 0.35) -> TrackerState:
        tnow = time.monotonic() if now is None else float(now)
        dir_cmd = 0 if dir_cmd not in (-1, 1) else int(dir_cmd)
        self._last_dir = dir_cmd
        self.kx.predict(max(0.0, min(0.25, float(dt))), dir_cmd=dir_cmd)
        if tap_impulse_s:
            self.kx.apply_tap_impulse(float(tap_impulse_s))

        raw_wx = raw_wy = 0.0
        found = False
        scrolled = False
        norm_pos = (0.0, 0.0)
        others: list[tuple[int, int]] = []
        portals: list[tuple[int, int]] = []
        measured = False
        if self._latest is not None and self._latest.found:
            age = tnow - self._latest_ts
            if age <= max_obs_age_s:
                raw_wx, raw_wy = self._latest.wx, self._latest.wy
                found = True
                scrolled = self._latest.scrolled
                norm_pos = self._latest.norm_pos
                others = list(self._latest.other_players)
                portals = list(self._latest.portals)
                self.kx.update_quantized(raw_wx, tnow, dir_cmd=dir_cmd)
                self._last_wy = raw_wy
                measured = True
            else:
                raw_wy = self._last_wy

        anchored = False
        rope_climb = (exec_state == "EXEC_CLIMB" and dir_cmd == 0)
        stable_ladder = (ladder_id is not None and ladder_id == self._ladder_prev)
        if rope_x is not None and measured and (rope_climb or stable_ladder):
            anchor_tol = max(self.rope_anchor_px, float(self.kx.measurement_step_px))
            if abs(float(rope_x) - raw_wx) <= anchor_tol:
                self.kx.x = float(rope_x)
                self.kx.v = 0.0
                anchored = True
        if ladder_id is not None:
            self._ladder_prev = ladder_id
        else:
            self._ladder_prev = None

        wx = self.kx.x if self.kx.x is not None else raw_wx
        return TrackerState(wx=float(wx), wy=float(self._last_wy), vx=float(self.kx.v), vy=0.0,
                            found=found, anchored_rope=anchored,
                            raw_wx=raw_wx, raw_wy=raw_wy, scrolled=scrolled,
                            norm_pos=norm_pos, other_players=others, portals=portals)

    @property
    def position(self) -> tuple[float, float]:
        return (float(self.kx.x) if self.kx.x is not None else 0.0), float(self._last_wy)


# ---------------------------------------------------------------------------
# 6. Topology snapping
# ---------------------------------------------------------------------------
def snap_world_position(raw_wx: float, raw_wy: float, map_data,
                        feet_offset: float = 56.0, climbing: bool = False,
                        ladder_id: int | None = None, rope=None,
                        platform_tolerance: float = 180.0,
                        rope_x_tolerance: float = 12.0) -> tuple[float, float, str]:
    """Snap to rope (climbing) or platform Y only; never snaps X to platform center."""
    if map_data is None:
        return float(raw_wx), float(raw_wy), "none"
    if climbing and rope is not None:
        if abs(float(raw_wx) - float(rope.x)) <= rope_x_tolerance:
            ys = max(float(rope.min_y) if hasattr(rope, "min_y") else min(rope.y1, rope.y2),
                     min(float(raw_wy), max(rope.y1, rope.y2)))
            return float(rope.x), ys, "rope"
    if climbing and ladder_id is not None:
        for r in getattr(map_data, "ropes", []):
            if int(r.id) == int(ladder_id) and abs(float(raw_wx) - float(r.x)) <= rope_x_tolerance:
                return float(r.x), max(min(float(raw_wy), max(r.y1, r.y2)), min(r.y1, r.y2)), "rope"
    best = None
    for fh in getattr(map_data, "footholds", []):
        try:
            surface_y = fh.y_at(float(raw_wx))
        except Exception:  # noqa: BLE001
            continue
        if surface_y is None:
            continue
        cand_y = float(surface_y) - float(feet_offset)
        diff = abs(cand_y - float(raw_wy))
        if diff <= platform_tolerance and (best is None or diff < best[0]):
            best = (diff, cand_y)
    if best is not None:
        return float(raw_wx), float(best[1]), "platform"
    return float(raw_wx), float(raw_wy), "none"
