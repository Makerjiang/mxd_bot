"""基于真实小地图 (wx, wy) 轨迹的拓扑自校准模块。

只消费小地图反算轨迹（不接收主画面 YOLO 像素框），以 topology.json 为初稿逐步校正：
  1. 平稳站立/平走采样，拟合平台高度（支持斜坡分段线性）与有效支撑区间，可平滑扩边；
  2. 对齐起跳行走期间意外掉崖，二次确认后收缩平台边界并重算边；
  3. 爬绳期间锁定真实 rope.x 中位数与实际爬到的 y_top / y_bottom，抓绳连续失败记录偏移并提示/微调；
  4. JUMP 边记录起跳/落点，多次失败回退 takeoff_x 并累计惩罚权重；
  5. 受击/击退、瞬移、暂停恢复、帧延迟异常、单帧位移突变时暂停采样与回写；
  6. 写回前备份为 topology.bak.json，节流保存，支持恢复备份。
"""
from __future__ import annotations

import copy
import json
import math
import os
import shutil
import time
from statistics import median
from typing import Any, Callable, Optional

from navigation.topology_doc04 import (
    PlatformEdge, PlatformGraph, PlatformNode,
    load_topology_cache, save_topology_cache,
)

DEFAULT_CONFIG: dict[str, Any] = {
    "auto_enabled": True,
    "record_mode": False,
    "feet_offset": 56.0,
    "cliff_margin_px": 12.0,
    "stable_vy_eps": 35.0,          # 平走/站立允许的竖直速度（px/s）
    "slope_vy_extra": 260.0,        # 斜坡平走额外允许的竖直速度
    "fall_vy_thresh": 70.0,         # 判定垂直下落的 vy 阈值（px/s）
    "fall_drop_px": 26.0,           # 相对平台表面的下坠偏差阈值
    "support_y_tol": 34.0,          # 平台高度匹配容差
    "match_x_margin_px": 24.0,      # 初稿边界外仍可匹配平台的余量
    "record_match_x_margin_px": 90.0,
    "expand_confirm_samples": 4,
    "record_expand_confirm_samples": 2,
    "expand_min_gap_px": 3.0,
    "expand_step_px": 12.0,
    "expand_max_gap_px": 80.0,
    "fit_batch_samples": 2,
    "fit_bin_px": 40.0,
    "fit_flat_tol_px": 6.0,
    "fit_max_samples": 600,
    "shrink_confirm_count": 2,
    "shrink_min_gap_px": 3.0,
    "shrink_max_gap_px": 40.0,
    "min_platform_width_px": 24.0,
    "jump_disp_max_px": 150.0,      # 单帧位移突变阈值（瞬移/击退/误跳）
    "teleport_guard_s": 0.5,
    "hit_guard_s": 0.8,
    "resume_guard_s": 0.5,
    "frame_delay_max_s": 0.32,
    "rope_min_samples": 4,
    "rope_min_climb_px": 18.0,
    "rope_x_adjust_min_px": 2.0,
    "rope_x_max_adjust_px": 24.0,
    "rope_fail_confirm": 2,
    "rope_fail_min_offset_px": 3.0,
    "rope_fail_max_offset_px": 40.0,
    "jump_fail_confirm": 2,
    "jump_fail_step_px": 16.0,
    "edge_penalty_per_fail": 12.0,
    "save_throttle_s": 2.0,
    "record_new_platform_samples": 6,
    "orphan_window_s": 4.0,
    "orphan_max_width_px": 160.0,
}


def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(v)))


class TopologyCalibrator:
    def __init__(self, graph: PlatformGraph, topology_path: Optional[str] = None,
                 backup_path: Optional[str] = None, cfg: dict | None = None,
                 log_fn: Optional[Callable[[str], None]] = None,
                 clock: Callable[[], float] = time.monotonic):
        self.graph = graph
        self.cfg = dict(DEFAULT_CONFIG)
        if cfg:
            self.cfg.update({k: v for k, v in cfg.items() if v is not None})
        self.topology_path = str(topology_path) if topology_path else None
        if backup_path is None and self.topology_path:
            backup_path = os.path.join(os.path.dirname(os.path.abspath(self.topology_path)),
                                       "topology.bak.json")
        self.backup_path = str(backup_path) if backup_path else None
        self.log_fn = log_fn
        self._clock = clock
        self.diag: list[str] = []
        self.auto_enabled = bool(self.cfg.get("auto_enabled", True))
        self.record_mode = bool(self.cfg.get("record_mode", False))

        self._samples: dict[int, list[tuple[float, float]]] = {}
        self._seen: dict[int, list[float]] = {}
        self._last_stable: dict[int, tuple[float, float]] = {}
        self._expand_streak: dict[tuple[int, str], int] = {}
        self._fit_pending: dict[int, int] = {}
        self._orphan: list[tuple[float, float, float]] = []

        self._clean_until = 0.0
        self._paused_prev = False
        self._last_pos: Optional[tuple[float, float, float]] = None
        self._fall_pending: Optional[dict] = None
        self._walk_ctx: Optional[dict] = None
        self._jumping = False
        self._jump_ctx: Optional[dict] = None

        self._climb_id: Optional[int] = None
        self._climb_xs: list[float] = []
        self._climb_ys: list[float] = []
        self._climb_rope_x: Optional[float] = None
        self._rope_fail: dict[int, dict] = {}
        self._edge_consec_fail: dict[tuple, int] = {}
        self._edge_attempts: dict[tuple, list[int]] = {}

        self._dirty = False
        self._last_save = 0.0
        self._last_change_ts = 0.0

    # ------------------------------------------------------------------ utils
    def _log(self, msg: str) -> None:
        line = "[cal] " + str(msg)
        self.diag.append(line)
        if len(self.diag) > 300:
            del self.diag[:len(self.diag) - 300]
        fn = self.log_fn
        if fn is not None:
            try:
                fn(line)
            except Exception:  # noqa: BLE001
                pass

    def set_modes(self, auto_enabled: Optional[bool] = None,
                  record_mode: Optional[bool] = None) -> dict:
        if auto_enabled is not None:
            self.auto_enabled = bool(auto_enabled)
        if record_mode is not None:
            self.record_mode = bool(record_mode)
        self._log("模式更新: auto=%s record=%s" % (self.auto_enabled, self.record_mode))
        self._last_change_ts = self._clock()
        return {"auto_enabled": self.auto_enabled, "record_mode": self.record_mode}

    def _active(self) -> bool:
        return bool(self.auto_enabled or self.record_mode)

    def _suspended(self, now: float) -> bool:
        return float(now) < self._clean_until

    def _reset_transient(self) -> None:
        self._last_pos = None
        self._walk_ctx = None
        self._fall_pending = None
        self._jumping = False
        self._jump_ctx = None
        self._orphan = []
        self._expand_streak = {}

    def clear_motion_context(self) -> None:
        """FSM 停止/重启时清理行走与跳跃上下文，避免残留状态阻塞采样。"""
        self._walk_ctx = None
        self._jump_ctx = None
        self._jumping = False
        self._climb_id = None
        self._climb_xs = []
        self._climb_ys = []
        self._climb_rope_x = None

    def _node(self, pid: Any) -> Optional[PlatformNode]:
        if pid is None:
            return None
        try:
            return self.graph.node(int(pid))
        except Exception:  # noqa: BLE001
            return None

    def _rope(self, rope_id: Any):
        if rope_id is None:
            return None
        try:
            rid = int(rope_id)
        except Exception:  # noqa: BLE001
            return None
        for r in getattr(self.graph, "ladder_ropes", []) or []:
            if int(getattr(r, "id", -1)) == rid:
                return r
        return None

    # ----------------------------------------------------------- filters/hooks
    def notify_pause(self, now: Optional[float] = None) -> None:
        self._paused_prev = True
        self._reset_transient()

    def notify_resume(self, now: Optional[float] = None) -> None:
        t = self._clock() if now is None else float(now)
        if self._paused_prev:
            self._paused_prev = False
        self._clean_until = max(self._clean_until, t + float(self.cfg.get("resume_guard_s", 0.5)))
        self._reset_transient()

    def notify_hit(self, now: Optional[float] = None) -> None:
        t = self._clock() if now is None else float(now)
        self._clean_until = max(self._clean_until, t + float(self.cfg.get("hit_guard_s", 0.8)))
        self._reset_transient()
        self._log("受击/击退过滤: 暂停采样与回写至 +%.1fs" % float(self.cfg.get("hit_guard_s", 0.8)))

    def notify_teleport(self, now: Optional[float] = None) -> None:
        t = self._clock() if now is None else float(now)
        self._clean_until = max(self._clean_until, t + float(self.cfg.get("teleport_guard_s", 0.5)))
        self._reset_transient()
        self._log("瞬移过滤: 暂停采样与回写至 +%.1fs" % float(self.cfg.get("teleport_guard_s", 0.5)))

    # ----------------------------------------------------------- platform match
    def _surface_obs(self, wy: float) -> float:
        return float(wy) + float(self.cfg.get("feet_offset", 56.0))

    def _match_platform(self, wx: float, wy: float) -> Optional[tuple[PlatformNode, float]]:
        surf = self._surface_obs(wy)
        xmargin = float(self.cfg.get("record_match_x_margin_px", 90.0)
                        if self.record_mode else self.cfg.get("match_x_margin_px", 24.0))
        ytol = float(self.cfg.get("support_y_tol", 34.0))
        best = None
        for n in self.graph.nodes:
            over = 0.0
            if wx < n.x_min:
                over = float(n.x_min) - float(wx)
            elif wx > n.x_max:
                over = float(wx) - float(n.x_max)
            if over > xmargin:
                continue
            cx = _clamp(wx, n.x_min, n.x_max)
            sy = float(n.surface_y_at(cx))
            dy = surf - sy
            if abs(dy) > ytol:
                continue
            score = over * 1.6 + abs(dy)
            if best is None or score < best[0]:
                best = (score, n, sy, dy, over)
        if best is None:
            return None
        return best[1], float(best[3])

    def _is_sloped(self, node: PlatformNode) -> bool:
        if node.fitted_lines:
            vals = [float(l.get("y1", 0)) for l in node.fitted_lines] + \
                   [float(l.get("y2", 0)) for l in node.fitted_lines]
            return (max(vals) - min(vals)) > float(self.cfg.get("fit_flat_tol_px", 6.0))
        return any(abs(float(s.get("y2", 0)) - float(s.get("y1", 0))) > 1.0
                   for s in (node.raw_lines or []))

    # ----------------------------------------------------------- fit / expand
    @staticmethod
    def _fit_points_to_lines(points: list[tuple[float, float]], x_lo: float, x_hi: float,
                             bin_px: float, flat_tol: float) -> list[dict]:
        if not points:
            return []
        pts = sorted(points, key=lambda p: p[0])
        ys = [p[1] for p in pts]
        if max(ys) - min(ys) <= flat_tol:
            ymed = float(median(ys))
            return [{"x1": float(x_lo), "y1": ymed, "x2": float(x_hi), "y2": ymed}]
        # 分段线性：按 x 分桶取中位数
        bins: dict[int, list[tuple[float, float]]] = {}
        b = max(8.0, float(bin_px))
        for x, y in pts:
            k = int(math.floor(float(x) / b))
            bins.setdefault(k, []).append((float(x), float(y)))
        centers = []
        for k in sorted(bins):
            xs = [p[0] for p in bins[k]]
            yy = [p[1] for p in bins[k]]
            centers.append((float(median(xs)), float(median(yy))))
        if len(centers) == 1:
            cx, cy = centers[0]
            return [{"x1": float(x_lo), "y1": cy, "x2": float(x_hi), "y2": cy}]
        lines: list[dict] = []
        for i in range(len(centers) - 1):
            x1, y1 = centers[i]
            x2, y2 = centers[i + 1]
            if x2 - x1 < 1e-6:
                continue
            lines.append({"x1": x1, "y1": y1, "x2": x2, "y2": y2})
        if not lines:
            ymed = float(median(ys))
            return [{"x1": float(x_lo), "y1": ymed, "x2": float(x_hi), "y2": ymed}]
        # 向平台左右边界延伸首尾段（保持斜率）
        first = lines[0]
        sl1 = (first["y2"] - first["y1"]) / max(1e-6, first["x2"] - first["x1"])
        if first["x1"] > x_lo:
            first["x1"] = float(x_lo)
            first["y1"] = float(first["y1"] + sl1 * (x_lo - centers[0][0]))
        last = lines[-1]
        sl2 = (last["y2"] - last["y1"]) / max(1e-6, last["x2"] - last["x1"])
        if last["x2"] < x_hi:
            last["x2"] = float(x_hi)
            last["y2"] = float(last["y2"] + sl2 * (x_hi - centers[-1][0]))
        return lines

    def _fit_node(self, node: PlatformNode, force_log: bool = False) -> None:
        pts = self._samples.get(node.id) or []
        if not pts:
            return
        lines = self._fit_points_to_lines(
            pts, float(node.x_min), float(node.x_max),
            float(self.cfg.get("fit_bin_px", 40.0)),
            float(self.cfg.get("fit_flat_tol_px", 6.0)))
        if not lines:
            return
        ys = [float(p[1]) for p in pts]
        ymed = float(median(ys))
        old_y = float(node.y)
        old_lines = copy.deepcopy(node.fitted_lines)
        changed = abs(ymed - old_y) >= 0.6 or lines != old_lines
        node.fitted_lines = lines
        node.y = int(math.floor(ymed + 0.5))
        if changed:
            node.calibrated_count = int(node.calibrated_count or 0) + 1
            self._last_change_ts = self._clock()
            if force_log or abs(ymed - old_y) >= 1.0:
                slope = any(abs(float(l["y2"]) - float(l["y1"])) > 1.0 for l in lines)
                self._log("平台#%d %s拟合 y %.1f -> %.1f (n=%d, 段=%d)" % (
                    node.id, "斜坡" if slope else "平面", old_y, ymed, len(pts), len(lines)))
        seen = self._seen.get(node.id)
        if seen:
            node.verified_min_x = round(float(seen[0]), 1)
            node.verified_max_x = round(float(seen[1]), 1)
        node.confidence = round(min(1.0, 0.1 + 0.9 * min(1.0, len(pts) / 30.0)), 3)
        if changed:
            self._mark_dirty()

    def _apply_expand(self, node: PlatformNode, seen: list[float]) -> None:
        changed = False
        old_min, old_max = float(node.x_min), float(node.x_max)
        if seen[0] < old_min:
            gap = old_min - seen[0]
            if gap >= float(self.cfg.get("expand_min_gap_px", 3.0)):
                step = max(4.0, float(self.cfg.get("expand_step_px", 12.0)))
                new_min = int(math.floor(max(seen[0], old_min - step) + 0.5)) if gap > step \
                    else int(math.floor(seen[0] + 0.5))
                if new_min < node.x_min:
                    node.x_min = new_min
                    self._log("平台#%d 左边界 %d -> %d (平稳行走确认)" % (node.id, old_min, node.x_min))
                    changed = True
        if seen[1] > old_max:
            gap = seen[1] - old_max
            if gap >= float(self.cfg.get("expand_min_gap_px", 3.0)):
                step = max(4.0, float(self.cfg.get("expand_step_px", 12.0)))
                new_max = int(math.ceil(min(seen[1], old_max + step) - 0.5)) if gap > step \
                    else int(math.ceil(seen[1] - 0.5))
                if new_max > node.x_max:
                    node.x_max = new_max
                    self._log("平台#%d 右边界 %d -> %d (平稳行走确认)" % (node.id, old_max, node.x_max))
                    changed = True
        if changed:
            node.length = int(max(0, node.x_max - node.x_min))
            node.calibrated_count = int(node.calibrated_count or 0) + 1
            node.confidence = max(float(node.confidence or 0.0), 0.55)
            self._samples[node.id] = [(float(x), float(y)) for x, y in self._samples.get(node.id, [])
                                      if float(node.x_min) - 8 <= float(x) <= float(node.x_max) + 8]
            self._fit_node(node, force_log=True)
            self._rebuild_edges()
            self._mark_dirty()

    def _ingest_stable(self, wx: float, wy: float, now: float) -> None:
        if not self._active():
            return
        match = self._match_platform(wx, wy)
        if match is None:
            if self.record_mode:
                self._ingest_orphan(wx, wy, now)
            return
        node, _dy = match
        surf = self._surface_obs(wy)
        pts = self._samples.setdefault(node.id, [])
        pts.append((float(wx), float(surf)))
        cap = int(self.cfg.get("fit_max_samples", 600))
        if len(pts) > cap:
            del pts[:len(pts) - cap]
        seen = self._seen.setdefault(node.id, [float(wx), float(wx)])
        seen[0] = min(seen[0], float(wx))
        seen[1] = max(seen[1], float(wx))
        self._last_stable[node.id] = (float(wx), now)

        # 支撑区间扩展：初稿边界外稳定平走达到确认次数才平滑外扩
        side = None
        if wx < node.x_min - 0.5:
            side = "left"
        elif wx > node.x_max + 0.5:
            side = "right"
        if side is not None:
            gap = (node.x_min - wx) if side == "left" else (wx - node.x_max)
            if gap <= float(self.cfg.get("expand_max_gap_px", 80.0)):
                k = (node.id, side)
                self._expand_streak[k] = self._expand_streak.get(k, 0) + 1
                need = int(self.cfg.get("record_expand_confirm_samples", 2) if self.record_mode
                           else self.cfg.get("expand_confirm_samples", 4))
                if self._expand_streak[k] >= need:
                    self._expand_streak[k] = 0
                    self._apply_expand(node, seen)
                    return
            else:
                self._expand_streak[(node.id, side)] = 0
        else:
            self._expand_streak[(node.id, "left")] = 0
            self._expand_streak[(node.id, "right")] = 0

        # 拟合节流（每 N 个样本更新一次）
        self._fit_pending[node.id] = self._fit_pending.get(node.id, 0) + 1
        batch = max(1, int(self.cfg.get("fit_batch_samples", 2)))
        if self._fit_pending[node.id] >= batch:
            self._fit_pending[node.id] = 0
            self._fit_node(node)

    def _ingest_orphan(self, wx: float, wy: float, now: float) -> None:
        surf = self._surface_obs(wy)
        self._orphan.append((float(wx), float(surf), float(now)))
        win = float(self.cfg.get("orphan_window_s", 4.0))
        self._orphan = [p for p in self._orphan if now - p[2] <= win]
        need = int(self.cfg.get("record_new_platform_samples", 6))
        if len(self._orphan) < need:
            return
        xs = [p[0] for p in self._orphan]
        ys = [p[1] for p in self._orphan]
        if max(xs) - min(xs) > float(self.cfg.get("orphan_max_width_px", 160.0)):
            self._orphan = self._orphan[-need // 2:]
            return
        if max(ys) - min(ys) > float(self.cfg.get("support_y_tol", 34.0)):
            return
        new_id = max([n.id for n in self.graph.nodes] + [0]) + 1
        ymed = float(median(ys))
        x_min = int(math.floor(min(xs) + 0.5))
        x_max = int(math.ceil(max(xs) - 0.5))
        if x_max - x_min < 12:
            x_min -= 6
            x_max += 6
        node = PlatformNode(id=new_id, x_min=x_min, x_max=x_max,
                            y=int(math.floor(ymed + 0.5)), length=max(0, x_max - x_min),
                            calibrated_count=1, confidence=0.3)
        self.graph.add_node(node)
        self._samples[new_id] = [(float(x), float(y)) for x, y, _t in self._orphan]
        self._seen[new_id] = [float(x_min), float(x_max)]
        self._fit_node(node, force_log=True)
        self._log("录制模式新建平台#%d [%d,%d] y=%.1f (n=%d)" % (
            new_id, x_min, x_max, ymed, len(self._orphan)))
        self._orphan = []
        self._rebuild_edges()
        self._mark_dirty()

    # ------------------------------------------------------- accidental fall
    def begin_walk_align(self, from_pid: Optional[int], action: str,
                         takeoff_x: Optional[float] = None,
                         bounds: Optional[tuple] = None,
                         now: Optional[float] = None,
                         wx: Optional[float] = None, wy: Optional[float] = None) -> None:
        t = self._clock() if now is None else float(now)
        node = self._node(from_pid)
        if node is not None and wx is not None:
            self._last_stable.setdefault(int(node.id), (float(wx), t))
        self._walk_ctx = {
            "from_pid": int(from_pid) if from_pid is not None else None,
            "action": str(action),
            "takeoff_x": None if takeoff_x is None else float(takeoff_x),
            "bounds": tuple(bounds) if bounds is not None else None,
            "started": t,
        }
        self._jumping = False

    def end_walk_align(self, now: Optional[float] = None) -> None:
        self._walk_ctx = None

    def _handle_accidental_fall(self, wx: float, wy: float, vy: float, now: float) -> None:
        ctx = self._walk_ctx
        if ctx is None or ctx.get("from_pid") is None:
            return
        if self._jumping:
            return
        node = self._node(ctx.get("from_pid"))
        if node is None:
            return
        surf_obs = self._surface_obs(wy)
        # 相对平台表面下坠超过阈值，且竖直向下速度超阈值
        drop = surf_obs - float(node.surface_y_at(_clamp(wx, node.x_min, node.x_max)))
        if vy <= float(self.cfg.get("fall_vy_thresh", 70.0)) or drop <= float(self.cfg.get("fall_drop_px", 26.0)):
            return
        self._walk_ctx = None
        last = self._last_stable.get(node.id)
        if last is None:
            return
        safe_x = float(last[0])
        center = (float(node.x_min) + float(node.x_max)) * 0.5
        side = "right" if safe_x >= center else "left"
        if side == "right":
            gap = float(node.x_max) - safe_x
        else:
            gap = safe_x - float(node.x_min)
        if gap < float(self.cfg.get("shrink_min_gap_px", 3.0)) or \
                gap > float(self.cfg.get("shrink_max_gap_px", 40.0)):
            self._log("平台#%d %s侧意外掉落 最后稳站=%.1f 与边界差=%.1f 超出3~40px 忽略" % (
                node.id, "右" if side == "right" else "左", safe_x, gap))
            return
        fp = self._fall_pending
        if fp is not None and fp.get("pid") == node.id and fp.get("side") == side:
            count = int(fp.get("count", 0)) + 1
        else:
            count = 1
        self._fall_pending = {"pid": node.id, "side": side, "count": count,
                              "safe_x": safe_x, "ts": now}
        confirm = int(self.cfg.get("shrink_confirm_count", 2))
        if count < confirm:
            self._log("平台#%d %s侧意外掉落 记录%d/%d 最后稳站=%.1f 边界差=%.1f" % (
                node.id, "右" if side == "right" else "左", count, confirm, safe_x, gap))
            return
        # 二次确认 -> 内缩边界到真实稳站点
        min_w = float(self.cfg.get("min_platform_width_px", 24.0))
        if side == "right":
            old = int(node.x_max)
            new_max = int(math.floor(safe_x + 0.5))
            new_max = max(int(math.ceil(node.x_min + min_w)), min(old, new_max))
            if new_max >= old:
                self._fall_pending = None
                return
            node.x_max = new_max
        else:
            old = int(node.x_min)
            new_min = int(math.ceil(safe_x - 0.5))
            new_min = min(int(math.floor(node.x_max - min_w)), max(old, new_min))
            if new_min <= old:
                self._fall_pending = None
                return
            node.x_min = new_min
        node.length = int(max(0, node.x_max - node.x_min))
        node.calibrated_count = int(node.calibrated_count or 0) + 1
        node.confidence = max(float(node.confidence or 0.0), 0.75)
        if side == "right":
            node.verified_max_x = float(node.x_max)
            self._log("平台#%d 右边界 %d -> %d (掉崖确认%d次)" % (
                node.id, old, node.x_max, count))
        else:
            node.verified_min_x = float(node.x_min)
            self._log("平台#%d 左边界 %d -> %d (掉崖确认%d次)" % (
                node.id, old, node.x_min, count))
        self._fall_pending = None
        self._rebuild_edges()
        self._mark_dirty()
        self.maybe_flush(now, force=True)

    # -------------------------------------------------------- rope anchoring
    def on_climb_sample(self, rope_id: Optional[Any], wx: float, wy: float,
                        now: Optional[float] = None, raw_wx: Optional[float] = None,
                        rope_x: Optional[float] = None) -> None:
        t = self._clock() if now is None else float(now)
        if not self._active() or self._suspended(t):
            return
        if rope_id is None:
            self.finish_climb(t)
            return
        rid = int(rope_id)
        if self._climb_id is not None and self._climb_id != rid:
            self.finish_climb(t)
        self._climb_id = rid
        if rope_x is not None:
            self._climb_rope_x = float(rope_x)
        xs = raw_wx if raw_wx is not None else wx
        self._climb_xs.append(float(xs))
        self._climb_ys.append(float(wy))
        cap = 300
        if len(self._climb_xs) > cap:
            del self._climb_xs[:len(self._climb_xs) - cap]
            del self._climb_ys[:len(self._climb_ys) - cap]

    def finish_climb(self, now: Optional[float] = None) -> Optional[dict]:
        t = self._clock() if now is None else float(now)
        rid = self._climb_id
        xs, ys = list(self._climb_xs), list(self._climb_ys)
        self._climb_id = None
        self._climb_xs = []
        self._climb_ys = []
        self._climb_rope_x = None
        if rid is None or not self._active():
            return None
        if len(xs) < int(self.cfg.get("rope_min_samples", 4)):
            return None
        if max(ys) - min(ys) < float(self.cfg.get("rope_min_climb_px", 18.0)):
            return None
        # 横向必须"钉在绳上"才有资格反写绳 X。若采样期间 X 来回移动，
        # 说明这不是攀爬（是在走向绳位），用它求中位数会把绳校准到错误位置。
        spread = max(xs) - min(xs)
        spread_max = float(self.cfg.get("rope_x_spread_max_px", 36.0))
        if spread > spread_max:
            self._log("绳索#%d 放弃锚定: 横向抖动%.1fpx>%.1fpx（走位采样而非攀爬）" % (
                rid, spread, spread_max))
            return None
        rope = self._rope(rid)
        if rope is None:
            return None
        med_x = float(median(xs))
        top_y = round(min(ys), 1)
        bottom_y = round(max(ys), 1)
        old_x = float(rope.x)
        rope.verified_x = round(med_x, 1)
        rope.verified_top_y = top_y
        rope.verified_bottom_y = bottom_y
        rope.calibrated_count = int(getattr(rope, "calibrated_count", 0) or 0) + 1
        rope.confidence = round(min(1.0, 0.2 + 0.8 * min(1.0, len(xs) / 20.0)), 3)
        changed = False
        if abs(med_x - old_x) >= float(self.cfg.get("rope_x_adjust_min_px", 2.0)) and \
                abs(med_x - old_x) <= float(self.cfg.get("rope_x_max_adjust_px", 24.0)):
            rope.x = round(med_x, 1)
            self._log("绳索#%d X %.1f -> %.1f (中位数 n=%d, y_top=%.1f, y_bottom=%.1f)" % (
                rid, old_x, float(rope.x), len(xs), top_y, bottom_y))
            self._rebuild_edges()
            changed = True
        else:
            self._log("绳索#%d 锚定 X=%.1f (原 %.1f, n=%d, y_top=%.1f, y_bottom=%.1f)" % (
                rid, med_x, old_x, len(xs), top_y, bottom_y))
        self._rope_fail.pop(rid, None)
        self._mark_dirty()
        self.maybe_flush(t, force=changed)
        return {"rope_id": rid, "x": med_x, "top_y": top_y, "bottom_y": bottom_y,
                "adjusted": changed}

    def on_rope_grab_fail(self, rope_id: Optional[Any], takeoff_x: Optional[float] = None,
                          eff_wx: Optional[float] = None, rope_x: Optional[float] = None,
                          now: Optional[float] = None) -> None:
        t = self._clock() if now is None else float(now)
        if not self._active() or rope_id is None:
            return
        rid = int(rope_id)
        rope = self._rope(rid)
        rx = float(rope.x) if rope is not None else (float(rope_x) if rope_x is not None else None)
        if rx is None:
            return
        if eff_wx is not None:
            offset = float(eff_wx) - rx
        elif takeoff_x is not None:
            offset = float(takeoff_x) - rx
        else:
            offset = 0.0
        rec = self._rope_fail.setdefault(rid, {"count": 0, "offsets": [], "takeoff": None})
        rec["count"] += 1
        rec["offsets"].append(offset)
        rec["takeoff"] = takeoff_x
        confirm = int(self.cfg.get("rope_fail_confirm", 2))
        if rec["count"] < confirm:
            return
        mean_off = sum(rec["offsets"]) / max(1, len(rec["offsets"]))
        self._log("绳索#%d 抓绳连续失败%d次 起跳x=%s 绳x=%.1f 错失偏移=%.1fpx" % (
            rid, rec["count"], ("%.1f" % takeoff_x) if takeoff_x is not None else "?", rx, mean_off))
        if rope is not None and abs(mean_off) >= float(self.cfg.get("rope_fail_min_offset_px", 3.0)) and \
                abs(mean_off) <= float(self.cfg.get("rope_fail_max_offset_px", 40.0)):
            old = float(rope.x)
            rope.x = round(old + mean_off * 0.5, 1)
            rope.calibrated_count = int(getattr(rope, "calibrated_count", 0) or 0) + 1
            rope.confidence = max(float(getattr(rope, "confidence", 0.0) or 0.0), 0.5)
            self._log("绳索#%d 微调 X %.1f -> %.1f (连续抓绳失败偏移, 可配合检查 obs_lag_sec)" % (
                rid, old, float(rope.x)))
            self._rebuild_edges()
            self._mark_dirty()
            self.maybe_flush(t)
        else:
            self._log("绳索#%d 建议检查 obs_lag_sec 或绳x (平均错失偏移 %.1fpx)" % (rid, mean_off))
        rec["count"] = 0
        rec["offsets"] = []

    # ----------------------------------------------------- jump edge verify
    def _edge_key(self, edge: Any) -> tuple:
        return (int(getattr(edge, "from_id", -1)), int(getattr(edge, "to_id", -1)),
                str(getattr(edge, "action", "")), getattr(edge, "ladder_id", None))

    def _resolve_edge(self, edge: Any) -> Any:
        """按 key 找回 graph 中最新边对象（边界重算后旧引用可能失效）。"""
        key = self._edge_key(edge)
        for e in self.graph.edges:
            if self._edge_key(e) == key:
                return e
        return edge

    def on_jump_attempt(self, edge: Any, from_pid: Any, action: str,
                        takeoff_x: Optional[float] = None, raw_wx: Optional[float] = None,
                        eff_wx: Optional[float] = None, vx: float = 0.0,
                        now: Optional[float] = None) -> None:
        t = self._clock() if now is None else float(now)
        self._walk_ctx = None
        self._jumping = True
        self._jump_ctx = {"key": self._edge_key(edge), "action": str(action),
                          "takeoff_x": takeoff_x, "raw_wx": raw_wx, "eff_wx": eff_wx,
                          "vx": vx, "ts": t}

    def on_jump_result(self, edge: Any, landed_pid: Optional[int],
                       wx: Optional[float], wy: Optional[float], verified: bool,
                       now: Optional[float] = None) -> None:
        t = self._clock() if now is None else float(now)
        self._jumping = False
        self._jump_ctx = None
        edge = self._resolve_edge(edge)
        action = str(getattr(edge, "action", ""))
        if not action.startswith("JUMP"):
            self._jump_ctx = None
            return
        key = self._edge_key(edge)
        rec = self._edge_attempts.setdefault(key, [0, 0])   # [ok, fail]
        consec = self._edge_consec_fail.get(key, 0)
        if verified:
            rec[0] += 1
            self._edge_consec_fail[key] = 0
            edge.calibrated_count = int(getattr(edge, "calibrated_count", 0) or 0) + 1
            edge.confidence = round(rec[0] / max(1, rec[0] + rec[1]), 3)
            edge.penalty_weight = round(max(0.0, float(getattr(edge, "penalty_weight", 0.0) or 0.0) * 0.5), 2)
            self._mark_dirty()
        else:
            rec[1] += 1
            consec += 1
            self._edge_consec_fail[key] = consec
            edge.calibrated_count = int(getattr(edge, "calibrated_count", 0) or 0) + 1
            edge.fail_count = int(getattr(edge, "fail_count", 0) or 0) + 1
            edge.confidence = round(rec[0] / max(1, rec[0] + rec[1]), 3)
            edge.penalty_weight = round(float(getattr(edge, "penalty_weight", 0.0) or 0.0)
                                        + float(self.cfg.get("edge_penalty_per_fail", 12.0)), 2)
            confirm = int(self.cfg.get("jump_fail_confirm", 2))
            if consec >= confirm:
                self._adjust_takeoff(edge, wx, action, consec, now=t)
            else:
                self._log("边#%s->%s %s 落点未验证成功 (%d/%d)" % (
                    getattr(edge, "from_id", "?"), getattr(edge, "to_id", "?"),
                    action, consec, confirm))
            self._mark_dirty()
        # 任何成功验证都表示当前未处于连续掉崖链路
        if verified:
            self._fall_pending = None

    def _adjust_takeoff(self, edge: Any, actual_wx: Optional[float], action: str,
                        consec: int, now: float) -> None:
        if actual_wx is None or edge.takeoff_x is None:
            self._log("边#%s->%s %s 连续失败%d次 已累计惩罚权重=%.1f" % (
                getattr(edge, "from_id", "?"), getattr(edge, "to_id", "?"), action,
                consec, float(getattr(edge, "penalty_weight", 0.0) or 0.0)))
            return
        q = self._node(getattr(edge, "to_id", None))
        p = self._node(getattr(edge, "from_id", None))
        if q is None or p is None:
            return
        delta = 0.0
        step = float(self.cfg.get("jump_fail_step_px", 16.0))
        if action == "JUMP_RIGHT":
            if actual_wx < float(q.x_min) - 1.0:
                delta = +step       # 跳短了：起跳点向目标/右移
            elif actual_wx > float(q.x_max) + 1.0:
                delta = -step       # 跳过头：起跳点回退左移
        elif action == "JUMP_LEFT":
            if actual_wx > float(q.x_max) + 1.0:
                delta = -step       # 跳短了（落点偏右）：起跳点向左移
            elif actual_wx < float(q.x_min) - 1.0:
                delta = +step       # 跳过头（落点偏左）：起跳点回退右移
        if delta == 0.0:
            self._log("边#%d->%d %s 连续失败%d次 实际落点=%.1f 未超出目标范围 仅累计惩罚权重=%.1f" % (
                edge.from_id, edge.to_id, action, consec, float(actual_wx),
                float(getattr(edge, "penalty_weight", 0.0) or 0.0)))
            return
        margin = float(self.cfg.get("cliff_margin_px", 12.0))
        lo = float(p.x_min) + margin
        hi = float(p.x_max) - margin
        old = float(edge.takeoff_x)
        new = _clamp(old + delta, lo, hi) if lo <= hi else old
        if abs(new - old) < 0.5:
            self._log("边#%d->%d %s 连续失败%d次 takeoff_x=%.1f 已到安全边界 无法继续回退" % (
                edge.from_id, edge.to_id, action, consec, old))
            return
        edge.takeoff_x = round(new, 1)
        edge.takeoff_offset = round(float(getattr(edge, "takeoff_offset", 0.0) or 0.0) + (new - old), 1)
        self._log("边#%d->%d %s 连续失败%d次 回退 takeoff_x %.1f -> %.1f (实际落点=%.1f 偏移累计=%.1f 惩罚=%.1f)" % (
            edge.from_id, edge.to_id, action, consec, old, new, float(actual_wx),
            float(edge.takeoff_offset), float(getattr(edge, "penalty_weight", 0.0) or 0.0)))

    def on_edge_result(self, edge: Any, landed_pid: Optional[int],
                       pos: Optional[tuple], verified: bool,
                       now: Optional[float] = None) -> None:
        t = self._clock() if now is None else float(now)
        edge = self._resolve_edge(edge)
        action = str(getattr(edge, "action", ""))
        wx = float(pos[0]) if pos is not None else None
        wy = float(pos[1]) if pos is not None else None
        if action.startswith("JUMP"):
            self.on_jump_result(edge, landed_pid, wx, wy, verified, now=t)
        elif action in ("CLIMB_UP", "CLIMB_DOWN"):
            if verified:
                self._jumping = False
                self._walk_ctx = None
                rid = getattr(edge, "ladder_id", None)
                if rid is not None:
                    self._rope_fail.pop(int(rid), None)
            else:
                rope = self._rope(getattr(edge, "ladder_id", None))
                self.on_rope_grab_fail(getattr(edge, "ladder_id", None),
                                       takeoff_x=getattr(edge, "trigger_x", None),
                                       rope_x=(float(rope.x) if rope is not None else None),
                                       now=t)
        elif verified:
            self._jumping = False
            self._fall_pending = None

    # ----------------------------------------------------------- main sample
    def on_position(self, wx: float, wy: float, now: Optional[float] = None,
                    dt: Optional[float] = None, vx: float = 0.0, vy: Optional[float] = None,
                    paused: bool = False, frame_ok: bool = True,
                    attacked: bool = False, teleported: bool = False,
                    recovering: bool = False, climbing: Optional[bool] = None,
                    intentional_fall: bool = False) -> dict:
        t = self._clock() if now is None else float(now)
        out = {"sampled": False, "reason": "", "suspended": False}
        # 暂停/恢复过滤
        if paused:
            if not self._paused_prev:
                self._paused_prev = True
                self._reset_transient()
            out["reason"] = "paused"
            return out
        if self._paused_prev:
            self._paused_prev = False
            self._clean_until = max(self._clean_until, t + float(self.cfg.get("resume_guard_s", 0.5)))
        if recovering:
            self._clean_until = max(self._clean_until, t + float(self.cfg.get("resume_guard_s", 0.5)))
            self._reset_transient()
            out["reason"] = "recovering"
            return out
        if attacked:
            self.notify_hit(t)
            out["reason"] = "attacked"
            return out
        if teleported:
            self.notify_teleport(t)
            out["reason"] = "teleported"
            return out
        if self._suspended(t):
            out["suspended"] = True
            out["reason"] = "guard"
            return out
        if not self._active():
            out["reason"] = "disabled"
            return out

        prev = self._last_pos
        if not frame_ok:
            out["reason"] = "frame_not_found"
            self._expand_streak = {}
            return out
        frame_max_dt = float(self.cfg.get("frame_delay_max_s", 0.32))
        if dt is not None and (float(dt) <= 0 or float(dt) > frame_max_dt):
            out["reason"] = "frame_delay"
            self._expand_streak = {}
            return out
        if prev is not None:
            pdt = max(1e-3, t - prev[2]) if dt is None else max(1e-3, float(dt))
            disp = math.hypot(float(wx) - prev[0], float(wy) - prev[1])
            if disp > float(self.cfg.get("jump_disp_max_px", 150.0)):
                self.notify_teleport(t)
                out.update(suspended=True, reason="displacement_jump")
                return out
        self._last_pos = (float(wx), float(wy), t)
        # 计算真实竖向速度（可由调用者提供）
        if vy is None:
            if prev is None:
                vy_calc = 0.0
            else:
                pdt = max(1e-3, t - prev[2]) if dt is None else max(1e-3, float(dt))
                vy_calc = (float(wy) - prev[1]) / pdt
        else:
            vy_calc = float(vy)
        out["vy"] = round(vy_calc, 1)

        is_climb = bool(climbing) if climbing is not None else (self._climb_id is not None)
        is_jump = bool(self._jumping)

        # 攀爬状态由 on_climb_sample 处理；不参与地面拟合
        if is_climb:
            out["reason"] = "climbing"
            return out

        # 意外掉崖检测：正在执行 WALK/align takeoff 且未主动跳/下跳/走落
        if self._walk_ctx is not None and not is_jump and not intentional_fall:
            before = self._walk_ctx
            self._handle_accidental_fall(float(wx), float(wy), vy_calc, t)
            if before is not None and self._walk_ctx is None:
                out["reason"] = "accidental_fall"
                self._last_pos = (float(wx), float(wy), t)
                self.maybe_flush(t)
                return out

        # 跳跃中/主动下落不采地面样本
        if is_jump or intentional_fall:
            out["reason"] = "jump" if is_jump else "intentional_fall"
            return out

        match = self._match_platform(float(wx), float(wy))
        if match is not None:
            node, _dy = match
            sloped = self._is_sloped(node)
            vy_eps = float(self.cfg.get("stable_vy_eps", 35.0))
            if sloped:
                vy_eps += float(self.cfg.get("slope_vy_extra", 260.0))
            if abs(vy_calc) > vy_eps:
                # 可能是刚跳起/下落经过平台，不采稳定样本
                out["reason"] = "vy_unstable"
                return out
        else:
            if abs(vy_calc) > float(self.cfg.get("stable_vy_eps", 35.0)):
                out["reason"] = "vy_unstable"
                return out

        self._ingest_stable(float(wx), float(wy), t)
        out.update(sampled=True, reason="stable")
        self.maybe_flush(t)
        return out

    # ------------------------------------------------------- edge rebuilding
    def _rebuild_edges(self) -> None:
        """边界/绳索变化后重算平台边，保留已校准的边元数据。"""
        if self.graph is None:
            return
        old_meta: dict[tuple, dict] = {}
        for e in self.graph.edges:
            k = self._edge_key(e)
            old_meta[k] = {
                "calibrated_count": int(getattr(e, "calibrated_count", 0) or 0),
                "fail_count": int(getattr(e, "fail_count", 0) or 0),
                "confidence": float(getattr(e, "confidence", 0.0) or 0.0),
                "takeoff_offset": float(getattr(e, "takeoff_offset", 0.0) or 0.0),
                "penalty_weight": float(getattr(e, "penalty_weight", 0.0) or 0.0),
            }
        try:
            from navigation.topology_doc04 import (
                _generate_climb_edges, _generate_down_jump_edges,
                _generate_jump_edges, _generate_walk_drop_edges,
                _generate_same_map_portal_edges,
            )
            self.graph.edges = []
            _generate_climb_edges(self.graph)
            _generate_down_jump_edges(self.graph)
            _generate_jump_edges(self.graph)
            _generate_walk_drop_edges(self.graph)
            _generate_same_map_portal_edges(self.graph)
            for e in self.graph.edges:
                m = old_meta.get(self._edge_key(e))
                if m:
                    e.calibrated_count = m["calibrated_count"]
                    e.fail_count = m["fail_count"]
                    e.confidence = m["confidence"]
                    e.takeoff_offset = m["takeoff_offset"]
                    e.penalty_weight = m["penalty_weight"]
            self.graph.register_edges()
            self._last_change_ts = self._clock()
        except Exception as exc:  # noqa: BLE001
            self._log("重算相邻边失败: %r" % (exc,))

    # -------------------------------------------------------- persistence
    def _mark_dirty(self) -> None:
        self._dirty = True
        self._last_change_ts = self._clock()

    def maybe_flush(self, now: Optional[float] = None, force: bool = False) -> bool:
        if not self._dirty and not force:
            return False
        if not self.topology_path:
            return False
        t = self._clock() if now is None else float(now)
        if not force and (t - self._last_save) < float(self.cfg.get("save_throttle_s", 2.0)):
            return False
        return self.flush(now=t)

    def flush(self, now: Optional[float] = None, force: bool = True) -> bool:
        if not self.topology_path:
            self._dirty = False
            return False
        if not self._dirty:
            return False
        t = self._clock() if now is None else float(now)
        old_payload = None
        if os.path.exists(self.topology_path):
            try:
                with open(self.topology_path, "r", encoding="utf-8-sig") as fh:
                    old_payload = json.load(fh)
            except Exception:  # noqa: BLE001
                old_payload = None
            # 写回前自动备份最近一份
            if self.backup_path:
                try:
                    os.makedirs(os.path.dirname(os.path.abspath(self.backup_path)), exist_ok=True)
                    shutil.copy2(self.topology_path, self.backup_path)
                except Exception as exc:  # noqa: BLE001
                    self._log("备份拓扑失败: %r" % (exc,))
        try:
            sig = None
            merge = True
            tele = "off"
            if isinstance(old_payload, dict):
                sig = old_payload.get("source_signature")
                merge = bool(old_payload.get("merge_short_platforms", True))
                tele = str(old_payload.get("teleport_mode", "off") or "off")
            save_topology_cache(self.graph, self.topology_path, source_signature=sig,
                                merge_short_platforms=merge, teleport_mode=tele)
            self._dirty = False
            self._last_save = t
            return True
        except Exception as exc:  # noqa: BLE001
            self._log("保存校准拓扑失败: %r" % (exc,))
            return False

    def restore_backup(self) -> bool:
        """一键恢复 topology.bak.json，并将当前内存图对象原地替换。"""
        if not self.backup_path or not self.topology_path:
            return False
        if not os.path.exists(self.backup_path):
            self._log("恢复备份失败: 备份不存在 %s" % self.backup_path)
            return False
        try:
            with open(self.backup_path, "r", encoding="utf-8-sig") as fh:
                payload = json.load(fh)
            gdata = payload.get("graph") if isinstance(payload, dict) else None
            if not isinstance(gdata, dict):
                return False
            if int(gdata.get("map_id", -1)) != int(self.graph.map_id):
                self._log("恢复备份失败: 备份地图ID %s 与当前 %s 不一致" % (
                    gdata.get("map_id"), self.graph.map_id))
                return False
            loaded = load_topology_cache(self.backup_path)
            if loaded is None:
                loaded = PlatformGraph.from_cache_dict(gdata)
            shutil.copy2(self.backup_path, self.topology_path)
        except Exception as exc:  # noqa: BLE001
            self._log("恢复备份失败: %r" % (exc,))
            return False
        # 原地替换，保持运行时其他模块持有的 graph 引用有效
        self.graph.map_name = loaded.map_name
        self.graph.vr_bounds = loaded.vr_bounds
        self.graph.minimap_meta = loaded.minimap_meta
        self.graph.portals = loaded.portals
        self.graph.foothold_lines_by_id = loaded.foothold_lines_by_id
        self.graph.nodes = loaded.nodes
        self.graph.ladder_ropes = loaded.ladder_ropes
        self.graph.edges = loaded.edges
        self.graph.register_edges()
        self._samples = {}
        self._seen = {}
        self._last_stable = {}
        self._expand_streak = {}
        self._fall_pending = None
        self.clear_motion_context()
        self._dirty = False
        self._last_save = self._clock()
        self._log("已恢复备份拓扑: %s" % self.backup_path)
        return True

    # ------------------------------------------------------------- status
    def status(self) -> dict:
        nodes = []
        for n in self.graph.nodes:
            if int(getattr(n, "calibrated_count", 0) or 0) > 0 or n.verified_min_x is not None:
                nodes.append({
                    "id": n.id, "x_min": n.x_min, "x_max": n.x_max, "y": n.y,
                    "verified_min_x": n.verified_min_x, "verified_max_x": n.verified_max_x,
                    "calibrated_count": int(getattr(n, "calibrated_count", 0) or 0),
                    "confidence": float(getattr(n, "confidence", 0.0) or 0.0),
                    "fitted": bool(getattr(n, "fitted_lines", None)),
                })
        ropes = []
        for r in self.graph.ladder_ropes:
            if int(getattr(r, "calibrated_count", 0) or 0) > 0 or getattr(r, "verified_x", None) is not None:
                ropes.append({
                    "id": r.id, "x": r.x, "verified_x": getattr(r, "verified_x", None),
                    "verified_top_y": getattr(r, "verified_top_y", None),
                    "verified_bottom_y": getattr(r, "verified_bottom_y", None),
                    "calibrated_count": int(getattr(r, "calibrated_count", 0) or 0),
                    "confidence": float(getattr(r, "confidence", 0.0) or 0.0),
                })
        edges = []
        for e in self.graph.edges:
            if int(getattr(e, "calibrated_count", 0) or 0) > 0 or int(getattr(e, "fail_count", 0) or 0) > 0:
                edges.append({
                    "from_id": e.from_id, "to_id": e.to_id, "action": e.action,
                    "takeoff_x": e.takeoff_x, "takeoff_offset": float(getattr(e, "takeoff_offset", 0.0) or 0.0),
                    "fail_count": int(getattr(e, "fail_count", 0) or 0),
                    "calibrated_count": int(getattr(e, "calibrated_count", 0) or 0),
                    "confidence": float(getattr(e, "confidence", 0.0) or 0.0),
                    "penalty_weight": float(getattr(e, "penalty_weight", 0.0) or 0.0),
                })
        return {
            "map_id": int(getattr(self.graph, "map_id", 0) or 0),
            "auto_enabled": bool(self.auto_enabled),
            "record_mode": bool(self.record_mode),
            "dirty": bool(self._dirty),
            "topology_path": self.topology_path or "",
            "backup_path": self.backup_path or "",
            "backup_available": bool(self.backup_path and os.path.exists(self.backup_path)),
            "last_save": self._last_save,
            "platforms": nodes,
            "ropes": ropes,
            "edges": edges,
            "logs": list(self.diag[-12:]),
        }
