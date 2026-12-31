"""前方检测框与巡逻动作决策（参考 02_动作优化_YOLO前方索敌与赶路跳跃设计）。

纯函数模块，不依赖采集/输入硬件，便于单元测试和叠加层复用：
- compute_front_box: 由角色锚点中心和巡逻方向计算前方检测框（两步公式）
- box_hit: 任意重叠即命中（无中心/比例阈值）
- far_point_reaches_boundary: 用检测框最远点判断是否临近巡逻边界
- decide_action: 按文档优先级输出动作模式
"""
from __future__ import annotations

from dataclasses import dataclass

JUMP_REPRESS_S = 0.03  # 二段跳松键去抖固定 30ms

MODE_PATROL_JUMP_ATTACK = "patrol_jump_attack"
MODE_EARLY_TURN_JUMP_JUMP = "early_turn_jump_jump"
MODE_JUMP_JUMP = "jump_jump"


@dataclass
class FrontBoxConfig:
    x_px: float = 20.0
    y_px: float = 60.0
    w_px: float = 260.0
    h_px: float = 160.0
    monster_lose_ms: float = 250.0
    minimap_px_to_world: float = 16.0
    ref_width: float = 1366.0
    ref_height: float = 768.0

    @classmethod
    def from_dict(cls, d: dict | None) -> "FrontBoxConfig":
        d = d or {}
        return cls(
            x_px=float(d.get("x_px", 20.0)),
            y_px=float(d.get("y_px", 60.0)),
            w_px=float(d.get("w_px", 260.0)),
            h_px=float(d.get("h_px", 160.0)),
            monster_lose_ms=float(d.get("monster_lose_ms", 250.0)),
            minimap_px_to_world=float(d.get("minimap_px_to_world", 16.0)),
            ref_width=float(d.get("ref_width", 1366.0)),
            ref_height=float(d.get("ref_height", 768.0)),
        )


def _box_rect(b, frame_w: float | None = None, frame_h: float | None = None):
    """Return (x1, y1, x2, y2), clipping to frame when dimensions are given."""
    x, y, w, h = [float(v) for v in b[:4]]
    x1, y1, x2, y2 = x, y, x + w, y + h
    if frame_w is not None and frame_h is not None:
        x1 = max(0.0, min(float(frame_w), x1))
        y1 = max(0.0, min(float(frame_h), y1))
        x2 = max(0.0, min(float(frame_w), x2))
        y2 = max(0.0, min(float(frame_h), y2))
    return (min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2))


def compute_front_box(anchor_cx: float, anchor_cy: float, direction: int,
                      cfg: FrontBoxConfig | dict | None = None,
                      frame_w: float | None = None, frame_h: float | None = None,
                      scale_params: bool = False) -> tuple[float, float, float, float]:
    """Two-step front box; returns clipped normalized (left, top, right, bottom).

    direction > 0 => right, direction < 0 => left.
    cfg values are in reference 1366x768 px; when scale_params=True they are
    scaled to frame_w/frame_h (for native capture frames), otherwise used as-is.
    """
    c = cfg if isinstance(cfg, FrontBoxConfig) else FrontBoxConfig.from_dict(cfg)
    sx = sy = 1.0
    if scale_params and frame_w and frame_h:
        sx = float(frame_w) / max(1.0, c.ref_width)
        sy = float(frame_h) / max(1.0, c.ref_height)
    X = c.x_px * sx
    Y = c.y_px * sy
    W = c.w_px * sx
    H = c.h_px * sy
    d = 1.0 if direction >= 0 else -1.0
    # Step 1: front-x / height-y -> start point
    x1 = float(anchor_cx) + d * X
    y1 = float(anchor_cy) - Y
    # Step 2: width / height -> end point
    x2 = x1 + d * W
    y2 = y1 + H
    left, right = (x1, x2) if x1 <= x2 else (x2, x1)
    fw = float(frame_w) if frame_w is not None else max(c.ref_width, right)
    fh = float(frame_h) if frame_h is not None else max(c.ref_height, y2)
    return (max(0.0, left), max(0.0, y1), min(fw, right), min(fh, y2))


def box_hit(a, b) -> bool:
    """Any-overlap hit test on (x1, y1, x2, y2) boxes."""
    ax1, ay1, ax2, ay2 = [float(v) for v in a]
    bx1, by1, bx2, by2 = [float(v) for v in b]
    ax1, ax2 = min(ax1, ax2), max(ax1, ax2)
    ay1, ay2 = min(ay1, ay2), max(ay1, ay2)
    bx1, bx2 = min(bx1, bx2), max(bx1, bx2)
    by1, by2 = min(by1, by2), max(by1, by2)
    return min(ax2, bx2) > max(ax1, bx1) and min(ay2, by2) > max(ay1, by1)


def monster_in_front(monster_boxes: list, front_box) -> bool:
    for b in monster_boxes or []:
        if box_hit(front_box, b):
            return True
    return False


def far_point_world_x(player_x: float, direction: int, x_px: float, w_px: float,
                      scale_px: float = 1.0, px_to_world: float | None = None) -> float:
    dist = (float(x_px) + float(w_px)) * float(scale_px)
    if px_to_world and px_to_world > 0:
        dist = dist / float(px_to_world)
    return float(player_x) + (1.0 if direction >= 0 else -1.0) * dist


def far_point_reaches_boundary(player_x: float, direction: int,
                               x_px: float, w_px: float,
                               patrol_x1: float, patrol_x2: float,
                               scale_px: float = 1.0,
                               px_to_world: float | None = None) -> bool:
    far_x = far_point_world_x(player_x, direction, x_px, w_px, scale_px, px_to_world)
    return reaches_boundary(far_x, direction, patrol_x1, patrol_x2)


def reaches_boundary(far_x: float, direction: int,
                     patrol_x1: float, patrol_x2: float) -> bool:
    if direction >= 0:
        return far_x >= patrol_x2
    return far_x <= patrol_x1


def decide_action(*, perception_ok: bool, strict_boundary_turn: bool = False,
                  front_has_monster: bool = False,
                  monster_lose_active: bool = False,
                  far_reaches: bool = False) -> str:
    """Decision priority per doc §7.2."""
    if not perception_ok:
        return MODE_PATROL_JUMP_ATTACK
    # strict boundary turn still uses original attack behavior this cycle
    if strict_boundary_turn:
        return MODE_PATROL_JUMP_ATTACK
    if front_has_monster or monster_lose_active:
        return MODE_PATROL_JUMP_ATTACK
    if far_reaches:
        return MODE_EARLY_TURN_JUMP_JUMP
    return MODE_JUMP_JUMP
