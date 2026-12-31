"""Attack/skill definitions from config and deterministic skill selection."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class AttackSkill:
    name: str = "basic"
    key: str = "attack"           # logical key name in actions.keys or a raw hid key
    kind: str = "single"          # single / aoe / support
    reach_x: float = 95.0
    behind_x: float = 65.0
    reach_y_up: float = 40.0
    reach_y_down: float = 70.0
    cast_lock_ms: int = 380
    min_targets: int = 1
    priority: int = 0
    is_hold: bool = False         # basic attack holds the key, skills tap/cast
    jitter_ms: float = 0.0        # random +/- ms applied to cast lock / tap duration
    tap_ms: int = 50              # key tap duration for non-hold skills
    is_support: bool = False      # support/buff skill (not target-selected, cast on interval)
    interval_s: float = 0.0       # support recast interval seconds

    def can_hit(self, dx: float, dy: float, facing: int, facing_sign_ok: bool = True) -> bool:
        """Whether a target at (dx, dy) relative to player is inside this skill's hit box."""
        if dy > self.reach_y_down or dy < -self.reach_y_up:
            return False
        if facing >= 0:
            if dx >= 0:
                return dx <= self.reach_x
            return -dx <= self.behind_x
        if dx <= 0:
            return -dx <= self.reach_x
        return dx <= self.behind_x

    def hit_count(self, gaps: list[tuple[float, float]], facing: int) -> int:
        return sum(1 for dx, dy in gaps if self.can_hit(dx, dy, facing))


def skill_kind(sk: AttackSkill) -> str:
    k = str(getattr(sk, "kind", "") or "").strip().lower()
    if k in ("single", "aoe", "support"):
        return k
    if getattr(sk, "is_support", False):
        return "support"
    return "single" if getattr(sk, "is_hold", False) else "aoe"


def skill_from_dict(d: dict, default_kind: str = "single") -> AttackSkill:
    d = d or {}
    raw_kind = str(d.get("kind") or "").strip().lower()
    if raw_kind not in ("single", "aoe", "support"):
        if d.get("is_support"):
            raw_kind = "support"
        elif d.get("is_hold"):
            raw_kind = "single"
        else:
            raw_kind = default_kind
    kind = raw_kind
    if kind == "support":
        return AttackSkill(
            name=str(d.get("name", "support_1")), key=str(d.get("key", "skill_3")),
            kind="support", reach_x=0.0, behind_x=0.0, reach_y_up=0.0, reach_y_down=0.0,
            cast_lock_ms=int(d.get("cast_lock_ms", 300)),
            min_targets=0, priority=int(d.get("priority", 100)), is_hold=False,
            jitter_ms=float(d.get("jitter_ms", 0.0) or 0.0),
            tap_ms=int(d.get("tap_ms", 50)),
            is_support=True, interval_s=float(d.get("interval_s", 60) or 60))
    if kind == "aoe":
        return AttackSkill(
            name=str(d.get("name", "aoe_1")), key=str(d.get("key", "skill_2")),
            kind="aoe",
            reach_x=float(d.get("reach_x", 170)), behind_x=float(d.get("behind_x", 60)),
            reach_y_up=float(d.get("reach_y_up", 50)), reach_y_down=float(d.get("reach_y_down", 90)),
            cast_lock_ms=int(d.get("cast_lock_ms", 560)),
            min_targets=max(2, int(d.get("min_targets", 2) or 2)),
            priority=int(d.get("priority", 10)), is_hold=False,
            jitter_ms=float(d.get("jitter_ms", 0.0) or 0.0),
            tap_ms=int(d.get("tap_ms", 50)), is_support=False, interval_s=0.0)
    return AttackSkill(
        name=str(d.get("name", "basic")), key=str(d.get("key", "attack")),
        kind="single",
        reach_x=float(d.get("reach_x", 95)), behind_x=float(d.get("behind_x", 65)),
        reach_y_up=float(d.get("reach_y_up", 40)), reach_y_down=float(d.get("reach_y_down", 70)),
        cast_lock_ms=int(d.get("cast_lock_ms", 380)),
        min_targets=1, priority=int(d.get("priority", 0)), is_hold=True,
        jitter_ms=float(d.get("jitter_ms", 0.0) or 0.0),
        tap_ms=int(d.get("tap_ms", 50)), is_support=False, interval_s=0.0)


def skill_to_config(sk: AttackSkill) -> dict:
    kind = skill_kind(sk)
    out = {
        "name": sk.name, "key": sk.key, "kind": kind,
        "cast_lock_ms": int(sk.cast_lock_ms), "jitter_ms": float(sk.jitter_ms),
        "tap_ms": int(getattr(sk, "tap_ms", 50) or 50),
        "priority": int(getattr(sk, "priority", 0) or 0),
    }
    if kind == "support":
        out["interval_s"] = float(getattr(sk, "interval_s", 60.0) or 60.0)
    else:
        out.update({
            "reach_x": float(sk.reach_x), "behind_x": float(sk.behind_x),
            "reach_y_up": float(sk.reach_y_up), "reach_y_down": float(sk.reach_y_down),
            "min_targets": int(getattr(sk, "min_targets", 1) or 1),
        })
    return out


def skills_from_config(combat_cfg: dict) -> list[AttackSkill]:
    """Build unified skill list: supports legacy skill/aoe/support or new combat.skills list."""
    default_jitter = float(combat_cfg.get("random_ms", 0) or 0)
    lst = combat_cfg.get("skills")
    if isinstance(lst, list) and lst:
        out: list[AttackSkill] = []
        for i, d in enumerate(lst):
            if not isinstance(d, dict):
                continue
            sk = skill_from_dict(d)
            if sk.jitter_ms <= 0 and default_jitter > 0:
                sk.jitter_ms = default_jitter
            out.append(sk)
        if out:
            return out
    out = []
    basic = combat_cfg.get("skill") or {}
    out.append(AttackSkill(
        name=str(basic.get("name", "basic")), key=str(basic.get("key", "attack")),
        kind="single",
        reach_x=float(basic.get("reach_x", 95)), behind_x=float(basic.get("behind_x", 65)),
        reach_y_up=float(basic.get("reach_y_up", 40)), reach_y_down=float(basic.get("reach_y_down", 70)),
        cast_lock_ms=int(basic.get("cast_lock_ms", combat_cfg.get("cast_lock_ms", 380))),
        min_targets=1, priority=-1, is_hold=True,
        jitter_ms=float(basic.get("jitter_ms", default_jitter)),
        tap_ms=int(basic.get("tap_ms", 50))))
    aoe = combat_cfg.get("aoe")
    if isinstance(aoe, dict):
        out.append(AttackSkill(
            name=str(aoe.get("name", "aoe_1")), key=str(aoe.get("key", "skill_2")),
            kind="aoe",
            reach_x=float(aoe.get("reach_x", 170)), behind_x=float(aoe.get("behind_x", 60)),
            reach_y_up=float(aoe.get("reach_y_up", 50)), reach_y_down=float(aoe.get("reach_y_down", 90)),
            cast_lock_ms=int(aoe.get("cast_lock_ms", 560)),
            min_targets=int(aoe.get("min_targets", 2)),
            priority=int(aoe.get("priority", 10)), is_hold=False,
            jitter_ms=float(aoe.get("jitter_ms", default_jitter)),
            tap_ms=int(aoe.get("tap_ms", 50))))
    support = combat_cfg.get("support")
    if isinstance(support, dict):
        out.append(AttackSkill(
            name=str(support.get("name", "support_1")), key=str(support.get("key", "skill_3")),
            kind="support",
            reach_x=0.0, behind_x=0.0, reach_y_up=0.0, reach_y_down=0.0,
            cast_lock_ms=int(support.get("cast_lock_ms", 300)),
            min_targets=0, priority=100, is_hold=False,
            jitter_ms=float(support.get("jitter_ms", default_jitter)),
            tap_ms=int(support.get("tap_ms", 50)),
            is_support=True, interval_s=float(support.get("interval_s", 60))))
    return out


def _monster_xy(m, px: float | None = None, py: float | None = None) -> tuple[float, float] | None:
    if isinstance(m, dict):
        if "x" in m:
            return float(m["x"]), float(m.get("y", m.get("feet_y", 0.0)))
        if "cx" in m:
            return float(m["cx"]), float(m.get("cy", 0.0))
        return None
    if isinstance(m, (tuple, list)) and len(m) >= 2:
        if px is not None and py is not None:
            return float(m[0]), float(m[1])  # already relative (dx, dy)
        return float(m[0]), float(m[1])
    cx = getattr(m, "cx", getattr(m, "x", None))
    cy = getattr(m, "cy", getattr(m, "y", None))
    if cx is None or cy is None:
        return None
    return float(cx), float(cy)


def find_best_aoe_stand(
    skill: AttackSkill, monsters: list, platform_bounds: tuple[float, float],
    facing: int = 1, player_x: float | None = None, player_y: float | None = None,
    cliff_margin: float = 10.0, relative: bool | None = None,
) -> dict:
    """1D sweep-line best AoE stand X on current platform.

    monsters may be absolute (x, y) / dict{x,y} / obj(cx,cy), or relative (dx,dy)
    when relative=True (then player_x values are relative dx offsets).
    Returns {x, hits, count, intervals, stand_x_abs}.
    """
    x1, x2 = float(platform_bounds[0]), float(platform_bounds[1])
    if x1 > x2:
        x1, x2 = x2, x1
    lo = x1 + max(0.0, float(cliff_margin))
    hi = x2 - max(0.0, float(cliff_margin))
    if hi < lo:
        lo = hi = (x1 + x2) / 2.0
    rel_mode = bool(relative) if relative is not None else False
    intervals: list[tuple[float, float]] = []
    for m in monsters or []:
        xy = _monster_xy(m, px=player_x, py=player_y)
        if xy is None:
            continue
        mx, my = xy
        if not rel_mode and player_y is not None:
            dy = float(my) - float(player_y)
            if dy > skill.reach_y_down or dy < -skill.reach_y_up:
                continue
        if facing >= 0:
            il, ir = mx - skill.reach_x, mx + skill.behind_x
        else:
            il, ir = mx - skill.behind_x, mx + skill.reach_x
        il = max(il, lo)
        ir = min(ir, hi)
        if ir >= il:
            intervals.append((il, ir))
    if not intervals:
        return {"x": None, "hits": 0, "count": 0, "intervals": [], "stand_x_abs": None}
    # sweep-line: starts before ends at the same coordinate (closed intervals)
    events: list[tuple[float, int]] = []
    starts: dict[float, int] = {}
    for il, ir in intervals:
        events.append((il, 1))
        events.append((ir, -1))
        starts[il] = starts.get(il, 0) + 1
    events.sort(key=lambda e: (e[0], -e[1]))
    cur = 0
    best_count = 0
    best_xs: list[float] = []
    for x, delta in events:
        cur += delta
        if delta == 1 and cur > best_count:
            best_count = cur
            best_xs = [x]
        elif delta == 1 and cur == best_count:
            best_xs.append(x)
    if not best_xs:
        return {"x": None, "hits": 0, "count": 0, "intervals": intervals, "stand_x_abs": None}
    if player_x is not None:
        # 距离当前位置最近的最佳点，避免无意义横移
        best_x = min(best_xs, key=lambda v: (abs(v - float(player_x)), v))
    else:
        best_x = best_xs[0] + (best_xs[-1] - best_xs[0]) / 2.0
    hits = sum(1 for il, ir in intervals if il <= best_x <= ir)
    return {"x": float(best_x), "hits": int(hits), "count": int(best_count),
            "intervals": intervals, "stand_x_abs": float(best_x) if not rel_mode else None}


def find_best_aoe_stand_x(skill: AttackSkill, monsters: list,
                          platform_bounds: tuple[float, float],
                          facing: int = 1, player_x: float | None = None,
                          player_y: float | None = None,
                          cliff_margin: float = 10.0,
                          relative: bool | None = None) -> float | None:
    """Return best stand X (float px) for AoE on current platform, or None."""
    return find_best_aoe_stand(skill, monsters, platform_bounds, facing=facing,
                               player_x=player_x, player_y=player_y,
                               cliff_margin=cliff_margin, relative=relative)["x"]


def select_skill(skills: list[AttackSkill], gaps: list[tuple[float, float]],
                 facing: int) -> AttackSkill | None:
    """Choose the highest-priority attack skill that can hit enough targets; ties -> shorter lock."""
    best: tuple[tuple[int, int, int], AttackSkill] | None = None
    for sk in skills:
        if sk.is_support:
            continue
        if sk.hit_count(gaps, facing) < max(1, sk.min_targets):
            continue
        score = (sk.priority, sk.hit_count(gaps, facing), -sk.cast_lock_ms)
        if best is None or score > best[0]:
            best = (score, sk)
    return best[1] if best else None
