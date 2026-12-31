"""Combat engine: sweep / auto-combat / facing / cast lock / jump-chase with budgets."""
from __future__ import annotations

import random

from combat.attack_skills import (
    AttackSkill, select_skill, skills_from_config, find_best_aoe_stand_x,
)


class CombatEngine:
    """Non-blocking combat FSM driven by tick(now, px, py, objects)."""

    def __init__(self, actions, combat_cfg: dict, rng: random.Random | None = None):
        cfg = combat_cfg or {}
        self.actions = actions
        self.rng = rng if rng is not None else random.Random()
        self.skills: list[AttackSkill] = skills_from_config(cfg)
        self.random_ms = float(cfg.get("random_ms", 0) or 0)
        self.auto_combat = bool(cfg.get("auto_combat", True))
        self.attack_hold_grace_s = float(cfg.get("attack_hold_grace_ms", 100)) / 1000.0
        self.teleport_settle_s = float(cfg.get("teleport_settle_s", 0.39))
        self.chase_lock_ttl_s = float(cfg.get("chase_lock_ttl_sec", 1.2))
        self.chase_budget_s = float(cfg.get("chase_budget_sec", 1.5))
        self.chase_abort_cooldown_s = float(cfg.get("chase_abort_cooldown_sec", 0.8))
        self.sweeps = int(cfg.get("sweeps", 0))
        self.platform_ids = set(cfg.get("platform_ids") or [])
        # Smooth continuous walking chase (replaces jump-hopping on same-level targets).
        self.walk_chase = bool(cfg.get("walk_chase", True))
        self.chase_jump_other_level = bool(cfg.get("chase_jump_other_level", False))
        self.walk_y_tol = float(cfg.get("walk_y_tol_px", 60.0))
        self.walk_min_hold_s = float(cfg.get("walk_min_hold_s", 0.18))
        self.walk_budget_s = float(cfg.get("walk_budget_sec", 3.5))
        self.facing_hold_s = float(cfg.get("facing_hold_sec", 0.32))

        self.facing = 1
        self._attack_held_key: str | None = None
        self._last_target_seen = -1e9
        self._cast_until = 0.0
        self._cast_count = 0
        self._support_next = 0.0
        self._support_next_by_name: dict[str, float] = {}
        self.stationary = False
        self._current_bounds: tuple[float, float] | None = None
        self._tick_px = 0.0
        self._face_tap_until = 0.0
        self._facing_hold_until = 0.0
        self._chase_target_id: int | None = None
        self._chase_start = 0.0
        self._chase_until = 0.0
        self._cooldown_until = 0.0
        self._sweep_dir = 1
        self._sweeps_left = self.sweeps
        self._sweep_done = self.sweeps <= 0
        self._walk_dir: str | None = None
        self._walk_commit_until = 0.0
        self._walk_target_id: int | None = None
        self._walk_start = 0.0
        self._walk_cooldown_until = 0.0
        self.last_skill_name = ""

    # ---- cleanup ----
    def _release_attack(self) -> None:
        if self._attack_held_key is not None:
            try:
                self.actions.key_up(self._attack_held_key, bypass=True)
            except Exception:  # noqa: BLE001
                pass
            self._attack_held_key = None

    def _stop_sweep_walk(self) -> None:
        """Stop any held horizontal movement key (sweep or smooth walk chase)."""
        if self._walk_dir is not None:
            try:
                self.actions.move_dir(None, bypass=True)
            except Exception:  # noqa: BLE001
                pass
            self._walk_dir = None
        self._walk_commit_until = 0.0

    def _hold_walk(self, direction: str, now: float) -> None:
        """Hold a direction continuously; idempotent while already held."""
        if self._walk_dir == direction:
            return
        self._release_attack()
        self.actions.move_dir(direction)
        self._walk_dir = direction
        self._walk_commit_until = now + self.walk_min_hold_s

    def reset_transient_on_resume(self, now: float) -> None:
        self._release_attack()
        self._stop_sweep_walk()
        self._cast_until = 0.0
        self._support_next = 0.0
        self._support_next_by_name.clear()
        self._face_tap_until = 0.0
        self._facing_hold_until = 0.0
        self._chase_target_id = None
        self._chase_until = 0.0
        self._cooldown_until = 0.0
        self._walk_target_id = None
        self._walk_start = 0.0
        self._walk_cooldown_until = 0.0

    # blueprint alias
    def reset_transient_state_on_resume(self, now: float) -> None:
        self.reset_transient_on_resume(now)

    # ---- timing jitter ----
    def _jitter_ms(self, skill: AttackSkill) -> float:
        j = skill.jitter_ms if skill.jitter_ms > 0 else self.random_ms
        return max(0.0, float(j or 0.0))

    def _jittered_s(self, base_ms: float, skill: AttackSkill) -> float:
        """base_ms with automatic +/- random jitter; never negative."""
        j = self._jitter_ms(skill)
        delta = self.rng.uniform(-j, j) if j > 0 else 0.0
        return max(0.0, float(base_ms) + delta) / 1000.0

    def _support_skill(self) -> AttackSkill | None:
        for sk in self.skills:
            if sk.is_support and sk.interval_s > 0:
                return sk
        return None

    def _support_skills(self) -> list[AttackSkill]:
        return [sk for sk in self.skills if sk.is_support and sk.interval_s > 0]

    # ---- support / auxiliary skill ----
    def _try_support(self, now: float) -> dict | None:
        sups = self._support_skills()
        if not sups or now < self._cast_until:
            return None
        for sup in sups:
            next_t = self._support_next_by_name.get(sup.name)
            if next_t is None:
                # 兼容旧单辅助技能的 _support_next；多辅助各自独立计时
                next_t = self._support_next if len(sups) == 1 else 0.0
            if now < next_t:
                continue
            key = self.actions.keys.get(sup.key, sup.key)
            self._release_attack()
            self._stop_sweep_walk()
            self.actions.tap_key(key, self._jittered_s(sup.tap_ms, sup))
            self._cast_until = now + self._jittered_s(sup.cast_lock_ms, sup)
            j = self._jitter_ms(sup) / 1000.0
            interval = sup.interval_s + (self.rng.uniform(-j, j) if j > 0 else 0.0)
            next_time = now + max(0.5, interval)
            self._support_next = next_time
            self._support_next_by_name[sup.name] = next_time
            self._cast_count += 1
            self.last_skill_name = sup.name
            return {"mode": "combat", "target_id": None, "skill": sup.name,
                    "lockout": False, "cast": True, "support": True}
        return None

    # ---- AOE stand planning (1D sweep-line) ----
    def best_aoe_stand_x(self, px: float, py: float, objects: list,
                         platform_bounds: tuple[float, float] | None,
                         facing: int | None = None) -> float | None:
        """当前平台一次性命中最多怪物的群攻站位 X（1D sweep-line）。"""
        if platform_bounds is None:
            return None
        aoe = None
        for sk in self.skills:
            if sk.is_support:
                continue
            if aoe is None or (sk.min_targets > 1 and sk.priority >= aoe.priority):
                aoe = sk
        if aoe is None:
            return None
        monsters = [(float(o.cx), float(o.cy)) for o in (objects or [])]
        return find_best_aoe_stand_x(aoe, monsters, platform_bounds,
                                     facing=self.facing if facing is None else int(facing),
                                     player_x=float(px), player_y=float(py))

    # ---- sweeps ----
    def _sweep(self, now: float, px: float, bounds: tuple[float, float]) -> dict:
        x1, x2 = float(bounds[0]), float(bounds[1])
        reached = (self._sweep_dir > 0 and px >= x2 - 6.0) or (self._sweep_dir < 0 and px <= x1 + 6.0)
        if reached:
            self._sweeps_left -= 1
            if self._sweeps_left <= 0:
                self._stop_sweep_walk()
                self._sweep_done = True
                return {"mode": "idle", "done_sweeping": True}
            self._sweep_dir *= -1
            direction = "right" if self._sweep_dir > 0 else "left"
            # switch direction in the same tick: no release/re-press gap (smooth turn)
            self._hold_walk(direction, now)
            self._facing_hold_until = now + self.facing_hold_s
            return {"mode": "sweep", "dir": self._sweep_dir, "turning": True}
        direction = "right" if self._sweep_dir > 0 else "left"
        self._hold_walk(direction, now)
        return {"mode": "sweep", "dir": self._sweep_dir}

    # ---- chase ----
    def _chase(self, now: float, target, dx: float) -> dict:
        if now < self._cooldown_until:
            return {"mode": "chase_cooldown", "target_id": target.id}
        if now < self._chase_until:
            return {"mode": "chase", "target_id": target.id, "lockout": True}
        if self._chase_target_id != target.id:
            self._chase_target_id = target.id
            self._chase_start = now
        if now - self._chase_start > self.chase_budget_s:
            self._chase_target_id = None
            self._cooldown_until = now + self.chase_abort_cooldown_s
            return {"mode": "chase_abort", "target_id": target.id}
        direction = "right" if dx >= 0 else "left"
        self.facing = 1 if dx >= 0 else -1
        self._stop_sweep_walk()
        self.actions.jump(direction)
        self._chase_until = now + self.teleport_settle_s
        return {"mode": "chase", "target_id": target.id, "jumped": True}

    def _walk_blocked_at_edge(self, direction: str, cliff_margin: float = 12.0) -> bool:
        if not self._current_bounds:
            return False
        lo, hi = float(self._current_bounds[0]), float(self._current_bounds[1])
        if direction == "right":
            return self._tick_px >= hi - cliff_margin
        return self._tick_px <= lo + cliff_margin

    def _walk_chase(self, now: float, target, dx: float) -> dict:
        """Smoothly hold a direction toward a same-level target; no repeated jump pulses."""
        if now < self._walk_cooldown_until:
            return {"mode": "walk_cooldown", "target_id": target.id}
        direction = "right" if dx >= 0 else "left"
        if self._walk_blocked_at_edge(direction):
            self._stop_sweep_walk()
            self._walk_target_id = None
            return {"mode": "idle", "target_id": target.id, "skill": None,
                    "lockout": False, "edge_blocked": True}
        if self._walk_dir and self._walk_dir != direction and now < self._walk_commit_until:
            direction = self._walk_dir
        if self._walk_target_id != target.id:
            self._walk_target_id = target.id
            self._walk_start = now
        if now - self._walk_start > self.walk_budget_s:
            self._stop_sweep_walk()
            self._walk_target_id = None
            self._walk_start = 0.0
            self._walk_cooldown_until = now + self.chase_abort_cooldown_s
            return {"mode": "walk_abort", "target_id": target.id}
        if self._walk_dir != direction:
            self._hold_walk(direction, now)
            self._facing_hold_until = now + self.facing_hold_s
        self.facing = 1 if direction == "right" else -1
        return {"mode": "walk", "target_id": target.id, "dir": direction, "walking": True}

    # ---- main tick ----
    def tick(self, now: float, px: float, py: float, objects, facing: int | None = None,
             platform_bounds: tuple[float, float] | None = None) -> dict:
        if self.actions.override_active or getattr(self.actions, "human_paused", False):
            self._release_attack()
            self._stop_sweep_walk()
            return {"mode": "paused", "target_id": None, "skill": None, "lockout": False}
        self._current_bounds = ((float(platform_bounds[0]), float(platform_bounds[1]))
                                if platform_bounds is not None else None)
        self._tick_px = float(px)
        if facing is not None and now >= self._facing_hold_until and self._walk_dir is None:
            self.facing = 1 if facing >= 0 else -1
        if not self.auto_combat:
            self._release_attack()
            self._stop_sweep_walk()
            self._walk_target_id = None
            return {"mode": "idle", "target_id": None, "skill": None, "lockout": False}

        # support/buff skill first (periodic, independent of targets)
        sup = self._try_support(now)
        if sup is not None:
            return sup

        objs = list(objects or [])
        gaps_all = [(o.cx - px, o.cy - py, o) for o in objs]
        gaps_all.sort(key=lambda t: abs(t[0]) + abs(t[1]))
        if not gaps_all:
            # keep basic attack held briefly after target vanishes (grace), then release
            if self._attack_held_key is not None and (now - self._last_target_seen) <= self.attack_hold_grace_s:
                return {"mode": "combat", "target_id": None, "skill": self.last_skill_name,
                        "lockout": False, "grace": True}
            self._release_attack()
            self._walk_target_id = None
            if now - self._last_target_seen > self.chase_lock_ttl_s:
                self._chase_target_id = None
                self._chase_start = 0.0
            if self.sweeps > 0 and not self._sweep_done and platform_bounds is not None:
                return self._sweep(now, px, platform_bounds)
            self._stop_sweep_walk()
            return {"mode": "idle", "target_id": None, "skill": None, "lockout": False,
                    "done_sweeping": self._sweep_done}

        self._last_target_seen = now
        dx, dy, target = gaps_all[0]
        gaps = [(gx, gy) for gx, gy, _ in gaps_all]

        # facing alignment first: turn toward main target if facing away
        facing_away = (dx > 1.0 and self.facing < 0) or (dx < -1.0 and self.facing > 0)
        if facing_away and abs(dx) > 4.0:
            self._release_attack()
            if self.stationary:
                self.facing = 1 if dx > 0 else -1
                self._facing_hold_until = now + self.facing_hold_s
                self._walk_target_id = None
                return {"mode": "combat", "target_id": target.id, "skill": None, "lockout": False,
                        "turning": True}
            # Far same-level target behind us: hold the direction and let walking turn the sprite.
            if self.walk_chase and select_skill(self.skills, gaps, self.facing) is None:
                for gx, gy, o in gaps_all:
                    if abs(gy) <= self.walk_y_tol and abs(gx) > 4.0:
                        return self._walk_chase(now, o, gx)
                if not self.chase_jump_other_level:
                    self._stop_sweep_walk()
                    self._walk_target_id = None
                    return {"mode": "idle", "target_id": target.id, "skill": None,
                            "lockout": False, "no_reachable_target": True}
            self._stop_sweep_walk()
            if now >= self._face_tap_until:
                key = self.actions.keys["right"] if dx > 0 else self.actions.keys["left"]
                self.actions.tap_key(key, 0.06)
                self.facing = 1 if dx > 0 else -1
                self._face_tap_until = now + 0.12
                self._facing_hold_until = now + self.facing_hold_s
            self._walk_target_id = None
            return {"mode": "combat", "target_id": target.id, "skill": None, "lockout": False,
                    "turning": True}

        skill = select_skill(self.skills, gaps, self.facing)
        if skill is None:
            self._release_attack()
            if self.walk_chase:
                walk_cand = None
                for gx, gy, o in gaps_all:
                    if abs(gy) <= self.walk_y_tol and abs(gx) > 4.0:
                        walk_cand = (gx, gy, o)
                        break
                if walk_cand is not None:
                    return self._walk_chase(now, walk_cand[2], walk_cand[0])
                if not self.chase_jump_other_level:
                    self._stop_sweep_walk()
                    self._walk_target_id = None
                    return {"mode": "idle", "target_id": target.id, "skill": None,
                            "lockout": False, "no_reachable_target": True}
            self._walk_target_id = None
            return self._chase(now, target, dx)

        # A skill can hit now -> stop walking and attack cleanly.
        self._stop_sweep_walk()
        self._walk_target_id = None
        self._walk_start = 0.0

        if now < self._cast_until:
            return {"mode": "combat", "target_id": target.id, "skill": skill.name,
                    "lockout": True}

        key = self.actions.keys.get(skill.key, skill.key)
        if skill.is_hold:
            if self._attack_held_key != key:
                self._release_attack()
                self.actions.key_down(key)
                self._attack_held_key = key
            self.last_skill_name = skill.name
            return {"mode": "combat", "target_id": target.id, "skill": skill.name,
                    "lockout": False}
        # cast a skill: stop basic hold, tap skill key, enter cast lock (with random jitter)
        self._release_attack()
        self.actions.tap_key(key, self._jittered_s(skill.tap_ms, skill))
        self._cast_until = now + self._jittered_s(skill.cast_lock_ms, skill)
        self._cast_count += 1
        self.last_skill_name = skill.name
        return {"mode": "combat", "target_id": target.id, "skill": skill.name,
                "lockout": False, "cast": True}
