"""Character facing direction detector (doc 02 multi-modal engine).

Channels (priority order): attack lock > hardware arrow keys > visual templates > motion dx.
`update(dx)` keeps the legacy motion-only hysteresis API.
"""
from __future__ import annotations

import time

FACING_FEATURE_VISIBLE_SCORE = 0.60
FACING_SWITCH_MIN_SCORE = 0.60
FACING_SWITCH_MIN_MARGIN = 0.025
FACING_SWITCH_IMMEDIATE_SCORE = 0.75
FACING_SWITCH_IMMEDIATE_MARGIN = 0.10


def read_arrow_keys():
    """Return (left_down, right_down) using Win32 GetAsyncKeyState; safe no-op elsewhere."""
    try:
        import ctypes
        user32 = ctypes.windll.user32  # type: ignore[attr-defined]
        left = bool(user32.GetAsyncKeyState(0x25) & 0x8000)
        right = bool(user32.GetAsyncKeyState(0x27) & 0x8000)
        return left, right
    except Exception:  # noqa: BLE001
        return False, False


class FacingTemplateMatcher:
    """Grayscale left/right template scorer using TM_CCOEFF_NORMED."""

    def __init__(self, left_gray, right_gray):
        self.left = left_gray
        self.right = right_gray

    @classmethod
    def from_paths(cls, left_path: str, right_path: str):
        import cv2

        left = cv2.imread(str(left_path), cv2.IMREAD_GRAYSCALE)
        right = cv2.imread(str(right_path), cv2.IMREAD_GRAYSCALE)
        if left is None or right is None:
            raise ValueError("无法读取朝向模板: %s / %s" % (left_path, right_path))
        return cls(left, right)

    def scores(self, frame):
        import cv2

        if frame is None:
            return 0.0, 0.0
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if getattr(frame, "ndim", 2) == 3 else frame

        def _best(tpl):
            if tpl is None or gray.shape[0] < tpl.shape[0] or gray.shape[1] < tpl.shape[1]:
                return 0.0
            res = cv2.matchTemplate(gray, tpl, cv2.TM_CCOEFF_NORMED)
            return float(res.max()) if res.size else 0.0

        return _best(self.left), _best(self.right)


class FacingDetector:
    """+1 = facing right, -1 = facing left."""

    def __init__(self, hysteresis: int = 2, min_abs_dx: float = 2.0,
                 switch_min_score: float = FACING_SWITCH_MIN_SCORE,
                 switch_min_margin: float = FACING_SWITCH_MIN_MARGIN,
                 immediate_score: float = FACING_SWITCH_IMMEDIATE_SCORE,
                 immediate_margin: float = FACING_SWITCH_IMMEDIATE_MARGIN,
                 lock_default_s: float = 0.45):
        self.hysteresis = max(1, int(hysteresis))
        self.min_abs_dx = float(min_abs_dx)
        self.switch_min_score = float(switch_min_score)
        self.switch_min_margin = float(switch_min_margin)
        self.immediate_score = float(immediate_score)
        self.immediate_margin = float(immediate_margin)
        self.lock_default_s = max(0.0, float(lock_default_s))
        self.facing = 1
        self.confidence = 1.0
        self.source = "init"
        self.facing_lock_until = 0.0
        self.is_facing_locked = False
        self.key_provider = None
        self._cand = 0
        self._count = 0
        self._updates = 0

    @property
    def facing_name(self) -> str:
        return "right" if self.facing >= 0 else "left"

    def result(self) -> dict:
        return {
            "facing": int(self.facing),
            "facing_name": self.facing_name,
            "confidence": round(float(self.confidence), 4),
            "locked": bool(self.is_facing_locked),
            "source": self.source,
        }

    def reset(self, facing: int = 1) -> None:
        self.facing = 1 if facing >= 0 else -1
        self.confidence = 1.0
        self.source = "reset"
        self.facing_lock_until = 0.0
        self.is_facing_locked = False
        self._cand = 0
        self._count = 0

    def _is_locked(self, now: float) -> bool:
        self.is_facing_locked = now < self.facing_lock_until
        if not self.is_facing_locked and self.source == "attack_lock":
            self.source = "hold"
        return self.is_facing_locked

    def lock_facing_during_attack(self, facing=None, duration_sec: float | None = None,
                                  now: float | None = None) -> int:
        now = time.perf_counter() if now is None else float(now)
        dur = self.lock_default_s if duration_sec is None else max(0.0, float(duration_sec))
        if facing in ("left", "right"):
            self.facing = 1 if facing == "right" else -1
        elif facing in (1, -1):
            self.facing = int(facing)
        self._cand = 0
        self._count = 0
        self.facing_lock_until = max(self.facing_lock_until, now + dur)
        self.is_facing_locked = True
        self.source = "attack_lock"
        return self.facing

    def update(self, dx: float, now: float | None = None) -> int:
        """Motion channel: feed per-frame horizontal displacement dx (positive = moved right)."""
        now = time.perf_counter() if now is None else float(now)
        self._updates += 1
        if self._is_locked(now):
            return self.facing
        if dx is None or abs(float(dx)) < self.min_abs_dx:
            self._cand = 0
            self._count = 0
            return self.facing
        new_dir = 1 if float(dx) > 0 else -1
        if new_dir == self.facing:
            self._cand = 0
            self._count = 0
            return self.facing
        if new_dir == self._cand:
            self._count += 1
        else:
            self._cand = new_dir
            self._count = 1
        if self._count >= self.hysteresis:
            self.facing = new_dir
            self._cand = 0
            self._count = 0
            self.source = "motion"
            self.confidence = 0.75
        return self.facing

    def apply_visual_scores(self, s_left, s_right, now: float | None = None) -> int:
        now = time.perf_counter() if now is None else float(now)
        if self._is_locked(now):
            return self.facing
        if s_left is None or s_right is None:
            return self.facing
        s_left, s_right = float(s_left), float(s_right)
        best = max(s_left, s_right)
        diff = abs(s_left - s_right)
        self.confidence = round(best, 4)
        if best < self.switch_min_score or diff < self.switch_min_margin:
            return self.facing
        cand = -1 if s_left > s_right else 1
        if cand == self.facing:
            self._cand = 0
            self._count = 0
            return self.facing
        if best >= self.immediate_score and diff >= self.immediate_margin:
            self.facing = cand
            self._cand = 0
            self._count = 0
            self.source = "visual_immediate"
            return self.facing
        if cand == self._cand:
            self._count += 1
        else:
            self._cand = cand
            self._count = 1
        if self._count >= self.hysteresis:
            self.facing = cand
            self._cand = 0
            self._count = 0
            self.source = "visual_hysteresis"
        return self.facing

    def update_all(self, frame=None, dx=None, now: float | None = None,
                   hw_left=None, hw_right=None, scorer=None) -> dict:
        """Arbitrate attack lock > hardware keys > visual templates > motion."""
        now = time.perf_counter() if now is None else float(now)
        if self._is_locked(now):
            self.source = "attack_lock"
            return self.result()
        if hw_left is None and hw_right is None and self.key_provider is not None:
            try:
                hw_left, hw_right = self.key_provider()
            except Exception:  # noqa: BLE001
                hw_left, hw_right = False, False
        if hw_left or hw_right:
            if bool(hw_left) and not bool(hw_right):
                self.facing = -1
                self.source = "hardware"
                self.confidence = 1.0
                self._cand = 0
                self._count = 0
                return self.result()
            if bool(hw_right) and not bool(hw_left):
                self.facing = 1
                self.source = "hardware"
                self.confidence = 1.0
                self._cand = 0
                self._count = 0
                return self.result()
        visual_switched = False
        if scorer is not None and frame is not None:
            try:
                s_left, s_right = scorer(frame)
            except Exception:  # noqa: BLE001
                s_left, s_right = None, None
            before = self.facing
            self.apply_visual_scores(s_left, s_right, now=now)
            if self.facing != before:
                visual_switched = True
        if dx is not None and not visual_switched:
            self.update(dx, now=now)
        return self.result()

    def note_attack(self, now: float | None = None) -> int:
        """Skills are cast on the current facing side; lock facing during the attack animation."""
        return self.lock_facing_during_attack(None, self.lock_default_s, now=now)
