"""MainViewResult data model (doc 02 section 2.1)."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Optional, Tuple


@dataclass
class MainViewResult:
    player_found: bool = False
    player_pos: Optional[Tuple[int, int]] = None
    player_bbox: Optional[Tuple[int, int, int, int]] = None
    feature_bbox: Optional[Tuple[int, int, int, int]] = None
    facing_direction: str = "right"
    facing_confidence: float = 1.0
    is_facing_locked: bool = False
    attack_box: Optional[Tuple[int, int, int, int]] = None
    rear_attack_box: Optional[Tuple[int, int, int, int]] = None
    front_skirmish_box: Optional[Tuple[int, int, int, int]] = None
    rear_skirmish_box: Optional[Tuple[int, int, int, int]] = None
    monsters: list[Any] = field(default_factory=list)
    locked_target: Optional[Any] = None
    proc_time_ms: float = 0.0
    timestamp: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)
