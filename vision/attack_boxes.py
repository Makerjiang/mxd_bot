"""Attack / rear / skirmish bounding boxes derived from facing (doc 02 section 6)."""
from __future__ import annotations


def compute_attack_boxes(px: float, py: float, facing: int,
                         reach_x: float, behind_x: float,
                         reach_y_up: float, reach_y_down: float,
                         skirmish_near_x: float = 60.0,
                         skirmish_height: float = 180.0) -> dict:
    """Return main/rear attack boxes and front/rear skirmish boxes in world pixels."""
    direction = 1 if facing >= 0 else -1
    if direction > 0:
        main_x = px - behind_x
        rear_x = px - reach_x
    else:
        main_x = px - reach_x
        rear_x = px - behind_x
    width = reach_x + behind_x
    top = py - reach_y_up
    height = reach_y_up + reach_y_down
    main = (int(round(main_x)), int(round(top)), int(round(width)), int(round(height)))
    rear = (int(round(rear_x)), int(round(top)), int(round(width)), int(round(height)))
    sy = int(round(py - skirmish_height / 2.0))
    if direction > 0:
        front_x = px
        rear_sk_x = px - skirmish_near_x
    else:
        front_x = px - skirmish_near_x
        rear_sk_x = px
    front_sk = (int(round(front_x)), sy, int(round(skirmish_near_x)), int(round(skirmish_height)))
    rear_sk = (int(round(rear_sk_x)), sy, int(round(skirmish_near_x)), int(round(skirmish_height)))
    return {
        "attack_box": main,
        "rear_attack_box": rear,
        "front_skirmish_box": front_sk,
        "rear_skirmish_box": rear_sk,
    }
