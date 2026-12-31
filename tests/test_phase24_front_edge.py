import os
import tempfile
import unittest

import cv2
import numpy as np

from combat.front_targeting import (
    FrontBoxConfig, compute_front_box, box_hit, monster_in_front,
    far_point_world_x, far_point_reaches_boundary, reaches_boundary,
    decide_action, MODE_JUMP_JUMP, MODE_EARLY_TURN_JUMP_JUMP, MODE_PATROL_JUMP_ATTACK,
)
from vision.edge_detector import EdgeMonsterDetector
from combat.attack_skills import AttackSkill, find_best_aoe_stand_x, find_best_aoe_stand


class TestFrontTargeting(unittest.TestCase):
    def test_front_box_right_and_left_mirror(self):
        cfg = FrontBoxConfig(x_px=20, y_px=60, w_px=260, h_px=160)
        r = compute_front_box(100, 200, 1, cfg, frame_w=1366, frame_h=768)
        self.assertEqual(r, (120.0, 140.0, 380.0, 300.0))
        l = compute_front_box(100, 200, -1, cfg, frame_w=1366, frame_h=768)
        # step1 x1=80, step2 x2=80-260=-180 -> clip 0
        self.assertEqual(l, (0.0, 140.0, 80.0, 300.0))
        # clipping left/top/right/bottom
        c = compute_front_box(10, 10, 1, cfg, 1366, 400)
        self.assertEqual(c[0], 30.0)
        self.assertEqual(c[1], 0.0)
        self.assertEqual(c[3], 110.0)

    def test_any_overlap_hit(self):
        box = (100, 100, 300, 200)
        self.assertTrue(box_hit(box, (290, 190, 400, 260)))  # partial overlap
        self.assertFalse(box_hit(box, (300, 100, 400, 200)))  # touching edge only
        self.assertFalse(box_hit(box, (0, 0, 50, 50)))
        self.assertTrue(monster_in_front([(10, 10, 20, 20), (250, 150, 320, 250)], box))
        self.assertFalse(monster_in_front([], box))

    def test_far_point_and_boundary(self):
        far = far_point_world_x(100.0, 1, 20.0, 260.0)
        self.assertAlmostEqual(far, 380.0)
        self.assertTrue(far_point_reaches_boundary(100, 1, 20, 260, 0, 350))
        self.assertFalse(far_point_reaches_boundary(100, 1, 20, 260, 0, 400))
        self.assertTrue(reaches_boundary(50.0, -1, 60.0, 500.0))
        self.assertFalse(reaches_boundary(70.0, -1, 60.0, 500.0))

    def test_decision_priority(self):
        self.assertEqual(decide_action(perception_ok=False, front_has_monster=True),
                         MODE_PATROL_JUMP_ATTACK)
        self.assertEqual(decide_action(perception_ok=True, strict_boundary_turn=True),
                         MODE_PATROL_JUMP_ATTACK)
        self.assertEqual(decide_action(perception_ok=True, front_has_monster=True),
                         MODE_PATROL_JUMP_ATTACK)
        self.assertEqual(decide_action(perception_ok=True, monster_lose_active=True),
                         MODE_PATROL_JUMP_ATTACK)
        self.assertEqual(decide_action(perception_ok=True, far_reaches=True),
                         MODE_EARLY_TURN_JUMP_JUMP)
        self.assertEqual(decide_action(perception_ok=True), MODE_JUMP_JUMP)


class TestAoeSweepLine(unittest.TestCase):
    def test_best_stand_covers_most_monsters(self):
        sk = AttackSkill(name="aoe", reach_x=170, behind_x=60, reach_y_up=50, reach_y_down=90,
                         min_targets=2)
        monsters = [{"x": 0, "y": 0}, {"x": 100, "y": 10}, {"x": 250, "y": 0}]
        info = find_best_aoe_stand(sk, monsters, (-300, 500), facing=1,
                                   player_x=0, player_y=0)
        self.assertEqual(info["count"], 2)
        self.assertEqual(info["hits"], 2)
        self.assertIsNotNone(info["x"])
        self.assertAlmostEqual(info["x"], -70.0)  # closest best point to player_x=0
        # far vertical monster ignored -> only 2 remain, best point near -70 hits both
        monsters2 = monsters + [{"x": 50, "y": 200}]
        info2 = find_best_aoe_stand(sk, monsters2, (-300, 500), facing=1,
                                    player_x=0, player_y=0)
        self.assertEqual(info2["count"], 2)

    def test_bounds_cliff_and_no_targets(self):
        sk = AttackSkill(name="aoe", reach_x=170, behind_x=60, min_targets=2)
        self.assertIsNone(find_best_aoe_stand_x(sk, [], (-300, 500)))
        # platform narrow; clamp with 10px margin => [-90, 90]
        x = find_best_aoe_stand_x(sk, [{"x": 0, "y": 0}], (-100, 100),
                                  facing=1, player_x=0, player_y=0)
        self.assertIsNotNone(x)
        self.assertLessEqual(x, 90.0)
        self.assertGreaterEqual(x, -90.0)

    def test_facing_left_mirrors_interval(self):
        sk = AttackSkill(name="aoe", reach_x=170, behind_x=60, min_targets=1)
        # facing left interval for monster at 100: [100-60, 100+170] = [40,270]
        x = find_best_aoe_stand_x(sk, [{"x": 100, "y": 0}], (-300, 500),
                                  facing=-1, player_x=0, player_y=0)
        self.assertAlmostEqual(x, 40.0)


class TestEdgeDetector(unittest.TestCase):
    def _make_template(self, tmp):
        tdir = os.path.join(tmp, "templates")
        sub = os.path.join(tdir, "blue_snail")
        os.makedirs(sub, exist_ok=True)
        # RGBA template: blue body with alpha + white highlight
        img = np.zeros((24, 24, 4), dtype=np.uint8)
        img[4:20, 4:20, 0] = 255  # B
        img[4:20, 4:20, 1] = 120  # G
        img[4:20, 4:20, 2] = 20   # R
        img[4:20, 4:20, 3] = 255
        cv2.rectangle(img, (8, 8), (12, 12), (255, 255, 255, 255), -1)
        cv2.imencode(".png", img)[1].tofile(os.path.join(sub, "mob.png"))
        return tdir

    def test_template_dual_threshold_detect_and_exclude(self):
        with tempfile.TemporaryDirectory() as tmp:
            tdir = self._make_template(tmp)
            det = EdgeMonsterDetector(templates_dir=tdir, coarse_scale=0.3,
                                      coarse_thresh=0.5, fine_thresh=0.6)
            self.assertTrue(det.available)
            frame = np.zeros((180, 260, 3), dtype=np.uint8)
            # paste the exact RGB template content (incl. highlight) into the frame
            tpl_file = os.path.join(tdir, "blue_snail", "mob.png")
            tpl_img = cv2.imdecode(np.fromfile(tpl_file, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
            frame[60:84, 80:104] = tpl_img[..., :3]
            dets = det.detect(frame)
            self.assertEqual(len(dets), 1)
            self.assertEqual(dets[0].label, "blue_snail")
            self.assertGreater(dets[0].conf, 0.6)
            # overlap with existing YOLO box -> suppress
            self.assertEqual(det.detect(frame, exclude_boxes=[(78, 58, 106, 86)]), [])

    def test_no_templates_unavailable(self):
        with tempfile.TemporaryDirectory() as tmp:
            det = EdgeMonsterDetector(templates_dir=os.path.join(tmp, "none"),
                                      profiles_dir=os.path.join(tmp, "none2"))
            self.assertFalse(det.available)
            self.assertEqual(det.detect(np.zeros((50, 50, 3), dtype=np.uint8)), [])

    def test_colour_profile_contour(self):
        with tempfile.TemporaryDirectory() as tmp:
            pdir = os.path.join(tmp, "profiles")
            os.makedirs(pdir, exist_ok=True)
            import json
            with open(os.path.join(pdir, "snail.json"), "w", encoding="utf-8") as fh:
                json.dump({"name": "snail", "hsv_lower": [95, 120, 80],
                           "hsv_upper": [125, 255, 255], "min_area": 30, "max_area": 5000}, fh)
            det = EdgeMonsterDetector(templates_dir=None, profiles_dir=pdir)
            self.assertTrue(det.available)
            frame = np.zeros((120, 160, 3), dtype=np.uint8)
            cv2.rectangle(frame, (40, 30), (80, 70), (255, 120, 20), -1)
            dets = det.detect(frame)
            self.assertGreaterEqual(len(dets), 1)
            self.assertEqual(dets[0].label, "snail")
            self.assertGreater(dets[0].x1, 30)
            self.assertLess(dets[0].x2, 90)


if __name__ == "__main__":
    unittest.main()
