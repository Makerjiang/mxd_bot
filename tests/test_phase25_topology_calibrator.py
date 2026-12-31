"""离线单元测试：轨迹自校准（平走拟合/扩边、掉崖缩边、过滤、绳子锚定、跳边回退、备份回滚）。"""
import json
import os
import tempfile
import unittest

from navigation.topology_calibrator import TopologyCalibrator
from navigation.topology_doc04 import (
    LadderRopeNode, PlatformEdge, PlatformGraph, PlatformNode,
    load_topology_cache, save_topology_cache,
)


def _graph_with_node():
    g = PlatformGraph(map_id=104040000, map_name="test")
    g.add_node(PlatformNode(id=1, x_min=100, x_max=200, y=100, length=100))
    g.register_edges()
    return g


class TestTopologyCalibrator(unittest.TestCase):
    def test_flat_and_slope_fit_and_expand(self):
        g = _graph_with_node()
        logs = []
        cal = TopologyCalibrator(g, cfg={"feet_offset": 56.0, "fit_batch_samples": 2,
                                         "expand_confirm_samples": 4, "save_throttle_s": 100.0},
                                 log_fn=logs.append)
        t = 1.0
        # 平走平面拟合：真实表面 106（wy=50 + feet 56），初稿 y=100
        for x in (120, 140, 160, 180):
            r = cal.on_position(x, 50.0, now=t, dt=0.05, vy=0.0)
            self.assertTrue(r["sampled"])
            t += 0.05
        n = g.node(1)
        self.assertAlmostEqual(n.surface_y_at(150), 106.0, delta=1.5)
        self.assertAlmostEqual(n.y, 106, delta=1)
        self.assertEqual(n.verified_min_x, 120.0)
        self.assertEqual(n.verified_max_x, 180.0)
        self.assertGreater(n.calibrated_count, 0)
        self.assertGreater(n.confidence, 0.0)

        # 斜坡分段线性拟合：初稿斜率 0.5，真实整体比初稿高 +4
        g2 = PlatformGraph(map_id=104040000, map_name="slope")
        g2.add_node(PlatformNode(
            id=2, x_min=300, x_max=400, y=200, length=100,
            raw_lines=[{"x1": 300, "y1": 200, "x2": 400, "y2": 250}]))
        g2.register_edges()
        cal2 = TopologyCalibrator(g2, cfg={"feet_offset": 56.0, "fit_batch_samples": 2})
        t = 1.0
        for x in (315, 335, 355, 375, 390):
            obs_surface = 200 + 0.5 * (x - 300) + 4.0
            cal2.on_position(x, obs_surface - 56.0, now=t, dt=0.05, vy=0.0)
            t += 0.05
        n2 = g2.node(2)
        self.assertTrue(n2.fitted_lines)
        self.assertTrue(any(abs(l["y2"] - l["y1"]) > 1.0 for l in n2.fitted_lines))
        self.assertAlmostEqual(n2.surface_y_at(350), 229.0, delta=2.0)

        # 稳定走出初稿右边界 -> 确认后平滑外扩
        logs3 = []
        g3 = _graph_with_node()
        cal3 = TopologyCalibrator(g3, cfg={"feet_offset": 56.0, "expand_confirm_samples": 4,
                                           "expand_step_px": 12.0}, log_fn=logs3.append)
        t = 1.0
        for x in (204, 208, 212, 216):
            cal3.on_position(x, 44.0, now=t, dt=0.05, vy=0.0)
            t += 0.05
        self.assertGreater(g3.node(1).x_max, 200)
        self.assertEqual(g3.node(1).x_max, 212)
        self.assertTrue(any("右边界 200 -> 212" in s for s in logs3))

    def test_cliff_fall_shrink_requires_two_confirmations(self):
        g = _graph_with_node()
        logs = []
        cal = TopologyCalibrator(g, cfg={"feet_offset": 56.0, "save_throttle_s": 100.0},
                                 log_fn=logs.append)
        t = 1.0
        for _ in range(4):
            cal.on_position(170.0, 44.0, now=t, dt=0.05, vy=0.0)
            t += 0.05
        # 第 1 次掉落：只记录 1/2
        cal.begin_walk_align(1, "JUMP_RIGHT", takeoff_x=195.0, bounds=(100, 200),
                             now=t, wx=170.0, wy=44.0)
        r1 = cal.on_position(205.0, 100.0, now=t + 0.05, dt=0.05, vy=220.0)
        self.assertEqual(r1["reason"], "accidental_fall")
        self.assertEqual(g.node(1).x_max, 200)
        self.assertTrue(any("记录1/2" in s for s in logs))
        # 主动下跳/起跳上下文不触发缩边
        cal.begin_walk_align(1, "JUMP_RIGHT", takeoff_x=195.0, bounds=(100, 200),
                             now=t + 0.1, wx=170.0, wy=44.0)
        cal.on_jump_attempt(PlatformEdge(from_id=1, to_id=2, action="JUMP_RIGHT", cost=1.0),
                            1, "JUMP_RIGHT", takeoff_x=195.0, now=t + 0.11)
        cal.on_position(210.0, 110.0, now=t + 0.12, dt=0.05, vy=250.0)
        self.assertEqual(g.node(1).x_max, 200)
        cal.end_walk_align(t + 0.13)
        # 第 2 次同侧掉落：二次确认 -> 收缩右边界到真实稳站点 170
        cal.begin_walk_align(1, "JUMP_RIGHT", takeoff_x=195.0, bounds=(100, 200),
                             now=t + 0.2, wx=170.0, wy=44.0)
        r2 = cal.on_position(206.0, 100.0, now=t + 0.25, dt=0.05, vy=220.0)
        self.assertEqual(r2["reason"], "accidental_fall")
        n = g.node(1)
        self.assertEqual(n.x_max, 170)
        self.assertEqual(n.x_min, 100)
        self.assertEqual(n.verified_max_x, 170.0)
        self.assertTrue(any("平台#1 右边界 200 -> 170 (掉崖确认2次)" in s for s in logs))

    def test_filters_hit_pause_resume_teleport_frame_delay(self):
        g = _graph_with_node()
        cal = TopologyCalibrator(g, cfg={"feet_offset": 56.0, "save_throttle_s": 100.0})
        # 受击后 0.8s 内暂停采样与回写
        cal.notify_hit(now=10.0)
        r = cal.on_position(150.0, 44.0, now=10.2, dt=0.05, vy=0.0)
        self.assertFalse(r["sampled"])
        self.assertTrue(r.get("suspended"))
        self.assertEqual(g.node(1).calibrated_count, 0)
        self.assertFalse(cal._dirty)
        # 保护期结束恢复采样
        r = cal.on_position(150.0, 44.0, now=11.0, dt=0.05, vy=0.0)
        self.assertTrue(r["sampled"])
        # 暂停/恢复接管保护
        cal.notify_pause(now=12.0)
        r = cal.on_position(150.0, 44.0, now=12.1, dt=0.05, vy=0.0, paused=True)
        self.assertFalse(r["sampled"])
        cal.notify_resume(now=12.5)
        r = cal.on_position(150.0, 44.0, now=12.7, dt=0.05, vy=0.0)
        self.assertFalse(r["sampled"])
        r = cal.on_position(150.0, 44.0, now=13.1, dt=0.05, vy=0.0)
        self.assertTrue(r["sampled"])
        # 单帧位移突变 -> 自动进入 0.5s 瞬移保护
        r = cal.on_position(330.0, 44.0, now=14.0, dt=0.05, vy=0.0)
        self.assertFalse(r["sampled"])
        self.assertEqual(r["reason"], "displacement_jump")
        r = cal.on_position(330.0, 44.0, now=14.2, dt=0.05, vy=0.0)
        self.assertFalse(r["sampled"])
        # 帧延迟异常 / 无帧不采样
        cal2 = TopologyCalibrator(_graph_with_node(), cfg={"feet_offset": 56.0})
        r = cal2.on_position(150.0, 44.0, now=1.0, dt=0.9, vy=0.0)
        self.assertFalse(r["sampled"])
        self.assertEqual(r["reason"], "frame_delay")
        r = cal2.on_position(150.0, 44.0, now=1.05, dt=0.05, vy=0.0, frame_ok=False)
        self.assertFalse(r["sampled"])

    def test_rope_anchor_and_grab_fail(self):
        g = _graph_with_node()
        g.ladder_ropes.append(LadderRopeNode(id=7, x=100.0, y1=0, y2=200, is_ladder=False,
                                             bottom_platform_id=1, top_platform_id=None))
        logs = []
        cal = TopologyCalibrator(g, cfg={"feet_offset": 56.0, "rope_min_samples": 4,
                                         "rope_min_climb_px": 18.0,
                                         "rope_x_adjust_min_px": 2.0,
                                         "rope_fail_confirm": 2,
                                         "save_throttle_s": 100.0}, log_fn=logs.append)
        t = 1.0
        for raw_x, wy in ((109, 180), (111, 160), (110, 130), (110, 100)):
            cal.on_climb_sample(7, 100.0, wy, now=t, raw_wx=raw_x, rope_x=100.0)
            t += 0.05
        res = cal.finish_climb(t)
        self.assertIsNotNone(res)
        rope = g.ladder_ropes[0]
        self.assertAlmostEqual(rope.x, 110.0, delta=0.2)
        self.assertAlmostEqual(rope.verified_x, 110.0, delta=0.2)
        self.assertEqual(rope.verified_top_y, 100.0)
        self.assertEqual(rope.verified_bottom_y, 180.0)
        self.assertEqual(rope.calibrated_count, 1)
        self.assertTrue(any("绳索#7 X 100.0 -> 110.0" in s for s in logs))
        # 连续抓绳失败 2 次 -> 记录偏移并微调/提示
        t += 0.1
        cal.on_rope_grab_fail(7, eff_wx=125.0, now=t)
        cal.on_rope_grab_fail(7, eff_wx=125.0, now=t + 0.1)
        self.assertAlmostEqual(rope.x, 117.5, delta=0.2)
        self.assertTrue(any("抓绳连续失败2次" in s for s in logs))

    def test_jump_fail_backoff_and_penalty(self):
        g = PlatformGraph(map_id=104040000, map_name="jump")
        g.add_node(PlatformNode(id=1, x_min=100, x_max=300, y=100, length=200))
        g.add_node(PlatformNode(id=2, x_min=400, x_max=500, y=100, length=100))
        edge = PlatformEdge(from_id=1, to_id=2, action="JUMP_RIGHT", cost=1.0,
                            takeoff_x=270.0, landing_x=430.0)
        g.edges.append(edge)
        g.register_edges()
        logs = []
        cal = TopologyCalibrator(g, cfg={"feet_offset": 56.0, "cliff_margin_px": 12.0,
                                         "jump_fail_confirm": 2, "save_throttle_s": 100.0},
                                 log_fn=logs.append)
        cal.on_jump_attempt(edge, 1, "JUMP_RIGHT", takeoff_x=270.0, raw_wx=270.0,
                            eff_wx=272.0, vx=100.0, now=1.0)
        cal.on_jump_result(edge, 1, 380.0, 44.0, False, now=1.2)
        self.assertEqual(edge.takeoff_x, 270.0)
        self.assertEqual(edge.fail_count, 1)
        cal.on_jump_attempt(edge, 1, "JUMP_RIGHT", takeoff_x=270.0, raw_wx=270.0,
                            eff_wx=272.0, vx=100.0, now=2.0)
        cal.on_jump_result(edge, 1, 380.0, 44.0, False, now=2.2)
        self.assertEqual(edge.fail_count, 2)
        self.assertAlmostEqual(edge.takeoff_x, 286.0, delta=0.2)
        self.assertAlmostEqual(edge.takeoff_offset, 16.0, delta=0.2)
        self.assertGreater(edge.penalty_weight, 0.0)
        self.assertTrue(any("回退 takeoff_x 270.0 -> 286.0" in s for s in logs))
        cal.on_jump_attempt(edge, 1, "JUMP_RIGHT", takeoff_x=286.0, now=3.0)
        cal.on_jump_result(edge, 2, 430.0, 44.0, True, now=3.2)
        self.assertEqual(edge.confidence, 0.333)

    def test_backup_throttle_and_restore(self):
        g = _graph_with_node()
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "104040000_merged.json")
            save_topology_cache(g, path, source_signature={"mtime": 1})
            loaded = load_topology_cache(path)
            cal = TopologyCalibrator(loaded, topology_path=path,
                                     cfg={"save_throttle_s": 100.0})
            # 第一次写回：backup 应为初始拓扑（x_max=200）
            loaded.node(1).x_max = 180
            cal._mark_dirty()
            self.assertTrue(cal.flush(now=100.0))
            backup = os.path.join(td, "topology.bak.json")
            self.assertTrue(os.path.exists(backup))
            with open(backup, "r", encoding="utf-8-sig") as fh:
                b1 = json.load(fh)
            self.assertEqual(b1["graph"]["nodes"][0]["x_max"], 200)
            self.assertEqual(load_topology_cache(path).node(1).x_max, 180)
            # 节流：未到间隔不写盘
            loaded.node(1).x_max = 160
            cal._mark_dirty()
            self.assertFalse(cal.maybe_flush(now=110.0))
            self.assertEqual(load_topology_cache(path).node(1).x_max, 180)
            # 第二次写回：backup 更新为上一版（x_max=180）
            self.assertTrue(cal.flush(now=200.0))
            with open(backup, "r", encoding="utf-8-sig") as fh:
                b2 = json.load(fh)
            self.assertEqual(b2["graph"]["nodes"][0]["x_max"], 180)
            self.assertEqual(load_topology_cache(path).node(1).x_max, 160)
            # 恢复备份 -> 回到上一版 x_max=180，且内存图对象原地更新
            self.assertTrue(cal.restore_backup())
            self.assertEqual(loaded.node(1).x_max, 180)
            self.assertEqual(load_topology_cache(path).node(1).x_max, 180)


if __name__ == "__main__":
    unittest.main()
