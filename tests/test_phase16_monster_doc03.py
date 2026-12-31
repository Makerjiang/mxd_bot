"""Doc 03 tests: anchor extraction, pyramid matching, NMS, MOT lifecycle, freshness, hold latch, async gen."""
from __future__ import annotations

import os
import tempfile
import time
import unittest

import cv2
import numpy as np

from vision.monster_doc03 import (
    AsyncMonsterDetector,
    MonsterDetection,
    MonsterDetectionBatch,
    MonsterTarget,
    MonsterTemplateMatcher,
    MobMOTTracker,
    TargetLocker,
    TrackedMob,
    auto_extract_anchor_feature,
    is_fresh_attack_observation,
    nms_detections,
)


def _pattern_image(w=24, h=24):
    img = np.zeros((h, w, 3), np.uint8)
    for y in range(h):
        for x in range(w):
            img[y, x] = (30 + (x * 7) % 200, 40 + (y * 9) % 180, 80 + ((x + y) * 5) % 160)
    cv2.circle(img, (w // 2, h // 2), max(3, min(w, h) // 4), (255, 255, 255), -1)
    return img


def _bgra_with_alpha(bgr, alpha=None):
    h, w = bgr.shape[:2]
    if alpha is None:
        alpha = np.full((h, w), 255, np.uint8)
    return np.dstack([bgr, alpha])


def _write_png(path, img):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    ok, buf = cv2.imencode(".png", img)
    assert ok
    buf.tofile(path)


class TestDoc03Components(unittest.TestCase):
    def test_auto_extract_anchor_feature_bounds(self):
        gray = np.zeros((80, 80), np.uint8)
        gray[10:30, 20:50] = 255
        gray[10:14, 24:30] = 0
        alpha = np.ones((80, 80), np.uint8) * 255
        fx, fy, fw, fh = auto_extract_anchor_feature(gray, alpha)
        self.assertEqual(fw, max(16, int(80 * 0.32)))
        self.assertEqual(fh, max(14, int(80 * 0.32)))
        self.assertGreaterEqual(fx, 0)
        self.assertLessEqual(fx + fw, 80)
        self.assertGreaterEqual(fy, 0)
        self.assertLessEqual(fy + fh, 80)
        self.assertLess(fy, int(80 * 0.75))

    def test_matcher_detect_scale_nms_and_exclusion(self):
        td = tempfile.TemporaryDirectory()
        try:
            tpl = _pattern_image(24, 24)
            _write_png(os.path.join(td.name, "1001", "mob_global.png"), _bgra_with_alpha(tpl))
            # duplicate template dir to verify NMS 0.35 merges the same entity
            _write_png(os.path.join(td.name, "1001b", "mob.png"), _bgra_with_alpha(tpl))
            rng = np.random.default_rng(5)
            frame = rng.integers(30, 110, size=(100, 140, 3), dtype=np.uint8)
            frame[40:64, 60:84] = tpl
            matcher = MonsterTemplateMatcher(td.name, scale=1.0, coarse_scale=0.6,
                                             coarse_thresh=0.75, fine_thresh=0.80,
                                             template_scales=(1.0,))
            dets = matcher.detect(frame)
            near = [d for d in dets if abs(d.bbox[0] - 60) <= 3 and abs(d.bbox[1] - 40) <= 3]
            self.assertEqual(len(near), 1, dets)
            self.assertGreaterEqual(near[0].score, 0.80)
            # exclusion mask removes detection in that area
            dets_ex = matcher.detect(frame, exclude_rects_norm=[[0.35, 0.3, 0.7, 0.8]])
            near_ex = [d for d in dets_ex if abs(d.bbox[0] - 60) <= 3 and abs(d.bbox[1] - 40) <= 3]
            self.assertEqual(near_ex, [])
            # batch wrapper
            batch = matcher.detect_batch(frame, generation=3)
            self.assertIsInstance(batch, MonsterDetectionBatch)
            self.assertEqual(batch.generation, 3)
            self.assertGreaterEqual(batch.proc_time_ms, 0.0)
        finally:
            td.cleanup()

    def test_nms_detections_iou(self):
        a = MonsterDetection("a", (0, 0, 20, 20), 0.9)
        b = MonsterDetection("b", (2, 2, 20, 20), 0.8)
        c = MonsterDetection("c", (60, 60, 20, 20), 0.7)
        out = nms_detections([a, b, c], iou_thr=0.35)
        self.assertEqual([d.name for d in out], ["a", "c"])

    def test_tracked_mob_predict_and_update(self):
        t = TrackedMob(track_id=1, name="m", bbox=(100, 100, 20, 20), cx=110.0, cy=110.0,
                       w=20.0, h=20.0, score=0.9, last_update_ts=1.0, last_track_ts=1.0)
        t.update((100, 100, 20, 20), 0.9, "m", 1.0)
        self.assertEqual(t.hits, 2)
        self.assertEqual(t.time_since_update_sec, 0.0)
        t.update((120, 100, 20, 20), 0.85, "m", 1.1)
        self.assertGreater(t.cx, 110.0)
        self.assertLess(t.cx, 130.0)  # EMA 0.75*130 + 0.25*110
        self.assertAlmostEqual(t.cx, 0.75 * 130 + 0.25 * 110.0, places=4)
        self.assertGreater(t.vx, 0.0)
        cx_before = t.cx
        t.predict(0.05)
        self.assertGreater(t.cx, cx_before)
        self.assertAlmostEqual(t.time_since_update_sec, 0.05, places=4)
        self.assertEqual(t.consecutive_full_scan_misses, 0)

    def test_mot_tracker_association_and_expiry(self):
        tr = MobMOTTracker(tracker_buffer_ms=120.0)
        det = MonsterDetection("mobA", (100, 100, 20, 20), 0.9)
        tracks = tr.update([det], now=1.0)
        self.assertEqual(len(tracks), 1)
        tid = tracks[0].track_id
        tracks = tr.update([MonsterDetection("mobA", (104, 100, 20, 20), 0.88)], now=1.03)
        self.assertEqual(len(tracks), 1)
        self.assertEqual(tracks[0].track_id, tid)
        self.assertEqual(tracks[0].hits, 2)
        # 3 consecutive misses remove the track
        tr.update([], now=1.06)
        tr.update([], now=1.09)
        tracks = tr.update([], now=1.12)
        self.assertEqual(tracks, [])

    def test_attack_freshness_gate(self):
        t = TrackedMob(track_id=1, name="m", bbox=(0, 0, 10, 10), cx=5, cy=5, w=10, h=10,
                       score=0.9, last_update_ts=10.0, last_track_ts=10.0)
        self.assertTrue(is_fresh_attack_observation(t, now=10.1))
        self.assertTrue(is_fresh_attack_observation(t, now=10.45))  # track_age <= .30? last_track still 10 -> false? check below
        self.assertFalse(is_fresh_attack_observation(t, now=10.60))  # > 500ms hard timeout
        t.last_track_ts = 10.35  # optical-flow keeps track fresh while obs_age <= .50
        self.assertTrue(is_fresh_attack_observation(t, now=10.45))
        t.consecutive_full_scan_misses = 21
        t.last_track_ts = 10.0
        self.assertFalse(is_fresh_attack_observation(t, now=10.45))

    def test_hold_latch_and_facing_priority(self):
        now = 20.0
        def mk(tid, cx, dist, fresh=True, rng=True, direction="right"):
            return MonsterTarget(name="m", bbox=(cx - 5, 95, 10, 10), center=(cx, 100), score=0.9,
                                 distance=dist, is_in_attack_range=rng, relative_direction=direction,
                                 track_id=tid, last_update_ts=now, last_track_ts=now,
                                 is_fresh_for_attack=fresh)
        t1 = mk(1, 150, 30)
        t2 = mk(2, 160, 10, direction="left")
        locker = TargetLocker(hold_sec=0.15)
        sel = locker.select([t1, t2], facing=1, now=now)
        self.assertEqual(sel.track_id, 1)  # facing match beats shorter distance
        # during hold window a closer front target appears; previous fresh one is kept
        t3 = mk(3, 170, 5)
        sel2 = locker.select([t1, t2, t3], facing=1, now=now + 0.05)
        self.assertEqual(sel2.track_id, 1)
        # after hold expiry switches to closer front target
        sel3 = locker.select([t1, t2, t3], facing=1, now=now + 0.20)
        self.assertEqual(sel3.track_id, 3)
        # non-fresh or out-of-range targets are never selected
        self.assertIsNone(locker.select([mk(9, 150, 5, fresh=False)], facing=1, now=now + 1.0))

    def test_async_generation_guard(self):
        class SlowFake:
            def detect_batch(self, frame, generation=0, exclude_rects_norm=None, timestamp=None):
                time.sleep(0.25 if generation == 1 else 0.01)
                return MonsterDetectionBatch(detections=(), generation=generation,
                                             timestamp=time.perf_counter(), proc_time_ms=1.0)
        async_det = AsyncMonsterDetector(SlowFake(), max_workers=2)  # type: ignore[arg-type]
        try:
            img = np.zeros((8, 8, 3), np.uint8)
            async_det.submit(img, generation=1)
            async_det.submit(img, generation=2)
            time.sleep(0.35)
            batch = async_det.latest()
            self.assertIsNotNone(batch)
            self.assertEqual(batch.generation, 2)
        finally:
            async_det.close()


if __name__ == "__main__":
    unittest.main()
