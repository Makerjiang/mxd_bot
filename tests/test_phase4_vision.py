"""Phase 4 tests: ONNX YOLO utils, CV interframe candidates, hybrid pipeline, facing, status bar."""
from __future__ import annotations

import unittest

import cv2
import numpy as np

from vision.cv_interframe_tracker import CvCandidate, CvInterframeTracker
from vision.facing_detector import FacingDetector
from vision.hybrid_pipeline import HybridVisionPipeline
from vision.status_bar_reader import StatusBarReader, parse_status_text
from vision.yolo_detector import Detection, OnnxYoloDetector, letterbox, nms_indices


class TestYoloUtils(unittest.TestCase):
    def test_letterbox(self):
        img = np.zeros((600, 800, 3), dtype=np.uint8)
        padded, scale, pad_x, pad_y = letterbox(img, 640)
        self.assertEqual(padded.shape, (640, 640, 3))
        self.assertAlmostEqual(scale, 0.8, places=6)
        self.assertEqual(pad_x, 0.0)
        self.assertEqual(pad_y, 80.0)

    def test_nms(self):
        boxes = np.array([[0, 0, 10, 10], [1, 1, 11, 11], [50, 50, 60, 60]], dtype=np.float32)
        scores = np.array([0.9, 0.8, 0.7], dtype=np.float32)
        keep = nms_indices(boxes, scores, 0.45)
        self.assertEqual(sorted(keep), [0, 2])

    def test_postprocess_unletterbox_and_filters(self):
        det = OnnxYoloDetector("nonexistent.onnx", conf=0.35, iou=0.45, labels=["other", "mob"])
        # frame 800x600 -> scale 0.8, pad (0,80): padded box (80,160)-(160,240) => frame (100,100)-(200,200)
        raw = np.array([[[80, 160, 160, 240, 0.9, 1], [90, 170, 150, 230, 0.2, 1]]], dtype=np.float32)
        out = det.postprocess(raw, 0.8, 0.0, 80.0, 800, 600)
        self.assertEqual(len(out), 1)
        d = out[0]
        self.assertAlmostEqual(d.x1, 100.0, delta=1.0)
        self.assertAlmostEqual(d.y1, 100.0, delta=1.0)
        self.assertAlmostEqual(d.x2, 200.0, delta=1.5)
        self.assertAlmostEqual(d.y2, 200.0, delta=1.5)
        self.assertEqual(d.label, "mob")

    def test_postprocess_yolov8_transposed_xywh(self):
        det = OnnxYoloDetector("nonexistent.onnx", conf=0.35, iou=0.45, labels=["slime", "snail", "pig"])
        # [1, 4+C, N] layout: candidate A (cx,cy,w,h) -> x1y1x2y2 in padded coords
        # scale 0.5, pad (0, 10): padded (100,110)-(140,130) center (120,120) -> frame (200,200)-(280,240)
        raw = np.zeros((1, 7, 10), dtype=np.float32)
        raw[0, :4, 0] = [120, 120, 40, 20]
        raw[0, 4, 0] = 0.15   # slime low
        raw[0, 5, 0] = 0.90   # snail high
        raw[0, 6, 0] = 0.05
        raw[0, :4, 1] = [300, 300, 20, 20]
        raw[0, 4, 1] = 0.20
        raw[0, 5, 1] = 0.10   # below threshold
        raw[0, 6, 1] = 0.05
        out = det.postprocess(raw, 0.5, 0.0, 10.0, 800, 600)
        self.assertEqual(len(out), 1)
        d = out[0]
        self.assertAlmostEqual(d.x1, 200.0, delta=1.0)
        self.assertAlmostEqual(d.y1, 200.0, delta=1.0)
        self.assertAlmostEqual(d.x2, 280.0, delta=1.5)
        self.assertAlmostEqual(d.y2, 240.0, delta=1.5)
        self.assertAlmostEqual(d.conf, 0.90, places=4)
        self.assertEqual(d.label, "snail")

    def test_missing_weights_degrades_gracefully(self):
        det = OnnxYoloDetector("definitely_missing_model.onnx")
        self.assertFalse(det.load())
        self.assertIn("not found", det.error)
        frame = np.zeros((64, 64, 3), dtype=np.uint8)
        self.assertEqual(det.detect(frame), [])


class TestCvTracker(unittest.TestCase):
    def test_motion_candidates(self):
        h, w = 200, 320
        base = np.full((h, w), 60, dtype=np.uint8)
        base[20:60, 20:120] = 90
        base = cv2.cvtColor(base, cv2.COLOR_GRAY2BGR)
        tr = CvInterframeTracker(thresh=26, min_area=40, max_area_frac=0.12)
        for _ in range(4):
            self.assertEqual(tr.update(base), [])
        moving = base.copy()
        moving[60:80, 100:120] = 250           # 20x20 bright mover
        cands = tr.update(moving)
        self.assertTrue(cands)
        c = cands[0]
        self.assertLess(c.x1, 105)
        self.assertGreater(c.x2, 115)
        self.assertLess(c.y1, 65)
        self.assertGreater(c.y2, 75)
        # tiny 3x3 dot ignored by min_area
        tr2 = CvInterframeTracker(thresh=26, min_area=40)
        for _ in range(4):
            tr2.update(base)
        tiny = base.copy()
        tiny[10:13, 10:13] = 255
        self.assertEqual(tr2.update(tiny), [])
        # giant flood ignored by max_area_frac
        tr3 = CvInterframeTracker(thresh=26, min_area=40, max_area_frac=0.12)
        for _ in range(4):
            tr3.update(base)
        giant = base.copy()
        giant[:, :] = 250
        self.assertEqual(tr3.update(giant), [])


class _FakeDetector:
    def __init__(self, frames):
        self.frames = frames
        self.calls = 0

    def detect(self, frame):
        self.calls += 1
        idx = min(self.calls - 1, len(self.frames) - 1)
        return self.frames[idx]


class _FakeTracker:
    def __init__(self, frames):
        self.frames = frames
        self.calls = 0

    def update(self, frame):
        idx = min(self.calls, len(self.frames) - 1)
        self.calls += 1
        return self.frames[idx]


class TestHybridPipeline(unittest.TestCase):
    def test_merge_filter_ids_and_fps_cap(self):
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        a1 = Detection(300, 150, 340, 190, 0.8, 1, "mob")
        ui = Detection(10, 10, 40, 40, 0.9, 1, "mob")          # inside excluded UI rect
        giant = Detection(0, 0, 600, 400, 0.9, 1, "mob")       # boss/oversized filter
        a2 = Detection(310, 150, 350, 190, 0.8, 1, "mob")
        b1 = Detection(500, 300, 540, 340, 0.7, 1, "mob")
        det = _FakeDetector([[a1, ui, giant], [a2, b1], []])
        cv_cands = [[CvCandidate(305, 155, 342, 192, 0.7)], [],
                    [CvCandidate(700, 100, 740, 140, 0.6)]]
        tr = _FakeTracker(cv_cands)
        pipe = HybridVisionPipeline(det, tr, cfg={
            "target_fps": 30, "exclude_rects_norm": [[0.0, 0.0, 0.2, 0.2]],
            "max_area_frac": 0.22, "merge_iou": 0.25, "cv_min_conf": 0.45})

        objs = pipe.process(frame, now=10.0)
        self.assertEqual(len(objs), 1)
        self.assertEqual(objs[0].source, "hybrid")
        self.assertEqual(det.calls, 1)
        first_id = objs[0].id

        # fps cap: second call inside 1/30s returns cached objects without running detector
        objs_cached = pipe.process(frame, now=10.01)
        self.assertEqual(det.calls, 1)
        self.assertIs(objs_cached, objs)

        objs2 = pipe.process(frame, now=10.1)
        self.assertEqual(len(objs2), 2)
        ids_by_cx = {round(o.cx): o.id for o in objs2}
        self.assertEqual(ids_by_cx[330], first_id)
        moved = [o for o in objs2 if round(o.cx) == 330][0]
        self.assertEqual(moved.age, 2)
        self.assertNotEqual(ids_by_cx[520], first_id)

        objs3 = pipe.process(frame, now=10.2)
        self.assertEqual(len(objs3), 1)
        self.assertEqual(objs3[0].source, "cv")
        self.assertAlmostEqual(objs3[0].cx, 720.0, delta=1.0)
        self.assertEqual(pipe.stats()["frames"], 3)


class TestFacingDetector(unittest.TestCase):
    def test_hysteresis(self):
        f = FacingDetector(hysteresis=2, min_abs_dx=2.0)
        self.assertEqual(f.facing, 1)
        self.assertEqual(f.update(0.5), 1)       # below min_abs_dx: ignored
        self.assertEqual(f.update(-5.0), 1)      # first evidence, not switched yet
        self.assertEqual(f.update(-5.0), -1)     # second consecutive -> switch
        self.assertEqual(f.update(-4.0), -1)
        self.assertEqual(f.update(6.0), -1)
        self.assertEqual(f.update(0.0), -1)      # noise resets candidate
        self.assertEqual(f.update(6.0), -1)      # count restarted
        self.assertEqual(f.update(6.0), 1)
        self.assertEqual(f.note_attack(), 1)
        f.reset()
        self.assertEqual(f.facing, 1)


class TestStatusBar(unittest.TestCase):
    def _frame(self, hp_px, mp_px):
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        y0 = int(0.92 * 720)                      # 662
        # hp red bar, rows y0+10 .. y0+28
        frame[y0 + 10:y0 + 28, 10:10 + hp_px] = (0, 0, 255)
        # mp blue bar, rows y0+34 .. y0+50
        frame[y0 + 34:y0 + 50, 10:10 + mp_px] = (255, 0, 0)
        return frame

    def test_color_bars_and_calibration(self):
        reader = StatusBarReader(roi_norm=(0.0, 0.92, 1.0, 0.08), color_hz=10, ocr_hz=0.5)
        r = reader.read(self._frame(300, 200), now=0.0)
        self.assertTrue(r.calibrated)
        self.assertAlmostEqual(r.hp_pct, 100.0, delta=1.5)
        self.assertAlmostEqual(r.mp_pct, 100.0, delta=1.5)
        reads = reader.color_reads
        # color throttle: same instant -> cached
        reader.read(self._frame(300, 200), now=0.02)
        self.assertEqual(reader.color_reads, reads)
        # half hp, half mp after color interval
        r2 = reader.read(self._frame(150, 100), now=0.2)
        self.assertAlmostEqual(r2.hp_pct, 50.0, delta=2.0)
        self.assertAlmostEqual(r2.mp_pct, 50.0, delta=2.0)

    def test_ocr_throttle_and_parse(self):
        calls = {"n": 0}

        def ocr_fn(crop):
            calls["n"] += 1
            return "HP1234/2345 MP400/600"

        reader = StatusBarReader(color_hz=10, ocr_hz=0.5, ocr_fn=ocr_fn)
        r = reader.read(self._frame(300, 200), now=0.0)
        self.assertEqual(calls["n"], 1)
        self.assertEqual(r.hp_num, 1234)
        self.assertEqual(r.hp_max, 2345)
        self.assertEqual(r.mp_num, 400)
        self.assertEqual(r.mp_max, 600)
        reader.read(self._frame(300, 200), now=0.2)
        self.assertEqual(calls["n"], 1)                      # still throttled
        reader.read(self._frame(300, 200), now=2.1)
        self.assertEqual(calls["n"], 2)
        p = parse_status_text("1234 / 2345   400/600")
        self.assertEqual((p["hp_num"], p["hp_max"], p["mp_num"], p["mp_max"]),
                         (1234, 2345, 400, 600))


class TestTargetFilter(unittest.TestCase):
    def _obj(self, box, conf=0.9, source="yolo", oid=1):
        from vision.hybrid_pipeline import TrackedObject
        return TrackedObject(id=oid, x1=box[0], y1=box[1], x2=box[2], y2=box[3],
                             conf=conf, source=source)

    def test_static_filters(self):
        from vision.target_filter import TargetFilter
        tf = TargetFilter({"min_conf": 0.55, "min_width_px": 14, "min_height_px": 18,
                           "min_area_px": 260, "max_width_frac": 0.35, "max_height_frac": 0.45,
                           "roi_norm": [0.0, 0.08, 1.0, 0.92], "stable_frames": 1,
                           "drop_cv_only": True})
        w, h = 1280, 720
        good = self._obj((100, 200, 160, 280), 0.9)
        low = self._obj((100, 200, 160, 280), 0.4)
        small = self._obj((100, 200, 106, 214), 0.9)
        huge = self._obj((0, 0, 900, 600), 0.9)
        cv_only = self._obj((300, 200, 360, 280), 0.9, source="cv")
        in_top = self._obj((100, 10, 160, 40), 0.9)
        out = tf.apply([good, low, small, huge, cv_only, in_top], w, h, 1.0)
        self.assertEqual([o.id for o in out], [1])
        c = tf.snapshot()
        self.assertEqual(c["out"], 1)
        self.assertEqual(c["rej_conf"], 1)
        self.assertEqual(c["rej_size"], 2)
        self.assertEqual(c["rej_source"], 1)
        self.assertEqual(c["rej_roi"], 1)
        # hybrid source passes cv_only drop
        hyb = self._obj((300, 200, 360, 280), 0.9, source="hybrid", oid=7)
        out2 = tf.apply([hyb], w, h, 1.1)
        self.assertEqual([o.id for o in out2], [7])

    def test_temporal_stability(self):
        from vision.target_filter import TargetFilter
        tf = TargetFilter({"stable_frames": 2, "drop_cv_only": True})
        w, h = 1280, 720
        a = self._obj((100, 200, 160, 280), 0.9, oid=1)
        self.assertEqual(tf.apply([a], w, h, 0.0), [])
        self.assertEqual(tf.snapshot()["rej_unstable"], 1)
        # second consecutive observation -> accepted
        a2 = self._obj((102, 201, 162, 281), 0.9, oid=1)
        out = tf.apply([a2], w, h, 0.1)
        self.assertEqual([o.id for o in out], [1])
        # a short-lived false positive (1 frame only) stays rejected
        b = self._obj((900, 400, 960, 470), 0.9, oid=2)
        self.assertEqual(tf.apply([a2, b], w, h, 0.2), [a2])
        # stable track resets after disappearing
        tf.apply([], w, h, 0.3)
        self.assertEqual(tf.apply([a], w, h, 0.4), [])

    def test_pipeline_applies_target_filter(self):
        class Det:
            def __init__(self, box):
                self.box = box

            def detect(self, frame):
                return [Detection(*self.box, conf=0.9)]

        cfg = {"target_fps": 30, "use_cv": False,
               "target_filter": {"min_conf": 0.6, "stable_frames": 2, "drop_cv_only": True,
                                 "roi_norm": [0.0, 0.05, 1.0, 0.95]}}
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        pipe = HybridVisionPipeline(detector=Det((200, 300, 280, 400)), cfg=cfg, work_size=(1280, 720))
        self.assertEqual(pipe.process(frame, 0.0), [])
        out = pipe.process(frame, 0.1)
        self.assertEqual(len(out), 1)
        st = pipe.stats()
        self.assertEqual(st["filter"]["out"], 1)
        self.assertEqual(st["filter"]["rej_unstable"], 1)
        # low-conf detection rejected
        pipe2 = HybridVisionPipeline(detector=Det((200, 300, 280, 400)), cfg={
            "target_fps": 30, "use_cv": False,
            "target_filter": {"min_conf": 0.95, "stable_frames": 1}}, work_size=(1280, 720))
        self.assertEqual(pipe2.process(frame, 0.0), [])


if __name__ == "__main__":
    unittest.main()
