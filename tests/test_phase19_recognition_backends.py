"""Phase 19: selectable YOLO recognition backends (new 37-class map/monster model default)."""
from __future__ import annotations

import os
import unittest
from pathlib import Path

import cv2
import numpy as np

from tests.test_phase7_web import EngineHarness
from vision.yolo_detector import (
    OnnxYoloDetector, available_detector_profiles, build_detector_from_config,
    resolve_detector_profile,
)

ROOT = Path(__file__).resolve().parent.parent
NEW_WEIGHTS = ROOT / "models" / "detect_20261230_215323" / "weights" / "best.onnx"
NEW_META = ROOT / "models" / "detect_20261230_215323" / "weights" / "model_meta.json"
OLD_WEIGHTS = Path(r"E:\Po\mxd2\models\mob18_best.onnx")
AUDIT_FRAME = ROOT.parent / "怪物识别审核_原始帧.png"

TEST_VISION_CFG = {
    "recognition_method": "yolo_trained",
    "detector_profiles": {
        "yolo_trained": {
            "name": "新训练 YOLO（22地图/37类怪物）",
            "weights_path": str(NEW_WEIGHTS),
            "labels_path": str(NEW_META),
        },
        "yolo_old": {
            "name": "旧 YOLO（18类）",
            "weights_path": str(OLD_WEIGHTS),
        },
    },
    "input_size": 640, "conf_threshold": 0.35, "iou_threshold": 0.45,
    "intra_op_threads": 2, "inter_op_threads": 1, "disable_spinning": True,
}


class TestRecognitionProfiles(unittest.TestCase):
    def test_profile_resolution_and_default(self):
        prof = resolve_detector_profile(TEST_VISION_CFG)
        self.assertEqual(prof["method"], "yolo_trained")
        self.assertTrue(prof["weights_path"].endswith("best.onnx"))
        self.assertTrue(os.path.isfile(prof["weights_path"]))
        self.assertTrue(prof["labels_path"].endswith("model_meta.json"))
        old = resolve_detector_profile(TEST_VISION_CFG, "yolo_old")
        self.assertEqual(old["method"], "yolo_old")
        self.assertIn("mob18_best.onnx", old["weights_path"])
        avail = available_detector_profiles(TEST_VISION_CFG)
        self.assertEqual({a["method"] for a in avail}, {"yolo_trained", "yolo_old"})
        with self.assertRaises(ValueError):
            resolve_detector_profile(TEST_VISION_CFG, "not_exist")

    def test_meta_labels_autoloaded_without_explicit_labels(self):
        det = OnnxYoloDetector(str(NEW_WEIGHTS), 640, 0.35, 0.45, "auto",
                               intra_op_threads=2, inter_op_threads=1, disable_spinning=True)
        det._load_meta_labels()
        self.assertEqual(len(det.labels), 37)
        self.assertEqual(det.labels[0], "蓝蜗牛")
        self.assertEqual(det.labels[1], "蘑菇仔")
        self.assertEqual(det.labels[3], "红蜗牛")
        self.assertEqual(det.labels[4], "绿水灵")
        self.assertEqual(det.labels[7], "花蘑菇")
        self.assertIn("猴子", det.labels)

    @unittest.skipUnless(NEW_WEIGHTS.is_file() and AUDIT_FRAME.is_file(), "model/audit frame missing")
    def test_new_model_detects_previously_missed_mushroom_with_names(self):
        det = build_detector_from_config(TEST_VISION_CFG)
        self.assertTrue(det.load(), det.error)
        img = cv2.imdecode(np.fromfile(str(AUDIT_FRAME), dtype=np.uint8), cv2.IMREAD_COLOR)
        dets = det.detect(img)
        self.assertGreaterEqual(len(dets), 14)
        self.assertTrue(all(isinstance(d.label, str) and not d.label.isdigit() for d in dets))
        names = {d.label for d in dets}
        self.assertIn("蓝蜗牛", names)
        self.assertIn("绿水灵", names)
        # Previously missed orange mushroom at top-right (x~836..858) is now detected with a name.
        self.assertTrue(any(d.label == "蘑菇仔" and d.x1 > 820 and d.conf > 0.6 for d in dets))


@unittest.skipUnless(NEW_WEIGHTS.is_file() and OLD_WEIGHTS.is_file(), "model weights missing")
class TestRuntimeSwitchRecognition(EngineHarness):
    def test_runtime_switch_backend_and_payload(self):
        eng = self._make()
        vis = eng.cfg.setdefault("vision", {})
        vis.update(TEST_VISION_CFG)
        r1 = eng.set_recognition_method("yolo_trained")
        self.assertTrue(r1["ok"], r1.get("error"))
        self.assertEqual(r1["recognition"]["method"], "yolo_trained")
        self.assertEqual(r1["recognition"]["num_classes"], 37)
        self.assertEqual(r1["recognition"]["labels"][0], "蓝蜗牛")
        self.assertIs(eng.pipeline.detector, eng.detector)
        st = eng.tick(1.0)
        self.assertEqual(st["recognition"]["method"], "yolo_trained")
        self.assertEqual(st["recognition"]["num_classes"], 37)

        r2 = eng.set_recognition_method("yolo_old")
        self.assertTrue(r2["ok"], r2.get("error"))
        self.assertEqual(r2["recognition"]["method"], "yolo_old")
        self.assertIn("mob18_best.onnx", r2["recognition"]["weights_path"])
        self.assertEqual(r2["recognition"]["num_classes"], 18)  # inferred from legacy output dims (22-4)
        self.assertIs(eng.pipeline.detector, eng.detector)
        bad = eng.set_recognition_method("nope")
        self.assertFalse(bad["ok"])
        self.assertIn("unknown recognition method", bad["error"])


if __name__ == "__main__":
    unittest.main()
