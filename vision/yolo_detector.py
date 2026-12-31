"""Single-load ONNX YOLO detector (onnxruntime preferred, OpenCV DNN fallback), letterbox + NMS."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

cv2.setNumThreads(1)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RECOGNITION_METHOD = "yolo_trained"


def resolve_project_path(path: str) -> str:
    if not path:
        return ""
    p = Path(str(path))
    if p.is_absolute():
        return str(p)
    return str(ROOT / p)


def available_detector_profiles(vision_cfg: dict | None) -> list[dict]:
    cfg = vision_cfg or {}
    profiles = cfg.get("detector_profiles") or {}
    out = []
    for key, prof in profiles.items():
        if not isinstance(prof, dict):
            continue
        out.append({"method": str(key), "name": str(prof.get("name") or key),
                    "weights_path": resolve_project_path(str(prof.get("weights_path") or ""))})
    return out


def resolve_detector_profile(vision_cfg: dict | None, method: str | None = None) -> dict:
    cfg = vision_cfg or {}
    profiles = cfg.get("detector_profiles") or {}
    key = str(method or cfg.get("recognition_method") or DEFAULT_RECOGNITION_METHOD)
    if profiles:
        if key not in profiles:
            raise ValueError("unknown recognition method: %s (available: %s)" %
                             (key, ", ".join(str(k) for k in profiles.keys())))
        prof = dict(profiles.get(key) or {})
    else:
        prof = {}
    weights = resolve_project_path(str(prof.get("weights_path") or cfg.get("weights_path") or ""))
    labels_path = resolve_project_path(str(prof.get("labels_path") or ""))
    return {
        "method": key,
        "name": str(prof.get("name") or key),
        "weights_path": weights,
        "labels_path": labels_path,
        "input_size": int(prof.get("input_size", cfg.get("input_size", 640))),
        "conf": float(prof.get("conf_threshold", cfg.get("conf_threshold", cfg.get("conf", 0.35)))),
        "iou": float(prof.get("iou_threshold", cfg.get("iou_threshold", cfg.get("iou", 0.45)))),
        "runtime": str(prof.get("runtime", cfg.get("runtime", "auto"))),
        "intra_op_threads": int(prof.get("intra_op_threads", cfg.get("intra_op_threads", 2))),
        "inter_op_threads": int(prof.get("inter_op_threads", cfg.get("inter_op_threads", 1))),
        "disable_spinning": bool(prof.get("disable_spinning", cfg.get("disable_spinning", True))),
    }


def build_detector_from_config(vision_cfg: dict | None, method: str | None = None) -> "OnnxYoloDetector":
    prof = resolve_detector_profile(vision_cfg, method)
    det = OnnxYoloDetector(prof["weights_path"], prof["input_size"], prof["conf"], prof["iou"],
                           prof["runtime"], labels_path=prof["labels_path"],
                           intra_op_threads=prof["intra_op_threads"],
                           inter_op_threads=prof["inter_op_threads"],
                           disable_spinning=prof["disable_spinning"])
    det.profile_name = prof["name"]
    det.profile_method = prof["method"]
    if prof["weights_path"]:
        try:
            det.load()
        except Exception:  # noqa: BLE001
            pass
    return det


@dataclass
class Detection:
    x1: float
    y1: float
    x2: float
    y2: float
    conf: float
    cls_id: int = 0
    label: str = ""

    @property
    def cx(self) -> float:
        return (self.x1 + self.x2) / 2.0

    @property
    def cy(self) -> float:
        return (self.y1 + self.y2) / 2.0

    @property
    def w(self) -> float:
        return self.x2 - self.x1

    @property
    def h(self) -> float:
        return self.y2 - self.y1


def letterbox(img: np.ndarray, new_size: int = 640, pad_value: int = 114) -> tuple[np.ndarray, float, float, float]:
    """Resize keeping aspect with centered padding. Returns (padded, scale, pad_x, pad_y)."""
    h, w = img.shape[:2]
    if h <= 0 or w <= 0:
        return np.zeros((new_size, new_size, 3), dtype=np.uint8), 1.0, 0.0, 0.0
    scale = min(new_size / float(w), new_size / float(h))
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    out = np.full((new_size, new_size, 3), pad_value, dtype=np.uint8)
    pad_x = (new_size - nw) // 2
    pad_y = (new_size - nh) // 2
    out[pad_y:pad_y + nh, pad_x:pad_x + nw] = resized
    return out, scale, float(pad_x), float(pad_y)


def nms_indices(boxes: np.ndarray, scores: np.ndarray, iou_thr: float = 0.45) -> list[int]:
    """Pure numpy NMS. boxes: (N,4) xyxy."""
    if len(boxes) == 0:
        return []
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = list(np.argsort(-scores))
    keep: list[int] = []
    while order:
        i = order.pop(0)
        keep.append(int(i))
        if not order:
            break
        xx1 = np.maximum(x1[i], x1[order])
        yy1 = np.maximum(y1[i], y1[order])
        xx2 = np.minimum(x2[i], x2[order])
        yy2 = np.minimum(y2[i], y2[order])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        union = areas[i] + areas[order] - inter
        iou = inter / np.maximum(1e-9, union)
        order = [j for j, v in zip(order, iou) if v <= iou_thr]
    return keep


class OnnxYoloDetector:
    """YOLO ONNX detector; model load is lazy and single. Output is plain boxes in frame coords."""

    def __init__(self, weights_path: str, input_size: int = 640, conf: float = 0.35,
                 iou: float = 0.45, runtime: str = "auto", labels: list[str] | None = None,
                 intra_op_threads: int = 2, inter_op_threads: int = 1,
                 disable_spinning: bool = True, labels_path: str = ""):
        self.weights_path = str(weights_path)
        self.input_size = int(input_size)
        self.conf = float(conf)
        self.iou = float(iou)
        self.runtime = str(runtime)
        self.labels = list(labels or [])
        self.labels_path = str(labels_path or "")
        self.model_meta: dict = {}
        self.num_classes = 0
        self.profile_name = ""
        self.profile_method = ""
        self.intra_op_threads = max(1, int(intra_op_threads))
        self.inter_op_threads = max(1, int(inter_op_threads))
        self.disable_spinning = bool(disable_spinning)
        self.ok = False
        self.error = ""
        self._session = None
        self._cv_net = None
        self._input_name = ""
        self.loads = 0

    def _load_meta_labels(self) -> None:
        """Read model_meta.json beside weights (or explicit labels_path) to map class ids to names."""
        if self.labels:
            return
        meta_path = self.labels_path or os.path.join(os.path.dirname(os.path.abspath(self.weights_path)),
                                                     "model_meta.json")
        if not meta_path or not os.path.isfile(meta_path):
            return
        try:
            with open(meta_path, "r", encoding="utf-8-sig") as fh:
                meta = json.load(fh)
            names = meta.get("names")
            if isinstance(names, dict):
                labels = [str(names[str(i)]) for i in range(len(names))]
            elif isinstance(names, list):
                labels = [str(v) for v in names]
            else:
                labels = []
            if labels:
                self.labels = labels
                self.model_meta = dict(meta)
        except Exception:  # noqa: BLE001
            pass

    def _ort_session_options(self, ort):
        so = ort.SessionOptions()
        so.intra_op_num_threads = self.intra_op_threads
        so.inter_op_num_threads = self.inter_op_threads
        try:
            so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        except Exception:  # noqa: BLE001
            pass
        if self.disable_spinning:
            try:
                # ORT worker threads otherwise busy-spin between inferences and peg all cores
                so.add_session_config_entry("session.intra_op.allow_spinning", "0")
            except Exception:  # noqa: BLE001
                pass
        return so

    # ---- load ----
    def load(self) -> bool:
        if self.ok:
            return True
        if not os.path.isfile(self.weights_path):
            self.error = f"weights not found: {self.weights_path}"
            self.ok = False
            return False
        self._load_meta_labels()
        want_ort = self.runtime in ("auto", "onnxruntime")
        if want_ort:
            try:
                import onnxruntime as ort
                so = self._ort_session_options(ort)
                self._session = ort.InferenceSession(self.weights_path,
                                                     sess_options=so,
                                                     providers=["CPUExecutionProvider"])
                self._input_name = self._session.get_inputs()[0].name
                try:
                    dims = [int(v) for v in self._session.get_outputs()[0].shape if isinstance(v, int) and v > 0]
                    cand = [v for v in dims if 6 <= v <= 200]
                    inferred = (max(cand) - 4) if cand else 0
                    self.num_classes = len(self.labels) or max(0, inferred)
                except Exception:  # noqa: BLE001
                    self.num_classes = len(self.labels)
                self.loads += 1
                self.ok = True
                return True
            except Exception as exc:  # noqa: BLE001
                self.error = f"onnxruntime failed: {exc!r}"
                if self.runtime == "onnxruntime":
                    self.ok = False
                    return False
        try:
            self._cv_net = cv2.dnn.readNetFromONNX(self.weights_path)
            self.loads += 1
            self.ok = True
            return True
        except Exception as exc:  # noqa: BLE001
            self.error = (self.error + f"; opencv dnn failed: {exc!r}").strip("; ")
            self.ok = False
            return False

    # ---- inference ----
    def _run_raw(self, padded_bgr: np.ndarray) -> np.ndarray:
        """Run the network on a letterboxed BGR image; returns raw output array."""
        inp = padded_bgr[:, :, ::-1].transpose(2, 0, 1).astype(np.float32) / 255.0
        inp = inp[None, ...]
        if self._session is not None:
            return self._session.run(None, {self._input_name: inp})[0]
        blob = cv2.dnn.blobFromImage(padded_bgr, 1 / 255.0, (self.input_size, self.input_size),
                                     swapRB=True, crop=False)
        self._cv_net.setInput(blob)
        return self._cv_net.forward()

    def postprocess(self, raw: np.ndarray, scale: float, pad_x: float, pad_y: float,
                    orig_w: int, orig_h: int) -> list[Detection]:
        """raw [1,N,6] x1y1x2y2confcls or [1,4+C,N] YOLOv8 xywh+scores in padded coords."""
        arr = np.asarray(raw, dtype=np.float32)
        arr = np.squeeze(arr)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        if arr.ndim != 2:
            return []
        # YOLOv8 export: [4 + num_classes, N] -> transpose to [N, 4 + num_classes]
        if arr.shape[1] not in (5, 6) and arr.shape[0] >= 5 and (
                arr.shape[0] < arr.shape[1] or arr.shape[1] < 5):
            arr = arr.T
        if arr.shape[1] < 5:
            return []
        if arr.shape[1] == 6:
            # legacy [x1, y1, x2, y2, conf, cls]
            boxes = arr[:, :4].copy()
            confs = arr[:, 4]
            cls_ids = arr[:, 5].astype(np.int32)
        elif arr.shape[1] > 6:
            # YOLOv8: [cx, cy, w, h, cls0..clsN]
            xywh = arr[:, :4]
            cls_scores = arr[:, 4:]
            cls_ids = np.argmax(cls_scores, axis=1).astype(np.int32)
            confs = cls_scores[np.arange(cls_scores.shape[0]), cls_ids]
            boxes = np.empty_like(xywh)
            boxes[:, 0] = xywh[:, 0] - xywh[:, 2] / 2.0
            boxes[:, 1] = xywh[:, 1] - xywh[:, 3] / 2.0
            boxes[:, 2] = xywh[:, 0] + xywh[:, 2] / 2.0
            boxes[:, 3] = xywh[:, 1] + xywh[:, 3] / 2.0
        else:
            # [cx, cy, w, h, conf] (single-class)
            xywh = arr[:, :4]
            confs = arr[:, 4]
            cls_ids = np.zeros(arr.shape[0], dtype=np.int32)
            boxes = np.empty_like(xywh)
            boxes[:, 0] = xywh[:, 0] - xywh[:, 2] / 2.0
            boxes[:, 1] = xywh[:, 1] - xywh[:, 3] / 2.0
            boxes[:, 2] = xywh[:, 0] + xywh[:, 2] / 2.0
            boxes[:, 3] = xywh[:, 1] + xywh[:, 3] / 2.0
        keep_conf = confs >= self.conf
        if not np.any(keep_conf):
            return []
        boxes, confs, cls_ids = boxes[keep_conf], confs[keep_conf], cls_ids[keep_conf]
        keep = nms_indices(boxes, confs, self.iou)
        out: list[Detection] = []
        for i in keep:
            x1, y1, x2, y2 = boxes[i]
            x1 = max(0.0, min(orig_w - 1.0, (x1 - pad_x) / max(1e-6, scale)))
            y1 = max(0.0, min(orig_h - 1.0, (y1 - pad_y) / max(1e-6, scale)))
            x2 = max(0.0, min(orig_w - 1.0, (x2 - pad_x) / max(1e-6, scale)))
            y2 = max(0.0, min(orig_h - 1.0, (y2 - pad_y) / max(1e-6, scale)))
            if x2 - x1 < 2 or y2 - y1 < 2:
                continue
            cid = int(cls_ids[i])
            label = self.labels[cid] if 0 <= cid < len(self.labels) else str(cid)
            out.append(Detection(float(x1), float(y1), float(x2), float(y2),
                                 float(confs[i]), cid, label))
        return out

    def detect(self, frame_bgr: np.ndarray) -> list[Detection]:
        if not self.ok and not self.load():
            return []
        if frame_bgr is None or frame_bgr.size == 0:
            return []
        padded, scale, pad_x, pad_y = letterbox(frame_bgr, self.input_size)
        raw = self._run_raw(padded)
        return self.postprocess(raw, scale, pad_x, pad_y,
                                frame_bgr.shape[1], frame_bgr.shape[0])
