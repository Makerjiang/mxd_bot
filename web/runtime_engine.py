"""Runtime engine: single non-blocking tick orchestrating capture -> vision -> combat/navigation.

Blueprint behaviours:
- override pause: grabber.set_paused(True), cancel preview leases, skip decode/vision/HID,
  expose override_active/game_type/phase/started_at, auto-resume on exit with transient reset
- human pause: same low-power short-circuit
- preview/minimap JPEGs are encoded only while a UI client holds a live ~2.5s lease
- frame endpoints return 204 (+ X-Override-Active: 1) / 503 waiting semantics
"""
from __future__ import annotations

import json
import math
import os
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np

from kvm.character_actions import CharacterActions
from kvm.hid_client import KvmHidClient
from kvm.input_backend import build_hid_client, config_input_mode, normalize_input_mode
from vision.facing_detector import FacingDetector
from vision.hybrid_pipeline import HybridVisionPipeline, TrackedObject
from vision.yolo_detector import (
    OnnxYoloDetector, available_detector_profiles, build_detector_from_config,
    resolve_detector_profile,
)
from combat.attack_skills import select_skill
from combat.front_targeting import (
    FrontBoxConfig, compute_front_box, box_hit, far_point_world_x, reaches_boundary,
    decide_action, MODE_JUMP_JUMP, MODE_EARLY_TURN_JUMP_JUMP,
)

cv2.setNumThreads(1)

if getattr(sys, "frozen", False):
    ROOT = Path(getattr(sys, "_MEIPASS", Path(sys.executable).resolve().parent))
else:
    ROOT = Path(__file__).resolve().parent.parent
MAX_LOGS = 300


def _abs_path(p: str | Path) -> str:
    q = Path(p)
    if not q.is_absolute():
        q = ROOT / q
    return str(q)


def load_config(path: str | Path | None = None) -> dict:
    """Load bot_config.json and resolve relative asset paths from the workspace root."""
    p = Path(path) if path else (ROOT / "config" / "bot_config.json")
    with open(p, "r", encoding="utf-8-sig") as fh:
        cfg = json.load(fh)
    if cfg.get("physics_profile"):
        cfg["physics_profile"] = _abs_path(cfg["physics_profile"])
    md = cfg.get("map_data") or {}
    for key in ("maps_dir", "map_base_dir", "ocr_aliases"):
        if md.get(key):
            md[key] = _abs_path(md[key])
    vis = cfg.get("vision") or {}
    if vis.get("weights_path"):
        vis["weights_path"] = _abs_path(vis["weights_path"])
    return cfg


class RuntimeEngine:
    def __init__(self, cfg: dict | None = None, *, cfg_path: str | Path | None = None,
                 grabber=None, actions=None,
                 detector=None, combat_engine=None, navigator=None, tracker=None,
                 map_reader=None, ocr_worker=None, status_reader=None, override_server=None,
                 now_fn=time.monotonic):
        self.cfg = cfg if cfg is not None else load_config(cfg_path)
        self.cfg_path = str(cfg_path) if cfg_path else None
        self.now_fn = now_fn
        self.physics = None
        try:
            from navigation.physics import PhysicsProfile
            prof_path = self.cfg.get("physics_profile") or (ROOT / "config" / "physics_profile.json")
            if os.path.isfile(str(prof_path)):
                self.physics = PhysicsProfile.from_json(prof_path)
        except Exception:  # noqa: BLE001
            self.physics = None
        self.grabber = grabber
        self.actions = actions
        self.detector = detector
        vis_cfg0 = self.cfg.get("vision") or {}
        self.recognition_method = (str(getattr(detector, "profile_method", "") or "")
                                   or str(vis_cfg0.get("recognition_method") or "yolo_trained"))
        self.combat = combat_engine
        self.navigator = navigator
        self.tracker = tracker
        self.map_reader = map_reader
        self.ocr_worker = ocr_worker
        self._ocr_owned = False
        self._map_ocr_job = None
        self._map_ocr_next = 0.0
        self.map_ocr_text = ""
        self.map_ocr_score = 0.0
        self.map_ocr_source = ""
        self._last_minimap_roi = None
        self._canvas_gray_cache: dict[int, object] = {}
        self._last_map_ocr_log = ""
        self._last_ocr_error_logged = ""
        self._pending_patrol_mode = ""
        self.map_tracker_available = False
        self.tracker_found = False
        self.tracker_scrolled = False
        self.tracker_norm_pos = (0.0, 0.0)
        self.tracker_other_players: list = []
        self.tracker_portals: list = []
        self._overlay_other_players: list = []
        self._overlay_portals: list = []
        self._tracker_roi_wh = (0, 0)
        self.minimap_box_norm = None
        self.raw_position = [0.0, 0.0]
        self.position_snap = "none"
        self._minimap_box = None
        self._minimap_box_next = 0.0
        self._tracker_next = 0.0
        self._tracker_last_now = 0.0
        self._anchor = None
        self._anchor_next = 0.0
        self._anchor_snapshot = None
        self.character_anchor_detected = False
        self.character_anchor_used = False
        self.character_anchor_screen = None
        self.character_anchor_score = 0.0
        self.character_anchor_bbox = None
        self.localization_source = "none"
        self.status_reader = status_reader
        self.override_server = override_server
        self.map_data = None
        self.map_id = 0
        self.map_name = ""
        self.topology_service = None
        self.topology_entry = None
        self.topology_error = ""
        self.last_combat_result: dict = {}
        self.combat_world_debug: dict = {}
        self._fsm_worker = None
        self.calibrator = None
        self._cal_prev_t = None
        self._cal_prev_hp = None
        self.front_target: dict = {"decision": "patrol_jump_attack", "front_has_monster": False}
        self.front_target_decision: str = "patrol_jump_attack"
        self._patrol_direction: int = 1
        self._front_monster_seen_at: float = 0.0
        self.edge_detector = None
        try:
            from vision.edge_detector import build_edge_detector
            vis_cfg0 = self.cfg.get("vision") or {}
            self.edge_detector = build_edge_detector(vis_cfg0.get("edge_fallback"))
        except Exception:  # noqa: BLE001
            self.edge_detector = None
        self.crop_norm = self._sanitize_crop((self.cfg.get("capture") or {}).get("crop_norm"))
        self.raw_size = [0, 0]
        self.raw_capture_size = [0, 0]
        self.patrol_mode = "off"
        self.crop_size = [0, 0]
        self._target_block = ""
        self.window_locator = None
        auto_cfg = (self.cfg.get("capture") or {}).get("auto_locate") or {}
        self._auto_locate_pending = bool(auto_cfg.get("auto_on_start", False))
        self.wx = 0.0
        self.wy = 0.0
        fcfg = dict(((self.cfg.get("vision") or {}).get("facing") or {}))
        self._facing_cfg = fcfg
        self.facing = FacingDetector(
            hysteresis=int(fcfg.get("hysteresis", 2)),
            min_abs_dx=float(fcfg.get("min_abs_dx", 2.0)),
            switch_min_score=float(fcfg.get("switch_min_score", 0.60)),
            switch_min_margin=float(fcfg.get("switch_min_margin", 0.025)),
            immediate_score=float(fcfg.get("immediate_score", 0.75)),
            immediate_margin=float(fcfg.get("immediate_margin", 0.10)),
            lock_default_s=float(fcfg.get("lock_ms", 450)) / 1000.0)
        self.facing_matcher = None
        if fcfg.get("templates_left") and fcfg.get("templates_right"):
            try:
                from vision.facing_detector import FacingTemplateMatcher
                self.facing_matcher = FacingTemplateMatcher.from_paths(
                    fcfg.get("templates_left"), fcfg.get("templates_right"))
            except Exception:  # noqa: BLE001
                self.facing_matcher = None
        if fcfg.get("use_hardware_keys", False):
            try:
                from vision.facing_detector import read_arrow_keys
                self.facing.key_provider = read_arrow_keys
            except Exception:  # noqa: BLE001
                pass
        self._last_facing_wx = None
        vision_cfg = dict(self.cfg.get("vision") or {})
        display = self.cfg.get("display") or {}
        vision_cfg.setdefault("work_width", display.get("work_width", 1280))
        vision_cfg.setdefault("work_height", display.get("work_height", 720))
        self.pipeline = HybridVisionPipeline(detector=detector, cfg=vision_cfg,
                                             work_size=(vision_cfg["work_width"],
                                                        vision_cfg["work_height"]))
        self.running = False
        self.paused_by_override = False
        self.paused_by_human = False
        self._override_paused = False        # grabber currently paused by override
        self._human_paused_prev = False
        self.last_tick_ms = 0.0
        self.ticks = 0
        self.last_error = ""
        self.mode = "idle"
        self._lock = threading.Lock()

        # logs ring buffer
        self._logs_lock = threading.Lock()
        self._logs: list[str] = []

        # preview lease state
        self._preview_token = ""
        self._preview_until = 0.0
        self._preview_jpeg: bytes | None = None
        self._preview_seq = -1
        self.preview_encodes = 0
        self._last_frame_status = 0
        self.preview_lease_s = float((self.cfg.get("web") or {}).get("preview_lease_s", 2.5))
        self.preview_quality = int((self.cfg.get("web") or {}).get("preview_jpeg_quality", 72))
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    def _apply_edge_fallback(self, objects: list, game_frame, now: float) -> list:
        det = self.edge_detector
        if det is None or not getattr(det, "available", False):
            return objects
        dets = det.detect(game_frame, exclude_boxes=list(objects or []))
        if not dets:
            return objects
        out = list(objects or [])
        next_id = max([int(getattr(o, "id", 0) or 0) for o in out] + [0]) + 1
        for d in dets:
            out.append(TrackedObject(id=next_id, x1=float(d.x1), y1=float(d.y1),
                                     x2=float(d.x2), y2=float(d.y2), conf=float(d.conf),
                                     source="edge", label=str(d.label or "edge_mob"), age=1))
            next_id += 1
        try:
            self.pipeline._next_id = max(int(getattr(self.pipeline, "_next_id", 1) or 1), next_id)
        except Exception:  # noqa: BLE001
            pass
        return out

    def _resolve_patrol_direction(self) -> int:
        d = int(getattr(self, "_patrol_direction", 1) or 1)
        try:
            if self._fsm_worker is not None:
                wsn = self._fsm_worker.snapshot() or {}
                fsm = wsn.get("fsm") or {}
                pe = fsm.get("pending_edge") or {}
                act = str(pe.get("action") or "")
                if "LEFT" in act:
                    d = -1
                elif "RIGHT" in act:
                    d = 1
            if self.actions is not None and hasattr(self.actions, "held_keys"):
                held = tuple(self.actions.held_keys() or ())
                keys_cfg = self.cfg.get("keys") or {}
                if keys_cfg.get("right") in held:
                    d = 1
                elif keys_cfg.get("left") in held:
                    d = -1
        except Exception:  # noqa: BLE001
            pass
        self._patrol_direction = 1 if d >= 0 else -1
        return self._patrol_direction

    def _recognition_payload(self) -> dict:
        vis_cfg = self.cfg.get("vision") or {}
        det = self.detector
        labels = list(getattr(det, "labels", None) or [])
        nc = getattr(det, "num_classes", 0) or len(labels)
        return {
            "method": str(getattr(self, "recognition_method", "") or
                          vis_cfg.get("recognition_method") or "yolo_trained"),
            "name": str(getattr(det, "profile_name", "") or self.recognition_method),
            "weights_path": str(getattr(det, "weights_path", "") or ""),
            "num_classes": int(nc),
            "labels": labels,
            "ok": bool(getattr(det, "ok", False)),
            "error": str(getattr(det, "error", "") or ""),
            "active": bool(getattr(self.pipeline, "detector", None) is not None),
            "use_cv": bool(getattr(self.pipeline, "use_cv", True)),
            "available": available_detector_profiles(vis_cfg),
        }

    def set_recognition_method(self, method: str) -> dict:
        """Switch YOLO recognition profile at runtime (e.g. newly trained 37-class vs legacy 18-class)."""
        method = str(method or "").strip()
        if not method:
            return {"ok": False, "error": "recognition method required"}
        vis_cfg = self.cfg.setdefault("vision", {})
        try:
            prof = resolve_detector_profile(vis_cfg, method)
        except Exception as exc:  # noqa: BLE001
            return {"ok": False, "error": str(exc), "recognition": self._recognition_payload()}
        if not os.path.isfile(prof["weights_path"]):
            return {"ok": False, "error": "weights not found: %s" % prof["weights_path"],
                    "recognition": self._recognition_payload()}
        new_det = build_detector_from_config(vis_cfg, prof["method"])
        if not new_det.load():
            return {"ok": False, "error": new_det.error or "detector load failed",
                    "recognition": self._recognition_payload()}
        was_active = getattr(self.pipeline, "detector", None) is not None
        self.detector = new_det
        if was_active:
            self.pipeline.detector = new_det
        self.pipeline.objects = []
        tf = getattr(self.pipeline, "target_filter", None)
        if tf is not None:
            try:
                tf.reset()
                tf.reset_stats()
            except Exception:  # noqa: BLE001
                pass
        self.recognition_method = prof["method"]
        vis_cfg["recognition_method"] = prof["method"]
        vis_cfg["weights_path"] = prof["weights_path"]
        try:
            self.save_config()
        except Exception:  # noqa: BLE001
            pass
        self.log("切换识别方式: %s (%s), 类别=%d" % (prof["name"], prof["method"], len(new_det.labels)))
        return {"ok": True, "recognition": self._recognition_payload()}

    # ---- logging ----
    def log(self, msg: str) -> None:
        line = time.strftime("%H:%M:%S ") + str(msg)
        with self._logs_lock:
            self._logs.append(line)
            if len(self._logs) > MAX_LOGS:
                del self._logs[:len(self._logs) - MAX_LOGS]

    def logs(self, since: int = 0) -> list[str]:
        with self._logs_lock:
            if since <= 0:
                return list(self._logs)
            return list(self._logs[max(0, since):])

    # ---- config persistence ----
    def _relativize_paths(self, cfg: dict) -> dict:
        """Store workspace-internal paths relative so the config stays portable."""
        out = json.loads(json.dumps(cfg))
        root = ROOT.resolve()

        def conv(p):
            if not p or not isinstance(p, str):
                return p
            try:
                rel = Path(p).resolve().relative_to(root)
                return rel.as_posix()
            except (ValueError, OSError):
                return p

        if out.get("physics_profile"):
            out["physics_profile"] = conv(out["physics_profile"])
        md = out.get("map_data") or {}
        for k in ("ocr_aliases", "maps_dir", "map_base_dir"):
            if md.get(k):
                md[k] = conv(md[k])
        vis = out.get("vision") or {}
        if vis.get("weights_path"):
            vis["weights_path"] = conv(vis["weights_path"])
        return out

    def save_config(self) -> bool:
        """Persist cfg to cfg_path atomically (no-op when engine has no config file)."""
        if not self.cfg_path:
            return False
        try:
            p = Path(self.cfg_path)
            data = self._relativize_paths(self.cfg)
            tmp = p.with_suffix(p.suffix + ".tmp")
            tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            tmp.replace(p)
            return True
        except Exception as exc:  # noqa: BLE001
            self.last_error = "save_config: %r" % (exc,)
            self.log("保存配置失败: %r" % (exc,))
            return False

    # ---- lifecycle ----
    def start(self) -> dict:
        if self.running:
            return self.status()
        try:
            if self.actions is None:
                hid_cfg = self.cfg.get("hid") or {}
                hid = build_hid_client(self.cfg)
                hid.connect()
                self.actions = CharacterActions(hid, self.cfg.get("keys") or {},
                                                human_priority=bool(hid_cfg.get("human_priority", True)))
                self.actions.attach_human_listener()
            if self.combat is None:
                from combat.combat_engine import CombatEngine
                self.combat = CombatEngine(self.actions, self.cfg.get("combat") or {})
            if self.grabber is None:
                from kvm.shm_capture import KvmFrameGrabber
                shm_cfg = self.cfg.get("shm") or {}
                display = self.cfg.get("display") or {}
                self.grabber = KvmFrameGrabber(
                    shm_name=shm_cfg.get("name", "LocalKVM_Frame_v1"),
                    target_fps=float(shm_cfg.get("target_fps", 60)),
                    work_size=(int(display.get("work_width", 1280)),
                               int(display.get("work_height", 720))))
            if self.grabber is not None and hasattr(self.grabber, "set_paused"):
                try:
                    self.grabber.set_paused(False)
                except Exception:  # noqa: BLE001
                    pass
            if self.map_reader is None:
                md_cfg = self.cfg.get("map_data") or {}
                if md_cfg.get("maps_dir"):
                    from map_data.map_reader import MapReader
                    self.map_reader = MapReader(
                        md_cfg["maps_dir"], md_cfg.get("map_base_dir"),
                        aliases_path=md_cfg.get("ocr_aliases"),
                        threshold=float(md_cfg.get("match_threshold", 0.58)),
                        name_overrides=md_cfg.get("name_overrides"),
                        names_csv=md_cfg.get("map_names_csv"))
            if self.ocr_worker is None and self.map_reader is not None:
                from map_data.ocr_worker import OcrWorker
                self.ocr_worker = OcrWorker()
                self.ocr_worker.start()
                self._ocr_owned = True
            if self.grabber is not None and hasattr(self.grabber, "start"):
                self.grabber.start()
            if self._fsm_worker is None:
                from combat.fsm_worker import CombatFSMWorker
                self._fsm_worker = CombatFSMWorker(
                    self, ((self.cfg.get("combat") or {}).get("fsm_patrol") or {}))
            self.running = True
            self.last_error = ""
            self._map_ocr_job = None
            self._map_ocr_next = 0.0
            self._stop_event.clear()
            self._thread = threading.Thread(target=self.run_forever, name="RuntimeEngine", daemon=True)
            self._thread.start()
            if bool(((self.cfg.get("combat") or {}).get("fsm_patrol") or {}).get("enabled", False)):
                self.set_fsm_patrol(True)
            self.log("引擎已启动")
        except Exception as exc:  # noqa: BLE001
            self.last_error = repr(exc)
            self.running = False
            self.log("启动失败: %r" % (exc,))
        return self.status()

    def stop(self) -> dict:
        was_running = self.running
        self.running = False
        self._stop_event.set()
        if self._thread and self._thread.is_alive() and threading.current_thread() is not self._thread:
            self._thread.join(timeout=1.5)
        try:
            if self._fsm_worker is not None:
                try:
                    self._fsm_worker.stop()
                except Exception:  # noqa: BLE001
                    pass
            if self.grabber is not None and hasattr(self.grabber, "set_paused"):
                self.grabber.set_paused(False)
            self._override_paused = False
            if self.navigator is not None:
                self.navigator.reset_transient_on_resume(self.now_fn())
            if self.combat is not None:
                self.combat.reset_transient_on_resume(self.now_fn())
            if self.actions is not None:
                self.actions.release_all(bypass=True)
            if self.grabber is not None and hasattr(self.grabber, "stop"):
                self.grabber.stop()
            if self._ocr_owned and self.ocr_worker is not None:
                try:
                    self.ocr_worker.stop()
                except Exception:  # noqa: BLE001
                    pass
                self._ocr_owned = False
            if was_running:
                self.log("引擎已停止")
        except Exception as exc:  # noqa: BLE001
            self.last_error = repr(exc)
        self.mode = "idle"
        self._pending_patrol_mode = ""
        return self.status()

    # ---- override / human pause state ----
    @property
    def override_active(self) -> bool:
        if self.override_server is not None and getattr(self.override_server, "active", False):
            return True
        return bool(self.actions is not None and getattr(self.actions, "override_active", False))

    @property
    def override_game_type(self) -> str:
        return str(getattr(self.override_server, "game_type", "") or "") if self.override_server is not None else ""

    @property
    def override_phase(self) -> str:
        return str(getattr(self.override_server, "phase", "") or "") if self.override_server is not None else ""

    @property
    def override_started_at(self) -> float:
        return float(getattr(self.override_server, "started_at", 0.0) or 0.0) if self.override_server is not None else 0.0

    @property
    def human_paused(self) -> bool:
        return bool(self.actions is not None and getattr(self.actions, "human_paused", False))

    def _cancel_preview_locked(self) -> None:
        self._preview_until = 0.0
        self._preview_token = ""
        self._preview_jpeg = None
        self._preview_seq = -1

    # ---- capture crop (lock game window) ----
    @staticmethod
    def _sanitize_crop(norm) -> list[float] | None:
        if not isinstance(norm, (list, tuple)) or len(norm) != 4:
            return None
        try:
            vals = [float(v) for v in norm]
        except (TypeError, ValueError):
            return None
        if not all(math.isfinite(v) for v in vals):
            return None
        x1, y1, x2, y2 = vals
        if not (0.0 <= x1 < x2 <= 1.0 and 0.0 <= y1 < y2 <= 1.0):
            return None
        if (x2 - x1) < 0.05 or (y2 - y1) < 0.05:
            return None
        return [round(v, 4) for v in vals]

    def set_crop_norm(self, norm) -> list[float] | None:
        self.crop_norm = self._sanitize_crop(norm)
        self.cfg.setdefault("capture", {})["crop_norm"] = self.crop_norm
        tf = getattr(self.pipeline, "target_filter", None)
        if tf is not None:
            tf.reset()
        return self.crop_norm

    def crop_frame(self, frame):
        norm = self.crop_norm
        if not norm or frame is None:
            return frame
        fh, fw = frame.shape[:2]
        x1 = max(0, int(round(norm[0] * fw)))
        y1 = max(0, int(round(norm[1] * fh)))
        x2 = min(fw, int(round(norm[2] * fw)))
        y2 = min(fh, int(round(norm[3] * fh)))
        if x2 - x1 < 2 or y2 - y1 < 2:
            return frame
        return frame[y1:y2, x1:x2]

    # ---- auto locate game window by title text (冒险岛怀旧服) ----
    def _raw_frame_for_locate(self):
        grabber = self.grabber
        if grabber is None:
            return None
        fn = getattr(grabber, "get_raw_latest", None)
        res = fn() if callable(fn) else None
        if res is None:
            res = grabber.get_latest()
        return res

    def locate_game_window(self) -> dict:
        res = self._raw_frame_for_locate()
        if not res:
            raise ValueError("没有可用的实时画面，无法扫描窗口标题")
        frame, _meta = res
        loc = self.window_locator
        if loc is None:
            from vision.window_locator import GameWindowLocator
            loc = GameWindowLocator((self.cfg.get("capture") or {}).get("auto_locate") or {})
            self.window_locator = loc
        result = loc.locate(frame)
        if not result.ok:
            self.log("自动定位游戏窗口失败: %s" % result.reason)
            raise ValueError("未在左上角识别到窗口标题（冒险岛怀旧服）: %s" % result.reason)
        applied = self.set_crop_norm(list(result.crop_norm))
        self.save_config()
        self.log("自动定位游戏窗口成功: 标题=%s 置信度=%.2f 裁剪=%s" %
                 (result.text, result.score, applied))
        return {"crop_norm": applied, "text": result.text,
                "score": round(float(result.score), 3),
                "rect_px": list(result.rect_px) if result.rect_px else None}

    # ---- map loading / title OCR / minimap tracker ----
    # ---- custom box-selected character feature anchor (no-yellow-dot fallback) ----
    def _anchor_cfg(self) -> dict:
        return dict(self.cfg.get("character_anchor") or {})

    def _get_anchor(self):
        if self._anchor is None:
            from vision.character_anchor import CharacterAnchor
            acfg = self._anchor_cfg()
            self._anchor = CharacterAnchor(
                acfg.get("template_path", "data/character_anchor.png"),
                acfg.get("meta_path", "data/character_anchor.json"),
                threshold=float(acfg.get("threshold", 0.80)),
                runner_margin=float(acfg.get("runner_margin", 0.06)),
                default_exclude_rects_norm=acfg.get("exclude_rects_norm") or [])
        return self._anchor

    def _anchor_frame(self, game_frame):
        try:
            raw_fn = getattr(self.grabber, "get_raw_latest", None)
            raw_res = raw_fn() if callable(raw_fn) else None
            if raw_res:
                return self.crop_frame(raw_res[0])
        except Exception:  # noqa: BLE001
            pass
        return game_frame

    def anchor_status(self) -> dict:
        anchor = self._get_anchor()
        return anchor.status() if anchor is not None else {"configured": False}

    def capture_anchor_snapshot(self) -> dict:
        """Capture a native-resolution game-frame still used for framing the character feature."""
        full_frame = None
        if self.grabber is not None and hasattr(self.grabber, "get_latest"):
            try:
                latest = self.grabber.get_latest()
            except Exception:  # noqa: BLE001
                latest = None
            if latest:
                full_frame = latest[0]
        if full_frame is None:
            raise ValueError("当前没有可用的实时画面，请先启动运行/预览")
        game_frame = self._anchor_frame(full_frame)
        self._anchor_snapshot = game_frame.copy()
        gh, gw = game_frame.shape[:2]
        self.log("已截取游戏画面用于框选角色特征: %dx%d" % (gw, gh))
        return {"ok": True, "width": int(gw), "height": int(gh)}

    def anchor_snapshot_jpeg(self, quality: int = 82, max_width: int = 1100) -> bytes | None:
        if self._anchor_snapshot is None:
            try:
                self.capture_anchor_snapshot()
            except Exception:  # noqa: BLE001
                return None
        if self._anchor_snapshot is None:
            return None
        img = self._anchor_snapshot
        h, w = img.shape[:2]
        if max_width and w > max_width:
            scale = float(max_width) / float(w)
            img = cv2.resize(img, (int(max_width), max(1, int(round(h * scale)))),
                             interpolation=cv2.INTER_AREA)
        return self._encode_jpeg(img, int(quality))

    def save_character_anchor(self, rect_norm, standard: str = "auto") -> dict:
        """rect_norm is [x1,y1,x2,y2] normalized in the preview frame (full work frame)."""
        if not isinstance(rect_norm, (list, tuple)) or len(rect_norm) != 4:
            raise ValueError("rect_norm 需要 [x1,y1,x2,y2]")
        try:
            vals = [float(v) for v in rect_norm]
        except (TypeError, ValueError) as exc:
            raise ValueError("rect_norm 必须是数字") from exc
        if any(math.isnan(v) or math.isinf(v) for v in vals):
            raise ValueError("rect_norm 含非法数值")
        x1, x2 = sorted((max(0.0, min(1.0, vals[0])), max(0.0, min(1.0, vals[2]))))
        y1, y2 = sorted((max(0.0, min(1.0, vals[1])), max(0.0, min(1.0, vals[3]))))
        # preview normalized -> game frame normalized (undo capture crop_norm)
        crop = self.cfg.get("capture", {}).get("crop_norm")
        if isinstance(crop, (list, tuple)) and len(crop) == 4:
            cx1, cy1, cx2, cy2 = [float(v) for v in crop]
            if cx2 - cx1 < 1e-4 or cy2 - cy1 < 1e-4:
                raise ValueError("当前窗口裁剪无效")
            gx1 = (x1 - cx1) / (cx2 - cx1)
            gx2 = (x2 - cx1) / (cx2 - cx1)
            gy1 = (y1 - cy1) / (cy2 - cy1)
            gy2 = (y2 - cy1) / (cy2 - cy1)
        else:
            gx1, gy1, gx2, gy2 = x1, y1, x2, y2
        gx1, gx2 = max(0.0, min(1.0, gx1)), max(0.0, min(1.0, gx2))
        gy1, gy2 = max(0.0, min(1.0, gy1)), max(0.0, min(1.0, gy2))
        if gx2 - gx1 < 0.002 or gy2 - gy1 < 0.002:
            raise ValueError("框选区域需位于游戏窗口内且不能过小")
        full_frame = None
        if self.grabber is not None and hasattr(self.grabber, "get_latest"):
            latest = self.grabber.get_latest()
            if latest:
                full_frame = latest[0]
        if self._anchor_snapshot is not None:
            game_frame = self._anchor_snapshot
        else:
            if full_frame is None:
                raise ValueError("当前没有可用的实时画面，请先开启预览/启动运行")
            game_frame = self._anchor_frame(full_frame)
        fh, fw = game_frame.shape[:2]
        px = int(round(gx1 * fw))
        py = int(round(gy1 * fh))
        pw = max(1, int(round((gx2 - gx1) * fw)))
        ph = max(1, int(round((gy2 - gy1) * fh)))
        std = str(standard or "auto").strip().lower()
        if std not in ("auto", "nameplate", "fullbody"):
            raise ValueError("未知识别标准: %s" % standard)
        if std == "auto":
            std = "nameplate" if (ph <= 50 or (pw / max(1.0, float(ph))) >= 1.8) else "fullbody"
        if std == "nameplate":
            feet_px = (px + pw / 2.0, float(py))
        else:
            feet_px = (px + pw / 2.0, float(py + max(0, ph - 45)))
        anchor = self._get_anchor()
        status = anchor.calibrate(game_frame, (px, py, pw, ph), feet_px=feet_px, extra_meta={
            "crop_norm": list(crop) if isinstance(crop, (list, tuple)) else None,
            "map_id": self.map_id,
            "standard": std,
        })
        self._anchor_snapshot = None
        self.character_anchor_detected = False
        self.character_anchor_used = False
        self.character_anchor_screen = None
        self.character_anchor_bbox = None
        self._anchor_next = 0.0
        self.log("已保存自定义角色特征模板: %dx%d 像素，画面 %dx%d，识别标准=%s" % (pw, ph, fw, fh, std))
        return {"ok": True, "status": status, "standard": std}

    def compare_localization(self) -> dict:
        """Run yellow-dot, simulated no-yellow-dot and feature-anchor recognition together."""
        full_frame = None
        if self.grabber is not None and hasattr(self.grabber, "get_latest"):
            try:
                latest = self.grabber.get_latest()
            except Exception:  # noqa: BLE001
                latest = None
            if latest:
                full_frame = latest[0]
        if full_frame is None:
            raise ValueError("当前没有可用的实时画面")
        game_frame = self.crop_frame(full_frame)
        raw_fn = getattr(self.grabber, "get_raw_latest", None)
        mini_frame = game_frame
        if callable(raw_fn):
            try:
                raw_res = raw_fn()
            except Exception:  # noqa: BLE001
                raw_res = None
            if raw_res:
                mini_frame = self.crop_frame(raw_res[0])
        if self.tracker is None:
            raise ValueError("小地图定位尚未就绪（请先识别/加载地图）")
        gh, gw = mini_frame.shape[:2]
        mini_cfg = self.cfg.get("minimap") or {}
        rect = mini_cfg.get("rect_norm")
        roi = None
        if isinstance(rect, (list, tuple)) and len(rect) == 4:
            rx, ry, rw_, rh_ = [float(v) for v in rect]
            mx1, my1 = max(0, int(rx * gw)), max(0, int(ry * gh))
            mx2, my2 = min(gw, int((rx + rw_) * gw)), min(gh, int((ry + rh_) * gh))
            if mx2 > mx1 and my2 > my1:
                roi = mini_frame[my1:my2, mx1:mx2]
        else:
            box = self._minimap_box
            if box is None:
                try:
                    from map_data.minimap_tracker import find_minimap_inner_box
                    box = find_minimap_inner_box(mini_frame)
                except Exception:  # noqa: BLE001
                    box = None
            if box is not None:
                bx, by, bw_, bh_ = box
                mx1, my1 = max(0, int(bx)), max(0, int(by))
                mx2, my2 = min(gw, int(bx + bw_)), min(gh, int(by + bh_))
                if mx2 > mx1 and my2 > my1:
                    roi = mini_frame[my1:my2, mx1:mx2]
        if roi is None or roi.size == 0:
            raise ValueError("小地图内框未找到")
        yellow_res = self.tracker.localizer.locate(roi)
        # simulate "no yellow dot": erase yellow-ish pixels then localize again
        no_roi = roi.copy()
        hsv = cv2.cvtColor(no_roi, cv2.COLOR_BGR2HSV)
        ymask = cv2.inRange(hsv, np.array([18, 70, 140], np.uint8),
                            np.array([42, 255, 255], np.uint8))
        if cv2.countNonZero(ymask) > 0:
            no_roi[ymask > 0] = (30, 30, 30)
        no_res = self.tracker.localizer.locate(no_roi)
        held_x, held_y = self.tracker.position
        # feature anchor channel
        anchor = self._get_anchor()
        feat: dict
        if anchor is not None and anchor.configured:
            aframe = self._anchor_frame(full_frame)
            fh, fw = aframe.shape[:2]
            res = anchor.detect(aframe, exclude_rects_norm=self._anchor_cfg().get("exclude_rects_norm"))
            if res:
                fx, fy = res["screen"]
                feat = {"configured": True, "detected": True,
                        "screen": [round(float(fx), 1), round(float(fy), 1)],
                        "screen_norm": [round(float(fx) / fw, 4), round(float(fy) / fh, 4)],
                        "bbox": res.get("bbox"),
                        "score": round(float(res.get("score") or 0.0), 4),
                        "standard": anchor.meta.get("standard", "auto"),
                        "frame_size": [int(fw), int(fh)]}
            else:
                feat = {"configured": True, "detected": False}
        else:
            feat = {"configured": False, "detected": False}
        feet = float(mini_cfg.get("feet_offset", 56.0))
        yellow = {
            "found": bool(yellow_res.found),
            "norm_pos": [round(float(yellow_res.norm_pos[0]), 4), round(float(yellow_res.norm_pos[1]), 4)],
            "world_raw": [round(float(yellow_res.wx), 1), round(float(yellow_res.wy), 1)],
            "scrolled": bool(yellow_res.scrolled),
            "confidence": round(float(yellow_res.confidence), 3),
            "template_used": bool(yellow_res.template_used),
        }
        held_world = [round(float(held_x), 1), round(float(held_y), 1)]
        no_yellow = {
            "masked_found": bool(no_res.found),
            "held_world": held_world,
            "held_snapped": [round(float(self.wx), 1), round(float(self.wy), 1)],
            "fallback_source": "character_anchor" if feat.get("detected") else "none",
        }
        hold_delta = [round(held_world[0] - yellow["world_raw"][0], 2),
                      round(held_world[1] - yellow["world_raw"][1], 2)]
        # horizontal world coord is Kalman-filtered: allow up to one minimap quantization step
        step_world = float(getattr(yellow_res, "measurement_step_x", 0.0) or 0.0)
        hold_tol = round(max(2.0, step_world), 2)
        geometry = None
        if yellow["found"] and feat.get("detected"):
            fx, fy = feat["screen"]
            foot_world_y = float(yellow_res.wy) + feet
            cam_x = float(yellow_res.wx) - fx
            cam_y = foot_world_y - fy
            meta = self.tracker.meta
            xmin, xmax = -float(meta.center_x), float(meta.width) - float(meta.center_x)
            ymin, ymax = -float(meta.center_y), float(meta.height) - float(meta.center_y)
            cam_ok = bool(xmin <= cam_x <= xmax and ymin <= cam_y <= ymax)
            geometry = {
                "implied_camera": [round(cam_x, 1), round(cam_y, 1)],
                "camera_in_map_bounds": cam_ok,
                "yellow_minimap_norm": yellow["norm_pos"],
                "feature_screen_norm": feat["screen_norm"],
            }
        unified = bool(yellow["found"] and abs(hold_delta[0]) <= hold_tol
                       and abs(hold_delta[1]) <= hold_tol
                       and feat.get("detected") and geometry and geometry["camera_in_map_bounds"])
        out = {"ok": True, "map_id": self.map_id, "map_name": self.map_name,
               "yellow_dot": yellow, "no_yellow": no_yellow, "feature": feat,
               "hold_delta": hold_delta, "hold_tolerance": hold_tol,
               "geometry": geometry, "unified": unified}
        self.log("三者识别校验: 黄点=%s 无黄点保持Δ=%s 特征=%s 统一=%s" % (
            yellow["world_raw"], hold_delta,
            feat.get("screen") if feat.get("detected") else "未检测",
            "是" if unified else "否"))
        return out

    def clear_character_anchor(self) -> dict:
        anchor = self._get_anchor()
        if anchor is not None:
            anchor.clear()
        self.character_anchor_detected = False
        self.character_anchor_used = False
        self.character_anchor_screen = None
        self.character_anchor_score = 0.0
        self.character_anchor_bbox = None
        self.localization_source = "minimap" if self.tracker_found else "none"
        self.log("已清除自定义角色特征模板")
        return {"ok": True, "status": self.anchor_status()}

    def _tick_character_anchor(self, game_frame, now: float) -> None:
        anchor = self._get_anchor()
        if anchor is None or not anchor.configured:
            self.character_anchor_detected = False
            self.character_anchor_used = False
            self.character_anchor_screen = None
            self.localization_source = "minimap" if self.tracker_found else "none"
            return
        acfg = self._anchor_cfg()
        hz = max(1.0, float(acfg.get("detect_hz", 8.0)))
        if now >= self._anchor_next:
            self._anchor_next = now + 1.0 / hz
            aframe = self._anchor_frame(game_frame)
            res = anchor.detect(aframe, exclude_rects_norm=acfg.get("exclude_rects_norm"))
            if res:
                self.character_anchor_detected = True
                self.character_anchor_screen = res.get("screen")
                self.character_anchor_score = float(res.get("score") or 0.0)
                self.character_anchor_bbox = res.get("bbox")
            else:
                self.character_anchor_detected = False
                self.character_anchor_screen = None
                self.character_anchor_score = 0.0
                self.character_anchor_bbox = None
        if self.tracker_found:
            self.localization_source = "minimap"
            self.character_anchor_used = False
        elif self.character_anchor_detected:
            self.localization_source = "character_anchor"
            self.character_anchor_used = True
        else:
            self.localization_source = "none"
            self.character_anchor_used = False

    def _name_overrides(self) -> dict[int, str]:
        raw = (self.cfg.get("map_data") or {}).get("name_overrides") or {}
        out: dict[int, str] = {}
        if isinstance(raw, dict):
            for k, v in raw.items():
                try:
                    out[int(k)] = str(v)
                except (TypeError, ValueError):
                    continue
        return out

    def _setup_tracker(self, md) -> None:
        self.tracker = None
        self.map_tracker_available = False
        self.tracker_found = False
        self.tracker_scrolled = False
        self.tracker_norm_pos = (0.0, 0.0)
        self.tracker_other_players = []
        self.tracker_portals = []
        self._overlay_other_players = []
        self._overlay_portals = []
        self._tracker_roi_wh = (0, 0)
        self.minimap_box_norm = None
        self.raw_position = [0.0, 0.0]
        self.position_snap = "none"
        self._minimap_box = None
        self._minimap_box_next = 0.0
        self._tracker_next = 0.0
        self._tracker_last_now = 0.0
        if md is None or getattr(md, "minimap", None) is None:
            return
        from map_data.minimap_tracker import MiniMapTracker
        walk_speed = 125.0
        obs_lag = 0.115
        if self.physics is not None:
            walk_speed = float(self.physics.walk_speed)
            obs_lag = float(self.physics.obs_lag_sec)
        else:
            prof_path = self.cfg.get("physics_profile")
            if prof_path:
                try:
                    with open(prof_path, "r", encoding="utf-8-sig") as fh:
                        prof = json.load(fh)
                    walk_speed = float(prof.get("walk_speed", walk_speed))
                    obs_lag = float(prof.get("obs_lag_sec", obs_lag))
                except Exception:  # noqa: BLE001
                    pass
        pct = float((self.cfg.get("physics") or {}).get("character_speed_pct", 100.0) or 100.0)
        v_max = walk_speed * max(1.0, pct) / 100.0
        if self.physics is not None:
            try:
                v_max = float(self.physics.walk_speed_at(pct))
            except Exception:  # noqa: BLE001
                pass
        self.tracker = MiniMapTracker(meta=md.minimap, canvas_bgr=getattr(md, "canvas", None),
                                      walk_speed=v_max, obs_lag_sec=obs_lag)
        self.map_tracker_available = True
        if getattr(md, "canvas", None) is None:
            self.log("小地图定位已就绪（缺完整画布，使用视口线性兜底）: %s" % (md.name or md.map_id))
        else:
            cvs = md.canvas
            self.log("小地图定位已就绪（含完整画布 %dx%d）: %s" % (cvs.shape[1], cvs.shape[0], md.name or md.map_id))

    def _refresh_topology(self) -> None:
        """Build/load doc04 topology graph for the active map (never breaks map loading)."""
        try:
            if self.topology_service is None:
                from navigation.topology_service import TopologyService
                self.topology_service = TopologyService(self.cfg)
            entry = self.topology_service.get_graph(self.map_id, self.map_name)
            self.topology_entry = entry
            self.topology_error = str(entry.get("error", "") or "")
            s = entry.get("summary") or {}
            self.log("拓扑图就绪: %s 平台=%d 绳梯=%d/%d 边=%d 强连通=%s 缓存=%s" % (
                self.map_name, s.get("platforms", 0), s.get("ropes_bound", 0), s.get("ropes", 0),
                s.get("edges", 0), s.get("strongly_connected"), entry.get("cache_hit")))
            # 轨迹自校准器：切换地图前先强制落盘旧图待保存校准
            if self.calibrator is not None:
                try:
                    self.calibrator.flush(force=True)
                    self.calibrator.clear_motion_context()
                except Exception:  # noqa: BLE001
                    pass
            # 绑定当前 topology.json（初稿/缓存）与真实 wx/wy 轨迹
            self.calibrator = None
            self._cal_prev_t = None
            if entry.get("custom"):
                self.log("自定义拓扑已生效: %s 平台=%d 绳梯=%d/%d 边=%d 强连通=%s" % (
                    self.map_name, s.get("platforms", 0), s.get("ropes_bound", 0),
                    s.get("ropes", 0), s.get("edges", 0), s.get("strongly_connected")))
                return
            try:
                from navigation.topology_calibrator import TopologyCalibrator
                nav_cfg = self.cfg.get("navigation") or {}
                cal_cfg = dict(nav_cfg.get("calibration") or {})
                cal_cfg.setdefault("feet_offset", float((self.cfg.get("minimap") or {}).get("feet_offset", 56.0)))
                cal_cfg.setdefault("cliff_margin_px", float(nav_cfg.get("cliff_margin_px", 12.0)))
                self.calibrator = TopologyCalibrator(
                    entry["graph"], topology_path=entry.get("cache_path"),
                    cfg=cal_cfg, log_fn=self.log)
                st = self.calibrator.status()
                self.log("拓扑自校准就绪: auto=%s record=%s backup=%s" % (
                    st.get("auto_enabled"), st.get("record_mode"), st.get("backup_available")))
            except Exception as exc:  # noqa: BLE001
                self.calibrator = None
                self.log("拓扑自校准初始化失败: %r" % (exc,))
        except Exception as exc:  # noqa: BLE001
            self.topology_entry = None
            self.calibrator = None
            self.topology_error = repr(exc)
            self.log("拓扑图构建失败: %r" % (exc,))

    def _topology_payload(self) -> dict:
        entry = getattr(self, "topology_entry", None)
        if entry is None or int(entry["graph"].map_id) != int(self.map_id):
            return {"available": False, "map_id": int(self.map_id), "map_name": self.map_name,
                    "error": self.topology_error or "topology not built"}
        g = entry["graph"]
        cur = self.topology_service.platform_at(g, float(self.wx), float(self.wy))
        payload = dict(entry.get("summary") or {})
        payload.update({
            "available": True,
            "custom": bool(entry.get("custom")),
            "cache_hit": bool(entry.get("cache_hit")),
            "cache_path": str(entry.get("cache_path", "")),
            "error": str(entry.get("error", "") or self.topology_error or ""),
            "current_platform": cur,
        })
        return payload

    # ---- 自定义拓扑编辑器 ----
    def _ensure_topology_service(self):
        if self.topology_service is None:
            from navigation.topology_service import TopologyService
            self.topology_service = TopologyService(self.cfg)
        return self.topology_service

    def _custom_payload_for(self, map_id: int, map_name: str = "", blank: bool = False) -> dict:
        from navigation.custom_topology import (
            empty_doc, doc_from_graph, build_custom_graph, payload_from_graph,
        )
        svc = self._ensure_topology_service()
        mid = int(map_id or 0)
        store = svc.custom_store
        doc = store.load(mid) if (mid > 0 and not blank) else None
        exists = doc is not None
        source = "saved"
        if not exists:
            if blank or mid <= 0:
                doc = empty_doc(mid, map_name)
                source = "blank"
            else:
                graph = None
                cur_mid = int(self.map_id or 0)
                if mid == cur_mid:
                    entry = self.topology_entry if isinstance(self.topology_entry, dict) else None
                    g = entry.get("graph") if entry else None
                    if g is not None and len(getattr(g, "nodes", [])) > 0:
                        graph = g
                        map_name = map_name or self.map_name
                if graph is None:
                    try:
                        e = svc.get_graph(mid, map_name)
                        g = e.get("graph") if isinstance(e, dict) else None
                        if g is not None and not e.get("custom") and len(getattr(g, "nodes", [])) > 0:
                            graph = g
                            if not map_name:
                                map_name = (e.get("summary") or {}).get("map_name") or g.map_name
                    except Exception:  # noqa: BLE001
                        graph = None
                if graph is not None and len(getattr(graph, "nodes", [])) > 0:
                    doc = doc_from_graph(graph, mid, map_name or graph.map_name)
                    source = "current" if mid == cur_mid else "auto_map"
                else:
                    doc = empty_doc(mid, map_name)
                    source = "blank"
        graph = build_custom_graph(doc)
        summary = svc._build_summary(graph)
        active = bool(isinstance(self.topology_entry, dict) and self.topology_entry.get("custom")
                      and int(self.map_id or 0) == mid)
        nav_cfg = self.cfg.get("navigation") or {}
        cliff = float(nav_cfg.get("cliff_margin_px", 12.0))
        out = payload_from_graph(
            graph, doc, summary, exists=exists, active=active, source=source,
            custom_path=(store.path(mid) if exists else ""), cliff_margin=cliff)
        out["ok"] = True
        out["current_map_id"] = int(self.map_id or 0)
        return out

    def get_custom_topology(self, map_id=None, blank: bool = False, map_name: str = "") -> dict:
        if map_id is None or map_id == "":
            mid = int(self.map_id or 0)
        else:
            if isinstance(map_id, bool):
                raise ValueError("地图编号无效")
            try:
                mid = int(map_id)
            except (TypeError, ValueError) as exc:
                raise ValueError("地图编号必须是整数") from exc
        if mid < 0:
            raise ValueError("地图编号无效")
        if not map_name and mid == int(self.map_id or 0):
            map_name = self.map_name
        return self._custom_payload_for(mid, str(map_name or ""), blank=bool(blank))

    def save_custom_topology(self, payload: dict) -> dict:
        from navigation.custom_topology import normalize_doc
        if not isinstance(payload, dict):
            raise ValueError("拓扑数据格式错误")
        activate = bool(payload.get("activate", False))
        doc = normalize_doc(payload)
        mid = int(doc["map_id"])
        if mid <= 0:
            return {"ok": False, "error": "请先填写有效的地图编号再保存"}
        svc = self._ensure_topology_service()
        store = svc.custom_store
        path = store.save(doc)
        svc.invalidate(mid)
        entry = svc.get_graph(mid, doc.get("map_name", ""))
        sm = entry.get("summary") or {}
        msg = "自定义拓扑已保存: 地图 %s (%d) 平台=%d 绳索=%d/%d 航线=%d 强连通=%s" % (
            doc.get("map_name") or str(mid), mid, sm.get("platforms", 0),
            sm.get("ropes_bound", 0), sm.get("ropes", 0), sm.get("edges", 0),
            sm.get("strongly_connected"))
        fsm_restart = False
        if activate:
            res = self.activate_custom_topology(mid)
            if not res.get("ok"):
                return res
            res["saved"] = True
            res["path"] = path
            res["message"] = msg
            return res
        if mid == int(self.map_id or 0):
            fsm_running = bool(self._fsm_worker is not None and self._fsm_worker.running
                               and self.patrol_mode == "full_map")
            if fsm_running:
                fsm_restart = True
                self.log("自定义拓扑已保存；当前全图巡逻仍使用旧拓扑，请停止后重新启动脚本")
            else:
                self._refresh_topology()
        payload_out = self._custom_payload_for(mid, doc.get("map_name", ""))
        payload_out["saved"] = True
        payload_out["path"] = path
        payload_out["message"] = msg
        payload_out["fsm_restart_required"] = fsm_restart
        self.log(msg)
        return payload_out

    def activate_custom_topology(self, map_id=None) -> dict:
        svc = self._ensure_topology_service()
        if map_id is None or map_id == "":
            mid = int(self.map_id or 0)
        else:
            if isinstance(map_id, bool):
                raise ValueError("地图编号无效")
            try:
                mid = int(map_id)
            except (TypeError, ValueError) as exc:
                raise ValueError("地图编号必须是整数") from exc
        if mid <= 0:
            return {"ok": False, "error": "地图编号无效"}
        store = svc.custom_store
        doc = store.load(mid)
        if doc is None:
            return {"ok": False, "error": "该地图还没有保存自定义拓扑，请先保存"}
        if not doc.get("platforms"):
            return {"ok": False, "error": "自定义拓扑没有任何平台，无法应用"}
        # 切换拓扑前先停止旧地图巡逻，避免继续使用旧图对象
        if self.patrol_mode != "off":
            try:
                self.set_patrol_mode("off")
            except Exception:  # noqa: BLE001
                pass
        elif self._fsm_worker is not None and self._fsm_worker.running:
            try:
                self._fsm_worker.stop()
            except Exception:  # noqa: BLE001
                pass
        map_loaded = False
        note = ""
        if int(self.map_id or 0) == mid and self.map_data is not None:
            map_loaded = True
            if doc.get("map_name"):
                self.map_name = str(doc["map_name"])
        else:
            md_cfg = self.cfg.get("map_data") or {}
            try:
                if not md_cfg.get("maps_dir"):
                    raise FileNotFoundError("map_data.maps_dir 未配置")
                from map_data.map_loader import load_map
                md = load_map(mid, md_cfg["maps_dir"], md_cfg.get("map_base_dir"),
                              name_overrides=self._name_overrides() or None,
                              minimap_dir=md_cfg.get("minimap_dir"),
                              names_csv=md_cfg.get("map_names_csv"))
                self.map_data = md
                self.map_id = mid
                self.map_name = str(doc.get("map_name") or md.name or mid)
                self.tracker = None
                self.map_tracker_available = False
                self.map_tracker_error = ""
                self._setup_tracker(md)
                map_loaded = True
            except Exception as exc:  # noqa: BLE001
                self.map_data = None
                self.map_id = mid
                self.map_name = str(doc.get("map_name") or mid)
                self.tracker = None
                self.map_tracker_available = False
                self.map_tracker_error = ""
                self.wx = 0.0
                self.wy = 0.0
                self.raw_position = [0.0, 0.0]
                self.localization_source = "none"
                note = "未找到系统地图数据(%r)，仅加载自定义拓扑；小地图黄点定位不可用" % (exc,)
        self._refresh_topology()
        s = (self.topology_entry or {}).get("summary") or {}
        self.log("自定义拓扑已应用: %s (%d) 平台=%d 边=%d 强连通=%s" % (
            self.map_name, self.map_id, s.get("platforms", 0),
            s.get("edges", 0), s.get("strongly_connected")))
        if note:
            self.log(note)
        if self.running:
            self._resume_pending_patrol()
        out = self._custom_payload_for(mid, self.map_name)
        out["activated"] = True
        out["map_loaded"] = bool(map_loaded)
        out["note"] = note
        return out

    def delete_custom_topology(self, map_id=None) -> dict:
        svc = self._ensure_topology_service()
        if map_id is None or map_id == "":
            mid = int(self.map_id or 0)
        else:
            if isinstance(map_id, bool):
                raise ValueError("地图编号无效")
            try:
                mid = int(map_id)
            except (TypeError, ValueError) as exc:
                raise ValueError("地图编号必须是整数") from exc
        if mid <= 0:
            return {"ok": False, "error": "地图编号无效"}
        store = svc.custom_store
        removed = store.delete(mid)
        svc.invalidate(mid)
        if int(self.map_id or 0) == mid:
            if self.patrol_mode != "off":
                try:
                    self.set_patrol_mode("off")
                except Exception:  # noqa: BLE001
                    pass
            self._refresh_topology()
        out = self._custom_payload_for(mid, self.map_name if int(self.map_id or 0) == mid else "")
        out["deleted"] = bool(removed)
        out["message"] = "已删除自定义拓扑，恢复系统自动拓扑" if removed else "该地图没有自定义拓扑文件"
        self.log(out["message"])
        return out

    def plan_topology_route(self, goal_pid=None, goal_x=None, goal_y=None) -> dict:
        entry = getattr(self, "topology_entry", None)
        if entry is None or self.topology_service is None:
            return {"ok": False, "error": self.topology_error or "topology not built", "steps": []}
        try:
            if goal_pid is not None and not isinstance(goal_pid, bool):
                goal_pid = int(goal_pid)
            if goal_x is not None:
                goal_x = float(goal_x)
            if goal_y is not None:
                goal_y = float(goal_y)
        except (TypeError, ValueError) as exc:
            raise ValueError("invalid route goal: %s" % exc)
        if goal_pid is None and goal_x is None:
            raise ValueError("goal_pid or goal_x required")
        res = self.topology_service.plan(entry["graph"], float(self.wx), float(self.wy),
                                         goal_pid=goal_pid, goal_x=goal_x, goal_y=goal_y)
        res["current_platform"] = self.topology_service.platform_at(entry["graph"], float(self.wx), float(self.wy))
        return res

    def world_topology_route(self, target_map_id) -> dict:
        if isinstance(target_map_id, bool) or target_map_id is None:
            raise ValueError("target_map_id required")
        try:
            target = int(target_map_id)
        except (TypeError, ValueError):
            raise ValueError("target_map_id must be int")
        if self.topology_service is None:
            from navigation.topology_service import TopologyService
            self.topology_service = TopologyService(self.cfg)
        return self.topology_service.world_route(int(self.map_id), target)

    def _raw_crop_dims(self) -> tuple[float, float] | None:
        """当前实际原始采集帧裁剪后的像素尺寸（本机窗口模式会随目标电脑窗口分辨率变化）。"""
        rw, rh = (self.raw_capture_size or [0, 0])[:2]
        if not rw or not rh:
            return None
        cn = self.crop_norm or [0.0, 0.0, 1.0, 1.0]
        cw = float(rw) * max(1e-4, float(cn[2]) - float(cn[0]))
        ch = float(rh) * max(1e-4, float(cn[3]) - float(cn[1]))
        if cw <= 1.0 or ch <= 1.0:
            return None
        return cw, ch

    def _combat_world_objects(self, objects, game_frame):
        """Convert screen-space detections to player-relative world coords for combat/walking decisions."""
        feet = float((self.cfg.get("minimap") or {}).get("feet_offset", 56.0))
        screen = getattr(self, "character_anchor_screen", None)
        try:
            anchor = self._get_anchor()
        except Exception:  # noqa: BLE001
            anchor = None
        meta = getattr(anchor, "meta", None) or {}
        af = meta.get("frame_size") or []
        if not getattr(self, "character_anchor_detected", False) or not screen:
            return objects, float(self.wy)   # legacy fallback: no calibrated transform available
        if not objects:
            return [], float(self.wy) + feet
        fh, fw = game_frame.shape[:2]
        # 角色锚点与怪物检测都在当前电脑的真实采集分辨率下；不能使用校准机保存的旧分辨率做换算，
        # 否则别的电脑本机窗口分辨率不同会导致角色/怪物相对位置缩放误差，攻击距离判定偏移。
        cur = self._raw_crop_dims()
        if cur is not None:
            cur_w, cur_h = cur
        elif len(af) >= 2 and af[0] and af[1]:
            cur_w, cur_h = float(af[1]), float(af[0])
        else:
            return objects, float(self.wy)
        scale_x = cur_w / max(1.0, float(fw))
        scale_y = cur_h / max(1.0, float(fh))
        fx_native, fy_native = float(screen[0]), float(screen[1])
        px_work = fx_native / scale_x
        py_work = fy_native / scale_y
        std = str(meta.get("standard") or "auto")
        if std == "nameplate":
            py_work += float((self.cfg.get("minimap") or {}).get("nameplate_to_feet_px", 0.0))
        py_feet = float(self.wy) + feet
        out = []
        for o in objects:
            dx = (float(o.cx) - px_work) * scale_x
            dy = (float(o.y2) - py_work) * scale_y
            w = max(1.0, float(o.width) * scale_x)
            h = max(1.0, float(o.height) * scale_y)
            wx = float(self.wx) + dx
            wy = py_feet + dy
            out.append(TrackedObject(
                id=int(o.id), x1=wx - w / 2.0, y1=wy - h, x2=wx + w / 2.0, y2=wy,
                conf=float(o.conf), source=str(o.source), label=str(o.label),
                age=int(o.age), first_seen=float(o.first_seen)))
        return out, py_feet

    def _infer_climb_rope(self, raw_wx: float, raw_wy: float, feet_offset: float):
        """Treat raw position as on a rope when no platform lies under the feet and a rope span matches."""
        if self.map_data is None:
            return None, None
        feet_y = float(raw_wy) + float(feet_offset)
        for fh in getattr(self.map_data, "footholds", []):
            try:
                surface_y = fh.y_at(float(raw_wx))
            except Exception:  # noqa: BLE001
                continue
            if surface_y is not None and abs(float(surface_y) - feet_y) <= 40.0:
                return None, None
        for r in getattr(self.map_data, "ropes", []):
            top, bottom = min(float(r.y1), float(r.y2)), max(float(r.y1), float(r.y2))
            if abs(float(r.x) - float(raw_wx)) <= 12.0 and top - 20.0 <= float(raw_wy) <= bottom + 10.0:
                return r, int(r.id)
        return None, None

    def apply_map_data(self, map_id: int, source: str = "ui", title: str = "",
                       ocr_score: float = 0.0) -> dict:
        from map_data.map_loader import load_map
        md_cfg = self.cfg.get("map_data") or {}
        maps_dir = md_cfg.get("maps_dir")
        if not maps_dir:
            raise ValueError("map_data.maps_dir not configured")
        overrides = self._name_overrides()
        md = load_map(int(map_id), maps_dir, md_cfg.get("map_base_dir"),
                      name_overrides=overrides or None,
                      minimap_dir=md_cfg.get("minimap_dir"),
                      names_csv=md_cfg.get("map_names_csv"))
        if not md.name and int(map_id) in overrides:
            md.name = overrides[int(map_id)]
        self.map_data = md
        self.map_id = int(map_id)
        self.map_name = md.name or str(map_id)
        if title:
            self.map_ocr_text = title
            self.map_ocr_score = float(ocr_score)
            self.map_ocr_source = source
        self._setup_tracker(md)
        self._refresh_topology()
        if source == "ocr":
            self.log("识别地图标题: %r -> %s (%d)" % (title, self.map_name, self.map_id))
        else:
            self.log("加载地图: %s (%d)" % (self.map_name, self.map_id))
        self._resume_pending_patrol()
        return {"map_id": self.map_id, "name": self.map_name,
                "footholds": len(md.footholds), "ropes": len(md.ropes),
                "portals": len(md.portals), "mobs": len(md.mobs),
                "is_town": bool(getattr(md, "is_town", False)),
                "tracker_available": bool(self.map_tracker_available)}

    def _resume_pending_patrol(self) -> None:
        """地图就绪后自动启动此前挂起的打怪模式（如全图巡逻等待自动识别地图）。"""
        pending = str(self._pending_patrol_mode or "")
        if not pending or not self.running:
            return
        self._pending_patrol_mode = ""
        label = {"full_map": "全图巡逻", "platform": "本平台打怪",
                 "stationary": "原地打怪"}.get(pending, pending)
        self.log("地图已就绪，自动启动打怪模式: %s" % label)
        res = self.set_patrol_mode(pending)
        if not res.get("ok"):
            self.log("挂起的打怪模式启动失败: %s" % (res.get("error") or "未知错误"))

    def _capture_minimap_roi_sample(self, game_frame) -> None:
        """缓存最近一次小地图内框图像，用于地图标题歧义时按画布相关性消歧。"""
        if self._last_minimap_roi is not None:
            return
        mini_frame = game_frame
        try:
            raw_fn = getattr(self.grabber, "get_raw_latest", None)
            raw_res = raw_fn() if callable(raw_fn) else None
            if raw_res:
                mini_frame = self.crop_frame(raw_res[0])
        except Exception:  # noqa: BLE001
            mini_frame = game_frame
        if mini_frame is None or getattr(mini_frame, "size", 0) == 0:
            return
        gh, gw = mini_frame.shape[:2]
        mini_cfg = self.cfg.get("minimap") or {}
        rect = mini_cfg.get("rect_norm")
        roi = None
        if isinstance(rect, (list, tuple)) and len(rect) == 4:
            rx, ry, rw_, rh_ = [float(v) for v in rect]
            mx1, my1 = max(0, int(rx * gw)), max(0, int(ry * gh))
            mx2, my2 = min(gw, int((rx + rw_) * gw)), min(gh, int((ry + rh_) * gh))
            if mx2 > mx1 and my2 > my1:
                roi = mini_frame[my1:my2, mx1:mx2]
        else:
            if self._minimap_box is None:
                try:
                    from map_data.minimap_tracker import find_minimap_inner_box
                    self._minimap_box = find_minimap_inner_box(mini_frame)
                except Exception:  # noqa: BLE001
                    self._minimap_box = None
            if self._minimap_box is not None:
                bx, by, bw_, bh_ = self._minimap_box
                mx1, my1 = max(0, int(bx)), max(0, int(by))
                mx2, my2 = min(gw, int(bx + bw_)), min(gh, int(by + bh_))
                if mx2 > mx1 and my2 > my1:
                    roi = mini_frame[my1:my2, mx1:mx2]
        if roi is not None and getattr(roi, "size", 0) > 0:
            self._last_minimap_roi = roi.copy()

    def _canvas_score_for(self, map_id: int) -> float | None:
        """候选地图画布与当前小地图 ROI 的结构相似度（用于同名地图后缀丢失时消歧）。"""
        roi = self._last_minimap_roi
        if roi is None or getattr(roi, "size", 0) == 0:
            return None
        mid = int(map_id)
        if mid in self._canvas_gray_cache:
            canvas_gray = self._canvas_gray_cache[mid]
        else:
            md_cfg = self.cfg.get("map_data") or {}
            maps_dir = md_cfg.get("maps_dir")
            if not maps_dir:
                return None
            try:
                from map_data.map_loader import load_map
                md = load_map(mid, maps_dir, md_cfg.get("map_base_dir"),
                              name_overrides=self._name_overrides() or None,
                              minimap_dir=md_cfg.get("minimap_dir"),
                              names_csv=md_cfg.get("map_names_csv"))
                canvas = getattr(md, "canvas", None)
                if canvas is None or getattr(canvas, "size", 0) == 0:
                    canvas_gray = None
                elif canvas.ndim == 2:
                    canvas_gray = canvas
                else:
                    canvas_gray = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
            except Exception:  # noqa: BLE001
                canvas_gray = None
            self._canvas_gray_cache[mid] = canvas_gray
        if canvas_gray is None:
            return None
        try:
            roi_gray = roi if roi.ndim == 2 else cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
            rh, rw = roi_gray.shape[:2]
            ch, cw = canvas_gray.shape[:2]
            if rw < 8 or rh < 8 or cw < 2 or ch < 2:
                return None
            # 不同电脑窗口分辨率可能缩放小地图，因此统一缩放到 ROI 尺寸后做归一化相关
            resized = cv2.resize(canvas_gray, (rw, rh), interpolation=cv2.INTER_AREA)
            a = roi_gray.astype(np.float32)
            b = resized.astype(np.float32)
            a = (a - float(a.mean())) / (float(a.std()) + 1e-6)
            b = (b - float(b.mean())) / (float(b.std()) + 1e-6)
            corr = float(np.mean(a * b))
            aspect_pen = math.exp(abs(math.log((rw / max(1.0, float(rh))) /
                                                (cw / max(1.0, float(ch))))))
            size_diff = max(abs(rw - cw), abs(rh - ch))
            if size_diff <= max(2, 0.02 * min(rw, rh)):
                edge_pen = 0.0
            elif size_diff <= max(6, 0.08 * min(rw, rh)):
                edge_pen = 0.10
            else:
                edge_pen = 0.35
            return corr - 0.35 * (aspect_pen - 1.0) - edge_pen
        except Exception:  # noqa: BLE001
            return None

    def _log_map_ocr_once(self, signature: str, message: str) -> None:
        if signature and signature == self._last_map_ocr_log:
            return
        self._last_map_ocr_log = signature
        self.log(message)

    def handle_map_ocr_items(self, items):
        """Match OCR lines (e.g. 金银岛 / 射手村) against the map library and load the best."""
        if not items or self.map_reader is None:
            return None
        raw_text = " / ".join(
            str(getattr(it, "text", it.get("text", "") if isinstance(it, dict) else it) or "")
            for it in items).strip(" /")
        best = None
        best_text, best_score = "", 0.0
        for it in items:
            if isinstance(it, dict):
                text = str(it.get("text", "") or "")
                score = float(it.get("score", 1.0) or 0.0)
            else:
                text = str(getattr(it, "text", it) or "")
                score = float(getattr(it, "score", 1.0) or 0.0)
            if not text.strip():
                continue
            variants = [text.strip()] + [t.strip() for t in text.split() if t.strip()]
            for ov_name in self._name_overrides().values():
                if ov_name and ov_name in text and ov_name not in variants:
                    variants.append(ov_name)
            scorer = self._canvas_score_for if self._last_minimap_roi is not None else None
            for variant in variants:
                if hasattr(self.map_reader, "identify_text"):
                    # 同一标题命中多个后缀（射手训练场Ⅰ/Ⅱ/Ⅲ）时按小地图画布相关性消歧
                    m = self.map_reader.identify_text(variant, canvas_scorer=scorer,
                                                      canvas_margin=0.15)
                    hits = [m] if m is not None else []
                else:
                    hits = self.map_reader.match_text(variant)
                for m in hits:
                    rank = float(m.score) + 0.05 * score
                    if best is None or rank > best[0]:
                        best = (rank, m)
                        best_text, best_score = variant, score
        if best is None:
            self.map_ocr_text = raw_text
            if raw_text:
                self._log_map_ocr_once("nomatch:" + raw_text,
                                       "地图 OCR 未匹配到地图库: %r" % raw_text)
            return None
        match = best[1]
        method = str(getattr(match, "method", "ocr") or "ocr")
        if int(match.map_id) == self.map_id and self.map_data is not None:
            self.map_ocr_text = best_text
            self.map_ocr_score = best_score
            self._resume_pending_patrol()
            return match
        self.map_ocr_text = best_text
        self.map_ocr_score = best_score
        self._log_map_ocr_once("match:%d:%s" % (int(match.map_id), method),
                               "地图 OCR 原文: %r -> %s (%d) 方式=%s 分数=%.3f" % (
                                   raw_text, match.name, int(match.map_id), method,
                                   float(match.score)))
        res = self.apply_map_data(int(match.map_id), source="ocr", title=best_text,
                                  ocr_score=best_score)
        try:
            match.method = method
        except Exception:  # noqa: BLE001
            pass
        return match

    def _tick_map_ocr(self, game_frame, now: float) -> None:
        if self.map_reader is None or self.ocr_worker is None:
            return
        err = str(getattr(self.ocr_worker, "last_error", "") or "")
        if err != self._last_ocr_error_logged:
            self._last_ocr_error_logged = err
            if err:
                self.log("地图 OCR 引擎不可用: %s" % err)
            else:
                self.log("地图 OCR 引擎已就绪")
        if self._map_ocr_job is not None:
            items = self.ocr_worker.poll(self._map_ocr_job)
            if items is not None:
                self._map_ocr_job = None
                try:
                    self._capture_minimap_roi_sample(game_frame)
                    self.handle_map_ocr_items(items)
                except Exception as exc:  # noqa: BLE001
                    self.last_error = "map_ocr: %r" % (exc,)
                    self.log("地图 OCR 处理失败: %r" % (exc,))
                return
        if self._map_ocr_job is not None or now < self._map_ocr_next:
            return
        md_cfg = self.cfg.get("map_data") or {}
        interval = max(0.5, float(md_cfg.get("ocr_interval_s", 5.0)))
        self._map_ocr_next = now + interval
        roi = md_cfg.get("title_roi_norm") or [0.0, 0.0, 0.35, 0.06]
        # Prefer full-resolution raw frame (title text is tiny on the 1280x720 work frame)
        ocr_frame = game_frame
        try:
            raw_fn = getattr(self.grabber, "get_raw_latest", None)
            raw_res = raw_fn() if callable(raw_fn) else None
            if raw_res:
                ocr_frame = self.crop_frame(raw_res[0])
        except Exception:  # noqa: BLE001
            ocr_frame = game_frame
        fh_im, fw_im = ocr_frame.shape[:2]
        x1 = max(0, min(fw_im - 1, int(float(roi[0]) * fw_im)))
        y1 = max(0, min(fh_im - 1, int(float(roi[1]) * fh_im)))
        x2 = max(x1 + 1, min(fw_im, int(float(roi[2]) * fw_im)))
        y2 = max(y1 + 1, min(fh_im, int(float(roi[3]) * fh_im)))
        crop = ocr_frame[y1:y2, x1:x2]
        if crop.size == 0:
            return
        crop = cv2.resize(crop, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
        jid = self.ocr_worker.submit(crop)
        if jid is not None:
            self._map_ocr_job = jid

    def _target_block_reason(self) -> str:
        tf = ((self.cfg.get("vision") or {}).get("target_filter") or {})
        if not tf.get("block_in_town", True):
            return ""
        if self.map_data is not None and bool(getattr(self.map_data, "is_town", False)):
            return "town"
        name = str(self.map_name or "")
        if name:
            for kw in (tf.get("town_names") or []):
                if kw and str(kw) in name:
                    return "town"
        return ""

    def reset_transient(self, now: float) -> None:
        """Wipe stale keys/locks after a pause (override/human) ends."""
        if self.navigator is not None:
            try:
                self.navigator.reset_transient_on_resume(now)
            except Exception:  # noqa: BLE001
                pass
        if self.combat is not None:
            try:
                self.combat.reset_transient_on_resume(now)
            except Exception:  # noqa: BLE001
                pass
        if self.tracker is not None and hasattr(self.tracker, "reset_transient_on_resume"):
            try:
                self.tracker.reset_transient_on_resume()
            except Exception:  # noqa: BLE001
                pass
        if self.actions is not None and hasattr(self.actions, "clear_tap_impulse"):
            try:
                self.actions.clear_tap_impulse()
            except Exception:  # noqa: BLE001
                pass
        self.facing.reset()
        self._last_facing_wx = None
        if self.actions is not None:
            try:
                self.actions.release_all(bypass=True)
            except Exception:  # noqa: BLE001
                pass

    # ---- preview lease ----
    def acquire_preview(self, now: float | None = None) -> dict:
        now = self.now_fn() if now is None else float(now)
        with self._lock:
            self._preview_token = "pv-%d" % int(now * 1000)
            self._preview_until = now + self.preview_lease_s
            return {"ok": True, "token": self._preview_token,
                    "lease_s": self.preview_lease_s}

    def release_preview(self) -> dict:
        with self._lock:
            self._cancel_preview_locked()
        return {"ok": True}

    def preview_active(self, now: float | None = None) -> bool:
        now = self.now_fn() if now is None else float(now)
        with self._lock:
            return now < self._preview_until

    def _encode_jpeg(self, frame: np.ndarray, quality: int | None = None) -> bytes | None:
        ok, buf = cv2.imencode(".jpg", frame,
                               [int(cv2.IMWRITE_JPEG_QUALITY), int(quality or self.preview_quality)])
        return buf.tobytes() if ok else None

    def get_preview_jpeg(self, now: float | None = None) -> bytes | None:
        """Return a freshly encoded/current-frame JPEG while a lease is live (None otherwise)."""
        status, data, _ = self.frame_payload(now, force_encode=True)
        return data if status == 200 else None

    def frame_payload(self, now: float | None = None, force_encode: bool = False) -> tuple[int, bytes | None, dict]:
        """Return (status, jpeg, headers): 200 JPEG / 204 unchanged / 204 override / 503 waiting."""
        now = self.now_fn() if now is None else float(now)
        if self.override_active:
            with self._lock:
                self._cancel_preview_locked()
            return 204, None, {"X-Override-Active": "1"}
        if not self.preview_active(now):
            return 204, None, {"X-Preview-Active": "0"}
        if self.grabber is None or not hasattr(self.grabber, "get_latest"):
            return 503, None, {"X-Waiting": "1"}
        latest = self.grabber.get_latest()
        if not latest:
            return 503, None, {"X-Waiting": "1"}
        frame, meta = latest
        seq = int(meta.get("seq", 0)) if isinstance(meta, dict) else 0
        if not force_encode and seq != 0:
            with self._lock:
                if self._preview_jpeg is not None and seq == self._preview_seq:
                    return 204, None, {"X-Frame-Seq": str(seq), "X-Frame-Unchanged": "1"}
        data = self._encode_jpeg(frame)
        if data is None:
            return 503, None, {"X-Waiting": "1"}
        with self._lock:
            self._preview_jpeg = data
            self._preview_seq = seq
            self.preview_encodes += 1
        return 200, data, {"X-Frame-Seq": str(seq), "X-Preview-Quality": str(self.preview_quality)}

    def minimap_payload(self, now: float | None = None) -> tuple[int, bytes | None, dict]:
        """Zoomed minimap crop JPEG with the same override/lease/waiting semantics as /api/frame."""
        now = self.now_fn() if now is None else float(now)
        if self.override_active:
            return 204, None, {"X-Override-Active": "1"}
        if not self.preview_active(now):
            return 204, None, {"X-Preview-Active": "0"}
        if self.grabber is None or not hasattr(self.grabber, "get_latest"):
            return 503, None, {"X-Waiting": "1"}
        latest = self.grabber.get_latest()
        if not latest:
            return 503, None, {"X-Waiting": "1"}
        frame, meta = latest
        crop = frame = self.crop_frame(frame)
        rect = (self.cfg.get("minimap") or {}).get("rect_norm")
        if isinstance(rect, (list, tuple)) and len(rect) == 4:
            fh, fw = frame.shape[:2]
            x, y, w, h = [float(v) for v in rect]
            x1, y1 = max(0, int(x * fw)), max(0, int(y * fh))
            x2, y2 = min(fw, int((x + w) * fw)), min(fh, int((y + h) * fh))
            if x2 > x1 and y2 > y1:
                crop = frame[y1:y2, x1:x2]
        zoom = 2
        if crop.size > 0:
            crop = cv2.resize(crop, (crop.shape[1] * zoom, crop.shape[0] * zoom),
                              interpolation=cv2.INTER_NEAREST)
        data = self._encode_jpeg(crop, 75)
        if data is None:
            return 503, None, {"X-Waiting": "1"}
        seq = int(meta.get("seq", 0)) if isinstance(meta, dict) else 0
        return 200, data, {"X-Frame-Seq": str(seq)}

    # ---- status reading ----
    def _status_values(self) -> dict:
        r = getattr(self.status_reader, "reading", None)
        if r is None:
            return {"hp_pct": 0.0, "mp_pct": 0.0, "exp_pct": 0.0, "hp_text": "", "mp_text": "", "exp_text": ""}
        return {
            "hp_pct": round(float(getattr(r, "hp_pct", 0.0) or 0.0), 1),
            "mp_pct": round(float(getattr(r, "mp_pct", 0.0) or 0.0), 1),
            "exp_pct": round(float(getattr(r, "exp_pct", 0.0) or 0.0), 1),
            "hp_text": str(getattr(r, "hp_text", "") or ""),
            "mp_text": str(getattr(r, "mp_text", "") or ""),
            "exp_text": str(getattr(r, "exp_text", "") or ""),
        }

    # ---- main tick ----
    def tick(self, now: float | None = None) -> dict:
        now = self.now_fn() if now is None else float(now)
        t0 = time.perf_counter()
        self.ticks += 1

        # 1) override pause: low power — pause grabber, cancel leases, skip decode/vision/HID
        if self.override_active:
            if not self._override_paused:
                self._override_paused = True
                self.paused_by_override = True
                self.pipeline._last_t = now
                if self.grabber is not None and hasattr(self.grabber, "set_paused"):
                    try:
                        self.grabber.set_paused(True)
                    except Exception:  # noqa: BLE001
                        pass
                with self._lock:
                    self._cancel_preview_locked()
                try:
                    self.reset_transient(now)
                except Exception:  # noqa: BLE001
                    pass
                if self.calibrator is not None:
                    try:
                        self.calibrator.notify_pause(now)
                    except Exception:  # noqa: BLE001
                        pass
                self.log("小游戏高优接管中: %s/%s" % (self.override_game_type or "-", self.override_phase or "-"))
            self.mode = "override"
            self.last_tick_ms = (time.perf_counter() - t0) * 1000.0
            return self._snapshot(now)
        if self._override_paused:
            self._override_paused = False
            self.paused_by_override = False
            if self.grabber is not None and hasattr(self.grabber, "set_paused"):
                try:
                    self.grabber.set_paused(False)
                except Exception:  # noqa: BLE001
                    pass
            self.reset_transient(now)
            if self.calibrator is not None:
                try:
                    self.calibrator.notify_resume(now)
                except Exception:  # noqa: BLE001
                    pass
            self.log("小游戏接管结束，恢复运行")

        # 2) human pause: low power short-circuit
        if self.human_paused:
            if not self._human_paused_prev:
                self._human_paused_prev = True
                self.paused_by_human = True
                self.pipeline._last_t = now
                self.reset_transient(now)
                if self.calibrator is not None:
                    try:
                        self.calibrator.notify_pause(now)
                    except Exception:  # noqa: BLE001
                        pass
            self.mode = "human_paused"
            self.last_tick_ms = (time.perf_counter() - t0) * 1000.0
            return self._snapshot(now)
        if self._human_paused_prev:
            self._human_paused_prev = False
            self.paused_by_human = False
            self.reset_transient(now)
            if self.calibrator is not None:
                try:
                    self.calibrator.notify_resume(now)
                except Exception:  # noqa: BLE001
                    pass

        # 3) frame
        frame = None
        if self.grabber is not None and hasattr(self.grabber, "get_latest"):
            latest = self.grabber.get_latest()
            if latest:
                frame = latest[0]
        if frame is None:
            self.mode = "no_frame"
            self.last_tick_ms = (time.perf_counter() - t0) * 1000.0
            return self._snapshot(now)

        # 3b) auto locate game window by title text once on startup (if enabled)
        if self._auto_locate_pending:
            self._auto_locate_pending = False
            try:
                self.locate_game_window()
            except Exception as exc:  # noqa: BLE001
                self.log("启动自动定位未成功，沿用当前窗口裁剪: %s" % exc)

        # 3c) lock to game window (manual/auto crop) before vision/status/combat
        raw_h, raw_w = frame.shape[:2]
        self.raw_size = [int(raw_w), int(raw_h)]
        # 实际原始采集帧尺寸（本机窗口模式可能是任意客户区分辨率），用于叠加层/校准坐标反算
        cap_w, cap_h = int(raw_w), int(raw_h)
        raw_fn0 = getattr(self.grabber, "get_raw_latest", None)
        if callable(raw_fn0):
            try:
                raw_res0 = raw_fn0()
                if raw_res0:
                    cap_h, cap_w = raw_res0[0].shape[:2]
            except Exception:  # noqa: BLE001
                pass
        self.raw_capture_size = [int(cap_w), int(cap_h)]
        game_frame = self.crop_frame(frame)
        ch, cw = game_frame.shape[:2]
        self.crop_size = [int(cw), int(ch)]

        # 4) vision pipeline (30 fps cap inside)
        objects = self.pipeline.process(game_frame, now)
        block_reason = self._target_block_reason()
        self._target_block = block_reason
        if block_reason:
            objects = []
        elif self.edge_detector is not None:
            try:
                objects = self._apply_edge_fallback(objects, game_frame, now)
            except Exception as exc:  # noqa: BLE001
                self.last_error = repr(exc)
        self.pipeline.objects = objects

        # 5) status bar at 10Hz colors + 0.5Hz OCR
        if self.status_reader is not None:
            try:
                self.status_reader.read(game_frame, now)
            except Exception as exc:  # noqa: BLE001
                self.last_error = repr(exc)
            if self.calibrator is not None:
                try:
                    reading = getattr(self.status_reader, "reading", None)
                    hp = getattr(reading, "hp_pct", None) if reading is not None else None
                    if hp is not None:
                        hp = float(hp)
                        if self._cal_prev_hp is not None and hp < self._cal_prev_hp - 0.8:
                            self.calibrator.notify_hit(now)
                        self._cal_prev_hp = hp
                    else:
                        self._cal_prev_hp = None
                except Exception:  # noqa: BLE001
                    self._cal_prev_hp = None

        # 5b) map title OCR in background -> auto load map by name
        try:
            self._tick_map_ocr(game_frame, now)
        except Exception as exc:  # noqa: BLE001
            self.last_error = repr(exc)

        # 5c) custom character feature anchor (works when minimap has no yellow dot)
        try:
            self._tick_character_anchor(game_frame, now)
        except Exception as exc:  # noqa: BLE001
            self.last_error = repr(exc)

        # 6) minimap localization -> filtered world position (if tracker wired)
        observed_this_tick = False
        exec_state = "IDLE"
        climb_ladder_id = None
        climb_rope_x = None
        cal_state = None
        cal_intentional = False
        if self.tracker is not None:
            try:
                mini_cfg = self.cfg.get("minimap") or {}
                rect = mini_cfg.get("rect_norm")
                obs_hz = max(1.0, float(mini_cfg.get("observe_hz", 60.0)))
                # native raw game frame keeps minimap at canvas 1:1 scale (work frame is downscaled)
                mini_frame = game_frame
                raw_fn = getattr(self.grabber, "get_raw_latest", None)
                if callable(raw_fn):
                    try:
                        raw_res = raw_fn()
                    except Exception:  # noqa: BLE001
                        raw_res = None
                    if raw_res:
                        mini_frame = self.crop_frame(raw_res[0])
                gh, gw = mini_frame.shape[:2]
                roi = None
                if isinstance(rect, (list, tuple)) and len(rect) == 4:
                    rx, ry, rw_, rh_ = [float(v) for v in rect]
                    mx1, my1 = max(0, int(rx * gw)), max(0, int(ry * gh))
                    mx2, my2 = min(gw, int((rx + rw_) * gw)), min(gh, int((ry + rh_) * gh))
                    if mx2 > mx1 and my2 > my1:
                        roi = mini_frame[my1:my2, mx1:mx2]
                        self.minimap_box_norm = [mx1 / gw, my1 / gh, (mx2 - mx1) / gw, (my2 - my1) / gh]
                elif mini_cfg.get("auto_detect_inner_box", True):
                    if self._minimap_box is None or now >= self._minimap_box_next:
                        self._minimap_box_next = now + 2.0
                        try:
                            from map_data.minimap_tracker import find_minimap_inner_box
                            box = find_minimap_inner_box(mini_frame)
                            if box is not None:
                                self._minimap_box = box
                        except Exception:  # noqa: BLE001
                            pass
                    if self._minimap_box is not None:
                        bx, by, bw_, bh_ = self._minimap_box
                        mx1, my1 = max(0, int(bx)), max(0, int(by))
                        mx2, my2 = min(gw, int(bx + bw_)), min(gh, int(by + bh_))
                        if mx2 > mx1 and my2 > my1:
                            roi = mini_frame[my1:my2, mx1:mx2]
                            self.minimap_box_norm = [mx1 / gw, my1 / gh, (mx2 - mx1) / gw, (my2 - my1) / gh]
                if roi is not None and now >= self._tracker_next:
                    self._tracker_next = now + 1.0 / obs_hz
                    self._tracker_roi_wh = (int(roi.shape[1]), int(roi.shape[0]))
                    self._last_minimap_roi = roi.copy()
                    self.tracker.observe(roi, now=now)
                    observed_this_tick = True
                dt = now - self._tracker_last_now if self._tracker_last_now > 0 else 0.0
                self._tracker_last_now = now
                # 输入感知预测：方向键、轻点脉冲、爬绳状态与绳 X 锚定
                dir_cmd = 0
                tap_impulse = 0.0
                try:
                    held = tuple(self.actions.held_keys()) if (self.actions is not None
                                                               and hasattr(self.actions, "held_keys")) else ()
                    keys_cfg = self.cfg.get("keys") or {}
                    if keys_cfg.get("right") in held:
                        dir_cmd = 1
                    elif keys_cfg.get("left") in held:
                        dir_cmd = -1
                    if self.actions is not None and hasattr(self.actions, "consume_tap_impulse"):
                        tap_impulse = float(self.actions.consume_tap_impulse() or 0.0)
                except Exception:  # noqa: BLE001
                    pass
                exec_state = "IDLE"
                climb_ladder_id = None
                climb_rope_x = None
                try:
                    if self._fsm_worker is not None and self.map_data is not None:
                        wsn = self._fsm_worker.snapshot() or {}
                        fsm_s = wsn.get("fsm") or {}
                        pe = fsm_s.get("pending_edge") or {}
                        act = str(pe.get("action") or "")
                        cal_intentional = (
                            act in ("DOWN_JUMP", "CLIMB_UP", "CLIMB_DOWN")
                            or act.endswith("_DROP")
                            or act.startswith("TELEPORT")
                            or act.startswith("TP_"))
                        if act in ("CLIMB_UP", "CLIMB_DOWN") and bool(fsm_s.get("rope_attached")):
                            # 只有动作层确认"已真正上绳"才进入 EXEC_CLIMB：
                            # 否则走向绳位途中的地面坐标会被当成绳 X 采样，
                            # 把绳坐标校准到错误位置。
                            exec_state = "EXEC_CLIMB"
                            lid = pe.get("ladder_id")
                            climb_ladder_id = lid
                            if lid is not None:
                                for r in getattr(self.map_data, "ropes", []):
                                    if int(getattr(r, "id", -1)) == int(lid):
                                        climb_rope_x = float(r.x)
                                        break
                except Exception:  # noqa: BLE001
                    pass
                st = self.tracker.step(dt, dir_cmd=dir_cmd, exec_state=exec_state,
                                       ladder_id=climb_ladder_id, rope_x=climb_rope_x,
                                       tap_impulse_s=tap_impulse, now=now)
                self.tracker_found = bool(st.found)
                self.tracker_scrolled = bool(st.scrolled)
                self.tracker_norm_pos = tuple(st.norm_pos)
                self.tracker_other_players = list(st.other_players)
                self.tracker_portals = list(st.portals)
                rw_i, rh_i = self._tracker_roi_wh
                if rw_i > 0 and rh_i > 0:
                    self._overlay_other_players = [[round(float(x) / rw_i, 4), round(float(y) / rh_i, 4)]
                                                   for x, y in st.other_players]
                    self._overlay_portals = [[round(float(x) / rw_i, 4), round(float(y) / rh_i, 4)]
                                             for x, y in st.portals]
                else:
                    self._overlay_other_players = []
                    self._overlay_portals = []
                self.raw_position = [round(float(st.wx), 1), round(float(st.wy), 1)]
                if self.map_data is not None and (st.found or self.tracker._initialized):
                    from map_data.minimap_tracker import snap_world_position
                    feet = float((self.cfg.get("minimap") or {}).get("feet_offset", 56.0))
                    rope_hit, ladder_id = self._infer_climb_rope(st.wx, st.wy, feet)
                    wx_s, wy_s, snap = snap_world_position(
                        st.wx, st.wy, self.map_data, feet_offset=feet,
                        climbing=rope_hit is not None, ladder_id=ladder_id, rope=rope_hit)
                    self.wx, self.wy = float(wx_s), float(wy_s)
                    self.position_snap = snap
                else:
                    self.wx, self.wy = float(st.wx), float(st.wy)
                    self.position_snap = "none"
                # 校准器只消费小地图反算坐标（未吸附的真实 st.wx/st.wy），不使用主画面 YOLO 框
                cal_state = {
                    "wx": float(st.wx), "wy": float(st.wy),
                    "raw_wx": float(getattr(st, "raw_wx", st.wx)),
                    "vx": float(getattr(st, "vx", 0.0) or 0.0),
                    "found": bool(st.found),
                }
            except Exception:  # noqa: BLE001
                try:
                    self.wx, self.wy = self.tracker.position
                except Exception:  # noqa: BLE001
                    pass

        # 6a-2) 轨迹自校准：只用真实 (wx, wy) 小地图轨迹
        if self.calibrator is not None and cal_state is not None:
            try:
                now_cal = now
                dt_cal = None if self._cal_prev_t is None else max(1e-3, now_cal - self._cal_prev_t)
                if exec_state == "EXEC_CLIMB" and climb_ladder_id is not None:
                    self.calibrator.on_climb_sample(
                        climb_ladder_id, cal_state["wx"], cal_state["wy"], now=now_cal,
                        raw_wx=cal_state["raw_wx"], rope_x=climb_rope_x)
                else:
                    self.calibrator.finish_climb(now_cal)
                self.calibrator.on_position(
                    cal_state["wx"], cal_state["wy"], now=now_cal, dt=dt_cal,
                    vx=cal_state["vx"], frame_ok=cal_state["found"],
                    intentional_fall=cal_intentional,
                    climbing=(exec_state == "EXEC_CLIMB"))
                self._cal_prev_t = now_cal
            except Exception as exc:  # noqa: BLE001
                self.last_error = repr(exc)

        # 6b) facing direction: attack lock > hardware keys > visual templates > motion dx
        try:
            dx_world = None
            if self._last_facing_wx is not None and observed_this_tick and self.tracker_found:
                dx_world = float(self.wx) - float(self._last_facing_wx)
            self._last_facing_wx = float(self.wx)
            scorer = self.facing_matcher.scores if self.facing_matcher is not None else None
            facing_frame = None
            if scorer is not None:
                facing_frame = game_frame
                roi_norm = self._facing_cfg.get("roi_norm")
                if isinstance(roi_norm, (list, tuple)) and len(roi_norm) == 4:
                    fh, fw = game_frame.shape[:2]
                    rx, ry, rw_, rh_ = [float(v) for v in roi_norm]
                    x1, y1 = max(0, int(rx * fw)), max(0, int(ry * fh))
                    x2, y2 = min(fw, int((rx + rw_) * fw)), min(fh, int((ry + rh_) * fh))
                    if x2 > x1 and y2 > y1:
                        facing_frame = game_frame[y1:y2, x1:x2]
            self.facing.update_all(frame=facing_frame, dx=dx_world, now=now, scorer=scorer)
        except Exception as exc:  # noqa: BLE001
            self.last_error = repr(exc)

        # 7) combat tick / independent CombatFSM worker snapshot
        result = {"mode": "idle"}
        combat_objects = []
        combat_py = float(self.wy)
        fsm_active = bool(self._fsm_worker is not None and self._fsm_worker.running)
        if self.combat is not None or self._fsm_worker is not None:
            try:
                combat_objects, combat_py = self._combat_world_objects(objects, game_frame)
                self.combat_world_debug = {
                    "player": [round(float(self.wx), 1), round(float(combat_py), 1)],
                    "objects": [
                        {"id": int(o.id), "label": str(o.label), "dx": round(float(o.cx) - float(self.wx), 1),
                         "dy": round(float(o.y2) - float(combat_py), 1)}
                        for o in combat_objects[:20]
                    ],
                }
                if self._fsm_worker is not None:
                    self._fsm_worker.update_snapshot(
                        self._build_fsm_snapshot(combat_objects, combat_py,
                                                 paused=bool(self.human_paused or self.paused_by_override
                                                             or self.override_active)))
            except Exception as exc:  # noqa: BLE001
                self.last_error = repr(exc)
        if self.combat is not None and not fsm_active:
            try:
                pbounds = None
                if self.patrol_mode == "platform":
                    pbounds = self._current_platform_bounds()
                result = self.combat.tick(now, self.wx, combat_py, combat_objects,
                                          facing=self.facing.facing,
                                          platform_bounds=pbounds)
            except Exception as exc:  # noqa: BLE001
                self.last_error = repr(exc)
        elif fsm_active:
            wsnap = self._fsm_worker.snapshot()
            result = {"mode": "fsm_patrol", "fsm": wsnap.get("fsm") or {}}
        self.last_combat_result = dict(result) if isinstance(result, dict) else {}
        if (result.get("mode") == "combat" and result.get("skill")
                and not result.get("turning") and not result.get("lockout")):
            try:
                self.facing.lock_facing_during_attack(
                    self.facing.facing,
                    duration_sec=float(self._facing_cfg.get("lock_ms", 450)) / 1000.0, now=now)
            except Exception:  # noqa: BLE001
                pass
        self.mode = result.get("mode", "idle")
        self.last_tick_ms = (time.perf_counter() - t0) * 1000.0
        return self._snapshot(now)

    def _build_fsm_snapshot(self, combat_objects, combat_py: float, paused: bool = False) -> dict:
        """Immutable latest vision snapshot consumed by the CombatFSM worker thread."""
        targets = []
        facing = int(self.facing.facing)
        skills = list(getattr(self.combat, "skills", []) or []) if self.combat is not None else []
        for o in combat_objects or []:
            gx = float(o.cx) - float(self.wx)
            gy = float(o.cy) - float(combat_py)
            in_box = False
            if skills:
                try:
                    in_box = select_skill(skills, [(gx, gy)], facing) is not None
                except Exception:  # noqa: BLE001
                    in_box = False
            targets.append({
                "id": int(o.id), "x": float(o.cx), "y": float(o.cy), "feet_y": float(o.y2),
                "label": str(o.label), "is_fresh": True, "in_attack_box": bool(in_box),
                "dist": round(math.hypot(gx, float(o.y2) - float(combat_py)), 1),
            })
        try:
            vx_state = float(getattr(getattr(self.tracker, "kx", None), "v", 0.0) or 0.0)
        except Exception:  # noqa: BLE001
            vx_state = 0.0
        try:
            minimap_step = float(getattr(getattr(self.tracker, "kx", None),
                                         "measurement_step_px", 0.0) or 0.0)
        except Exception:  # noqa: BLE001
            minimap_step = 0.0
        return {
            "ts": time.monotonic(),
            "wx": float(self.wx),
            "wy": float(self.wy),
            "vx": vx_state,
            "minimap_step": minimap_step,
            "player_y": float(combat_py),
            "facing": facing,
            "map_id": int(self.map_id or 0),
            "map_name": str(self.map_name or ""),
            "paused": bool(paused),
            "targets": targets,
            "objects": len(targets),
        }

    def set_fsm_patrol(self, enabled: bool, route: list | None = None,
                       attack_only: bool | None = None,
                       attack_enabled: bool | None = None) -> dict:
        """Start/stop the independent CombatFSM worker thread."""
        enabled = bool(enabled)
        if self._fsm_worker is None:
            from combat.fsm_worker import CombatFSMWorker
            self._fsm_worker = CombatFSMWorker(
                self, ((self.cfg.get("combat") or {}).get("fsm_patrol") or {}))
        if enabled:
            if not self.running:
                return {"ok": False, "error": "engine not running",
                        "fsm_patrol": self._fsm_worker.snapshot()}
            if self.combat is not None:
                self.combat.auto_combat = False
                try:
                    self.combat.reset_transient_on_resume(self.now_fn())
                except Exception:  # noqa: BLE001
                    pass
            rt = None
            if route is not None:
                if not isinstance(route, list):
                    return {"ok": False, "error": "route must be list of platform ids"}
                try:
                    rt = [int(v) for v in route]
                except Exception:  # noqa: BLE001
                    return {"ok": False, "error": "route platform ids must be ints"}
            if self.calibrator is not None:
                try:
                    self.calibrator.clear_motion_context()
                except Exception:  # noqa: BLE001
                    pass
            res = self._fsm_worker.start(route=rt,
                                         attack_only=(bool(attack_only) if attack_only is not None else None),
                                         attack_enabled=(bool(attack_enabled) if attack_enabled is not None else None))
            if res.get("ok"):
                self.log("FSM 巡逻已启动" + (" route=%s" % rt if rt else ""))
            return {"ok": bool(res.get("ok")), "error": res.get("error", ""),
                    "fsm_patrol": self._fsm_worker.snapshot()}
        res = self._fsm_worker.stop()
        if self.actions is not None:
            try:
                self.actions.release_all(bypass=True)
            except Exception:  # noqa: BLE001
                pass
        if self.calibrator is not None:
            try:
                self.calibrator.clear_motion_context()
                self.calibrator.maybe_flush(force=True)
            except Exception:  # noqa: BLE001
                pass
        self.log("FSM 巡逻已停止")
        return {"ok": True, "fsm_patrol": res.get("state") or self._fsm_worker.snapshot()}

    def _current_platform_bounds(self) -> tuple[float, float] | None:
        """当前角色所在平台左右边界，用于本平台打怪时约束追怪不走出平台。"""
        entry = self.topology_entry if isinstance(self.topology_entry, dict) else None
        if entry and entry.get("custom") and entry.get("graph") is not None:
            graph = entry["graph"]
            best = None
            try:
                wx_i, wy_i = float(self.wx), float(self.wy)
            except Exception:  # noqa: BLE001
                return None
            for n in getattr(graph, "nodes", []):
                if n.x_min - 4.0 <= wx_i <= n.x_max + 4.0:
                    sy = float(n.surface_y_at(min(max(wx_i, n.x_min), n.x_max)))
                    dy = abs(sy - wy_i)
                    if dy <= 130.0 and (best is None or dy < best[0]):
                        best = (dy, float(n.x_min), float(n.x_max))
            if best is not None:
                return (best[1], best[2])
        md = self.map_data
        if md is None:
            return None
        try:
            wx_i, wy_i = float(self.wx), float(self.wy)
        except Exception:  # noqa: BLE001
            return None
        best = None
        for fh in getattr(md, "footholds", []) or []:
            if fh.min_x - 4.0 <= wx_i <= fh.max_x + 4.0:
                y = fh.y_at(wx_i)
                if y is None:
                    continue
                dy = abs(float(y) - wy_i)
                if dy <= 120.0 and (best is None or dy < best[0]):
                    best = (dy, float(fh.min_x), float(fh.max_x))
        if best is None:
            return None
        return (best[1], best[2])

    def set_patrol_mode(self, mode: str) -> dict:
        """一键启动/切换打怪模式：full_map=全图巡逻, platform=本平台打怪, stationary=原地打怪, off=停止。"""
        mode = str(mode or "off").strip().lower()
        aliases = {"full": "full_map", "map": "full_map", "route": "full_map",
                   "current": "platform", "same_platform": "platform", "same": "platform",
                   "stand": "stationary", "stay": "stationary", "idle": "stationary"}
        mode = aliases.get(mode, mode)
        if mode not in ("full_map", "platform", "stationary", "off"):
            return {"ok": False, "error": "unknown patrol mode: %s" % mode}
        if not self.running and mode != "off":
            return {"ok": False, "error": "引擎未启动"}
        try:
            if mode == "off":
                self._pending_patrol_mode = ""
                if self._fsm_worker is not None and self._fsm_worker.running:
                    self._fsm_worker.stop()
                if self.combat is not None:
                    self.combat.auto_combat = False
                    self.combat.walk_chase = False
                    self.combat.chase_jump_other_level = False
                    self.combat.stationary = False
                    self.combat.reset_transient_on_resume(self.now_fn())
                if self.actions is not None:
                    try:
                        self.actions.release_all(bypass=True)
                    except Exception:  # noqa: BLE001
                        pass
                self.patrol_mode = "off"
                self.log("打怪模式: 已停止")
                return {"ok": True, "patrol_mode": self.patrol_mode}
            # 切换到任意打怪模式时立即触发一次地图标题 OCR，尽快恢复地图/拓扑/定位
            self._map_ocr_next = 0.0
            if mode == "full_map":
                entry = self.topology_entry if isinstance(self.topology_entry, dict) else None
                graph = entry.get("graph") if entry else None
                has_custom = bool(entry and entry.get("custom") and graph is not None
                                  and len(getattr(graph, "nodes", [])) > 0)
                if self.map_data is None and not has_custom:
                    self._pending_patrol_mode = "full_map"
                    err = str(getattr(self.ocr_worker, "last_error", "") or "")
                    if err:
                        msg = "自动识别地图不可用(%s)，已挂起全图巡逻，请手动选择地图" % err
                    else:
                        msg = "尚未识别到地图，已挂起全图巡逻，正在自动识别地图标题"
                    self.log("打怪模式: " + msg)
                    return {"ok": True, "pending": True, "pending_patrol_mode": "full_map",
                            "message": msg, "patrol_mode": self.patrol_mode,
                            "map_ocr_error": err}
                if graph is None or len(getattr(graph, "nodes", [])) <= 0:
                    return {"ok": False, "error": "当前地图拓扑没有平台，无法全图巡逻",
                            "patrol_mode": self.patrol_mode}
                self._pending_patrol_mode = ""
                res = self.set_fsm_patrol(True, attack_enabled=True)
                if not res.get("ok"):
                    return {"ok": False, "error": res.get("error", "FSM 启动失败"),
                            "patrol_mode": self.patrol_mode}
                self.patrol_mode = "full_map"
                self.log("打怪模式: 全图巡逻")
                return {"ok": True, "patrol_mode": self.patrol_mode,
                        "fsm_patrol": res.get("fsm_patrol")}
            self._pending_patrol_mode = ""
            # platform / stationary: 使用战斗引擎，同一套技能选择（单/群攻/辅助）
            if self._fsm_worker is not None and self._fsm_worker.running:
                self._fsm_worker.stop()
                if self.actions is not None:
                    try:
                        self.actions.release_all(bypass=True)
                    except Exception:  # noqa: BLE001
                        pass
            if self.combat is not None:
                self.combat.auto_combat = True
                if mode == "platform":
                    self.combat.walk_chase = True
                    self.combat.chase_jump_other_level = False
                    self.combat.stationary = False
                else:
                    self.combat.walk_chase = False
                    self.combat.chase_jump_other_level = False
                    self.combat.stationary = True
                self.combat.reset_transient_on_resume(self.now_fn())
            self.patrol_mode = mode
            self.log("打怪模式: " + ("本平台打怪" if mode == "platform" else "原地打怪"))
            return {"ok": True, "patrol_mode": self.patrol_mode}
        except Exception as exc:  # noqa: BLE001
            return {"ok": False, "error": repr(exc)}

    def set_minimap_rect(self, rect_norm) -> dict:
        """手动框选小地图内框（相对 game frame 的归一化 [x,y,w,h]）；传 None 恢复自动检测。"""
        mini_cfg = self.cfg.setdefault("minimap", {})
        if rect_norm is None or rect_norm == []:
            mini_cfg["rect_norm"] = None
            self._minimap_box = None
            self._minimap_rect = None
            try:
                self.save_config()
            except Exception:  # noqa: BLE001
                pass
            self.log("小地图框选: 已恢复自动检测")
            return {"ok": True, "rect_norm": None}
        if not isinstance(rect_norm, (list, tuple)) or len(rect_norm) != 4:
            return {"ok": False, "error": "rect_norm 需要 [x,y,w,h]"}
        try:
            x, y, w, h = [float(v) for v in rect_norm]
        except (TypeError, ValueError):
            return {"ok": False, "error": "rect_norm 数值非法"}
        if not all(math.isfinite(v) for v in (x, y, w, h)) or w <= 0.01 or h <= 0.01:
            return {"ok": False, "error": "rect_norm 尺寸非法"}
        if x < 0.0 or y < 0.0 or x + w > 1.0001 or y + h > 1.0001:
            return {"ok": False, "error": "rect_norm 超出画面范围"}
        x = max(0.0, x); y = max(0.0, y)
        w = min(w, 1.0 - x); h = min(h, 1.0 - y)
        rect = [round(x, 5), round(y, 5), round(max(0.01, w), 5), round(max(0.01, h), 5)]
        mini_cfg["rect_norm"] = rect
        self._minimap_box = None
        self._minimap_rect = None
        try:
            self.save_config()
        except Exception:  # noqa: BLE001
            pass
        self.log("已保存手动框选小地图: %s" % rect)
        return {"ok": True, "rect_norm": rect}

    def set_calibration(self, auto_enabled: bool | None = None,
                        record_mode: bool | None = None) -> dict:
        """切换 录制校准模式 / 运行期自动校准 开关并落盘。"""
        if self.calibrator is None:
            return {"ok": False, "error": "calibrator not ready"}
        res = self.calibrator.set_modes(auto_enabled=auto_enabled, record_mode=record_mode)
        nav_cfg = self.cfg.setdefault("navigation", {})
        cal_cfg = nav_cfg.setdefault("calibration", {})
        cal_cfg["auto_enabled"] = bool(res["auto_enabled"])
        cal_cfg["record_mode"] = bool(res["record_mode"])
        try:
            self.save_config()
        except Exception:  # noqa: BLE001
            pass
        self.log("拓扑校准开关: auto=%s record=%s" % (res["auto_enabled"], res["record_mode"]))
        return {"ok": True, "calibration": self.calibrator.status()}

    def restore_topology_backup(self) -> dict:
        """一键恢复 topology.bak.json（会先停止 FSM 巡逻，原地替换图对象）。"""
        if self.calibrator is None:
            return {"ok": False, "error": "calibrator not ready"}
        if self._fsm_worker is not None and getattr(self._fsm_worker, "running", False):
            try:
                self._fsm_worker.stop()
            except Exception:  # noqa: BLE001
                pass
            if self.actions is not None:
                try:
                    self.actions.release_all(bypass=True)
                except Exception:  # noqa: BLE001
                    pass
        ok = self.calibrator.restore_backup()
        if not ok:
            return {"ok": False, "error": "backup not found or invalid",
                    "calibration": self.calibrator.status()}
        try:
            if self.topology_entry is not None and self.topology_service is not None:
                self.topology_entry["summary"] = self.topology_service._build_summary(self.calibrator.graph)
        except Exception:  # noqa: BLE001
            pass
        self.log("已恢复备份拓扑")
        return {"ok": True, "calibration": self.calibrator.status(),
                "topology": self._topology_payload()}

    def capture_status(self) -> dict:
        """采集后端状态（本机窗口采集时包含绑定窗口信息）。"""
        g = self.grabber
        if g is None:
            return {"backend": "none", "connected": False}
        out = {
            "backend": type(g).__name__,
            "connected": bool(getattr(g, "frame_size", None) is not None),
            "fps": round(float(getattr(g, "capture_fps", 0.0) or 0.0), 1),
            "last_error": str(getattr(g, "last_error", "") or ""),
        }
        if hasattr(g, "window_info"):
            try:
                out["window"] = g.window_info()
            except Exception:  # noqa: BLE001
                out["window"] = {}
        return out

    def input_status(self) -> dict:
        """当前输入后端状态：HID 网关/飞易来 或 本机窗口键鼠绑定信息。"""
        mode = config_input_mode(self.cfg)
        hid = getattr(self.actions, "hid", None) if self.actions is not None else None
        if hid is None:
            return {"mode_selected": mode, "mode": mode, "backend": "",
                    "connected": False, "bound": False,
                    "last_error": "actions not initialized"}
        if hasattr(hid, "status"):
            st = dict(hid.status() or {})
            st["mode_selected"] = mode
            st["backend_class"] = type(hid).__name__
            return st
        if isinstance(hid, KvmHidClient):
            connected = bool(getattr(hid, "_sock", None) is not None)
            human = bool(getattr(hid, "human_active", False))
            backend = "kvm_gateway"
        else:
            connected = bool(getattr(hid, "is_connected", False))
            human = bool(getattr(hid, "human_active", False))
            backend = type(hid).__name__
        return {
            "mode_selected": mode, "mode": "hid", "backend": backend,
            "backend_class": type(hid).__name__,
            "connected": connected, "bound": connected,
            "human_active": human, "last_error": str(getattr(hid, "last_error", "") or ""),
        }

    def set_input_mode(self, mode: str) -> dict:
        """切换输入模式：hid（飞易来/网关硬件）<-> local_window（本机窗口键鼠）。"""
        try:
            norm = normalize_input_mode(mode)
        except ValueError as exc:
            return {"ok": False, "error": str(exc), "input": self.input_status()}
        self.cfg.setdefault("input", {})["mode"] = norm
        if self.actions is None:
            try:
                self.save_config()
            except Exception:  # noqa: BLE001
                pass
            return {"ok": True, "input": self.input_status()}
        try:
            new_hid = build_hid_client(self.cfg)
            new_hid.connect()
        except Exception as exc:  # noqa: BLE001
            return {"ok": False, "error": "切换输入模式失败: %r" % (exc,),
                    "input": self.input_status()}
        self.actions.swap_hid(new_hid)
        try:
            self.save_config()
        except Exception:  # noqa: BLE001
            pass
        self.log("输入模式已切换: %s" % norm)
        return {"ok": True, "input": self.input_status()}

    def bind_local_window(self) -> dict:
        """本机窗口模式下按标题关键词重新绑定游戏窗口。"""
        hid = getattr(self.actions, "hid", None) if self.actions is not None else None
        if hid is None or not hasattr(hid, "bind_window"):
            return {"ok": False, "error": "当前不是本机窗口模式",
                    "input": self.input_status()}
        info = hid.bind_window()
        ok = bool(info.get("bound"))
        if ok:
            self.log("本机窗口已绑定: %s hwnd=%s" % (info.get("title"), info.get("hwnd")))
        else:
            self.log("本机窗口绑定失败: %s" % (getattr(hid, "last_error", "") or "未找到窗口"))
        return {"ok": ok, "error": "" if ok else str(getattr(hid, "last_error", "")),
                "input": self.input_status()}

    def _attack_boxes_payload(self):
        try:
            from vision.attack_boxes import compute_attack_boxes
            sk = ((self.cfg.get("combat") or {}).get("skill") or {})
            return compute_attack_boxes(
                self.wx, self.wy, self.facing.facing,
                float(sk.get("reach_x", 95)), float(sk.get("behind_x", 65)),
                float(sk.get("reach_y_up", 40)), float(sk.get("reach_y_down", 70)))
        except Exception:  # noqa: BLE001
            return None

    def _vision_overlay_payload(self):
        """Screen overlay boxes (normalized to full preview frame): character/attack/recognize."""
        try:
            anchor = self._get_anchor()
            std = str((anchor.meta or {}).get("standard", "auto")) if anchor is not None else "auto"
            if not (self.character_anchor_detected and self.character_anchor_screen):
                self.front_target_decision = "patrol_jump_attack"
                self.front_target = {"enabled": True, "front_has_monster": False,
                                     "decision": "patrol_jump_attack"}
                return {"visible": False, "reason": "character_anchor_not_detected"}
            sx, sy = float(self.character_anchor_screen[0]), float(self.character_anchor_screen[1])
            bbox = self.character_anchor_bbox or [int(sx - 19), int(sy), 38, 16]
            bx, by, bw, bh = [float(v) for v in bbox[:4]]
            if std == "fullbody":
                char_box = [bx, by, bw, bh]
            else:
                # nameplate top-center is the feet reference; character body sits above it.
                # 不同电脑窗口分辨率不同，名牌识别框宽度会随分辨率缩放，角色框同步按比例缩放。
                k = max(0.4, min(2.5, bw / 38.0))
                char_box = [sx - 38.0 * k, sy - 84.0 * k, 76.0 * k, 100.0 * k]
            nameplate_box = [bx, by, bw, bh]
            combat_cfg = self.cfg.get("combat") or {}
            sk = combat_cfg.get("skill") or {}
            reach_x = float(sk.get("reach_x", 95))
            behind_x = float(sk.get("behind_x", 65))
            up = float(sk.get("reach_y_up", 40))
            down = float(sk.get("reach_y_down", 70))
            direction = 1 if self.facing.facing >= 0 else -1
            # 与 FSM 攻击判定一致：技能纵向范围以脚底参考线（名牌顶边锚点 sy）为基准
            cy = sy
            if direction > 0:
                ax1, ax2 = sx - behind_x, sx + reach_x
            else:
                ax1, ax2 = sx - reach_x, sx + behind_x
            ay1, ay2 = cy - up, cy + down
            attack_box = [ax1, ay1, ax2 - ax1, ay2 - ay1]
            ex = float(combat_cfg.get("recognize_extra_x", 100.0))
            ey = float(combat_cfg.get("recognize_extra_y", 100.0))
            recognize_box = [ax1 - ex, ay1 - ey, (ax2 - ax1) + 2.0 * ex, (ay2 - ay1) + 2.0 * ey]
            disp = self.cfg.get("display") or {}
            rc_w, rc_h = (self.raw_capture_size or [0, 0])[:2]
            if rc_w and rc_h:
                raw_w, raw_h = float(rc_w), float(rc_h)
            else:
                raw_w = float(disp.get("raw_width", 1920) or 1920)
                raw_h = float(disp.get("raw_height", 1080) or 1080)
            cn = self.crop_norm or [0.0, 0.0, 1.0, 1.0]
            ox = float(int(round(float(cn[0]) * raw_w)))
            oy = float(int(round(float(cn[1]) * raw_h)))

            def _norm_box(b):
                return [round((ox + b[0]) / raw_w, 5), round((oy + b[1]) / raw_h, 5),
                        round(b[2] / raw_w, 5), round(b[3] / raw_h, 5)]

            rec_norm = _norm_box(recognize_box)
            atk_norm = _norm_box(attack_box)
            # 识别范围内的怪物框：YOLO 输出在游戏裁剪帧坐标，映射到整帧归一化坐标
            prev_w = float(self.raw_size[0] or disp.get("work_width", 1280) or 1280)
            prev_h = float(self.raw_size[1] or disp.get("work_height", 720) or 720)
            pox = float(int(round(float(cn[0]) * prev_w)))
            poy = float(int(round(float(cn[1]) * prev_h)))
            dbg_objs = self.combat_world_debug.get("objects") if isinstance(self.combat_world_debug, dict) else []
            dbg_map = {}
            for d in dbg_objs or []:
                try:
                    dbg_map[int(d.get("id"))] = (float(d.get("dx", 0.0)), float(d.get("dy", 0.0)))
                except Exception:  # noqa: BLE001
                    continue

            def _contains(norm_box, cx, cy):
                return (norm_box[0] - 1e-4 <= cx <= norm_box[0] + norm_box[2] + 1e-4
                        and norm_box[1] - 1e-4 <= cy <= norm_box[1] + norm_box[3] + 1e-4)

            monsters = []
            all_monster_norm = []
            for o in (getattr(self.pipeline, "objects", None) or []):
                try:
                    mx1 = (pox + float(o.x1)) / prev_w
                    my1 = (poy + float(o.y1)) / prev_h
                    mx2 = (pox + float(o.x2)) / prev_w
                    my2 = (poy + float(o.y2)) / prev_h
                    mw, mh = mx2 - mx1, my2 - my1
                    if mw <= 0 or mh <= 0:
                        continue
                    all_monster_norm.append((mx1, my1, mx2, my2))
                    mcx, mcy = mx1 + mw / 2.0, my1 + mh / 2.0
                    if not _contains(rec_norm, mcx, mcy):
                        continue
                    oid = int(getattr(o, "id", 0))
                    if oid in dbg_map:
                        dx, dy = dbg_map[oid]
                    else:
                        # 统一到当前原生采集帧像素：怪物框已是整帧归一化，锚点是原生裁剪帧像素
                        dx = mcx * raw_w - (ox + sx)
                        dy = 0.0
                    dist = math.hypot(dx, dy)
                    monsters.append({
                        "id": oid,
                        "label": str(getattr(o, "label", "") or ""),
                        "box": [round(mx1, 5), round(my1, 5), round(mw, 5), round(mh, 5)],
                        "dx": round(dx, 1), "dy": round(dy, 1),
                        "dist": round(dist, 1),
                        "conf": round(float(getattr(o, "conf", 0.0) or 0.0), 3),
                        "in_attack_box": bool(_contains(atk_norm, mcx, mcy)),
                    })
                except Exception:  # noqa: BLE001
                    continue
            monsters.sort(key=lambda m: (m["dist"], abs(m["dx"]), m["id"]))
            for idx, m in enumerate(monsters):
                m["rank"] = idx + 1
            attack_order = [
                {"rank": m["rank"], "id": m["id"], "label": m["label"],
                 "dist": m["dist"], "in_attack_box": m["in_attack_box"]}
                for m in monsters
            ]
            # 前方检测框（参考 02 动作优化文档）：角色锚点中心 + 巡逻方向，任意重叠判怪
            ft_cfg = combat_cfg.get("front_target") or {}
            ft_enabled = bool(ft_cfg.get("enabled", False))
            front_payload = {"enabled": ft_enabled, "front_has_monster": False,
                             "decision": "patrol_jump_attack", "direction": 1}
            direction = self._resolve_patrol_direction()
            front_payload["direction"] = direction
            if ft_enabled:
                fcfg = FrontBoxConfig.from_dict(ft_cfg)
                cur_dims = self._raw_crop_dims()
                if cur_dims is not None:
                    af_w, af_h = cur_dims
                else:
                    fs_meta = list((anchor.meta or {}).get("frame_size") or []) if anchor else []
                    af_h = float(fs_meta[0]) if len(fs_meta) == 2 else float(raw_h)
                    af_w = float(fs_meta[1]) if len(fs_meta) == 2 else float(raw_w)
                char_cx = char_box[0] + char_box[2] / 2.0
                char_cy = char_box[1] + char_box[3] / 2.0
                fb = compute_front_box(char_cx, char_cy, direction, fcfg,
                                       frame_w=af_w, frame_h=af_h, scale_params=True)
                fb_norm = _norm_box([fb[0], fb[1], fb[2] - fb[0], fb[3] - fb[1]])
                front_has = any(box_hit(fb_norm, mb) for mb in all_monster_norm)
                now_f = time.monotonic()
                if front_has:
                    self._front_monster_seen_at = now_f
                lose_active = False
                if fcfg.monster_lose_ms > 0 and self._front_monster_seen_at > 0:
                    lose_active = (now_f - self._front_monster_seen_at) * 1000.0 <= fcfg.monster_lose_ms
                far_reaches = False
                far_x = None
                bounds = None
                try:
                    graph_f = getattr(self._fsm_worker, "_graph", None) if self._fsm_worker else None
                    if graph_f is not None:
                        from navigation.topology_service import TopologyService
                        feet_f = float((self.cfg.get("minimap") or {}).get("feet_offset", 56.0))
                        loc = TopologyService.platform_at(graph_f, float(self.wx), float(self.wy) + feet_f)
                        if loc.get("on_platform") and loc.get("platform_id") is not None:
                            node_f = graph_f.node(int(loc["platform_id"]))
                            if node_f is not None:
                                bounds = [float(node_f.x_min), float(node_f.x_max)]
                                far_x = far_point_world_x(float(self.wx), direction,
                                                          fcfg.x_px, fcfg.w_px, scale_px=1.0)
                                far_reaches = reaches_boundary(far_x, direction, bounds[0], bounds[1])
                except Exception:  # noqa: BLE001
                    far_reaches = False
                perception_ok = bool(self.character_anchor_detected and self.character_anchor_screen)
                decision = decide_action(perception_ok=perception_ok,
                                         strict_boundary_turn=False,
                                         front_has_monster=front_has,
                                         monster_lose_active=bool(lose_active and not front_has),
                                         far_reaches=bool(far_reaches))
                front_payload.update({
                    "front_box": fb_norm,
                    "front_box_raw": [round(float(v), 2) for v in fb],
                    "anchor_center_raw": [round(char_cx, 2), round(char_cy, 2)],
                    "front_has_monster": bool(front_has),
                    "monster_lose_active": bool(lose_active),
                    "far_point_world_x": None if far_x is None else round(float(far_x), 2),
                    "platform_bounds": bounds,
                    "far_reaches_boundary": bool(far_reaches),
                    "decision": decision,
                    "x_px": fcfg.x_px, "y_px": fcfg.y_px,
                    "w_px": fcfg.w_px, "h_px": fcfg.h_px,
                    "minimap_px_to_world": fcfg.minimap_px_to_world,
                })
            self.front_target = front_payload
            self.front_target_decision = str(front_payload.get("decision", "patrol_jump_attack"))
            return {
                "visible": True,
                "source": "character_anchor",
                "standard": std,
                "anchor_frame_size": list((anchor.meta or {}).get("frame_size") or []) if anchor else [],
                "anchor_point": [round(sx, 2), round(sy, 2)],
                "anchor_point_norm": [round((ox + sx) / raw_w, 5), round((oy + sy) / raw_h, 5)],
                "character_box": _norm_box(char_box),
                "nameplate_box": _norm_box(nameplate_box),
                "attack_box": atk_norm,
                "recognize_box": rec_norm,
                "front_target": front_payload,
                "monsters": monsters,
                "attack_order": attack_order,
                "in_range_count": len(monsters),
                "facing": int(self.facing.facing),
                "skill": str(sk.get("name", "basic")),
                "reach_x": reach_x, "behind_x": behind_x,
                "reach_y_up": up, "reach_y_down": down,
                "recognize_extra_x": ex, "recognize_extra_y": ey,
                "score": round(float(self.character_anchor_score), 3),
            }
        except Exception as exc:  # noqa: BLE001
            return {"visible": False, "reason": repr(exc)}

    def _snapshot(self, now: float) -> dict:
        ov_active = self.override_active
        return {
            "running": self.running,
            "mode": self.mode,
            "paused": self.mode in ("override", "human_paused"),
            "override_active": ov_active,
            "override_game_type": self.override_game_type if ov_active else "",
            "override_phase": self.override_phase if ov_active else "",
            "override_started_at": self.override_started_at if ov_active else 0.0,
            "human_paused": self.human_paused,
            "ticks": self.ticks,
            "last_tick_ms": round(self.last_tick_ms, 2),
            "objects": len(self.pipeline.objects),
            "vision": self.pipeline.stats(),
            "capture_fps": round(float(getattr(self.grabber, "capture_fps", 0.0) or 0.0), 1)
            if self.grabber is not None else 0.0,
            "map_id": self.map_id,
            "map_name": self.map_name,
            "is_town": bool(getattr(self.map_data, "is_town", False)) if self.map_data is not None else False,
            "map_ocr_text": self.map_ocr_text,
            "map_ocr_score": round(float(self.map_ocr_score), 3),
            "map_source": self.map_ocr_source,
            "tracker_available": bool(self.map_tracker_available),
            "tracker_found": bool(self.tracker_found),
            "tracker_scrolled": bool(self.tracker_scrolled),
            "tracker_norm_pos": [round(float(self.tracker_norm_pos[0]), 4),
                                 round(float(self.tracker_norm_pos[1]), 4)],
            "minimap_inner_box": list(self._minimap_box) if self._minimap_box else None,
            "minimap_overlay": {
                "box_norm": self._minimap_overlay_box_norm(),
                "found": bool(self.tracker_found),
                "scrolled": bool(self.tracker_scrolled),
                "localization_source": self.localization_source,
                "norm_pos": [round(float(self.tracker_norm_pos[0]), 4),
                             round(float(self.tracker_norm_pos[1]), 4)],
                "other_players": self._overlay_other_players,
                "portals": self._overlay_portals,
                "raw_position": list(self.raw_position),
                "position": [round(self.wx, 1), round(self.wy, 1)],
                "position_snap": self.position_snap,
            },
            "position_snap": self.position_snap,
            "raw_position": list(self.raw_position),
            "localization_source": self.localization_source,
            "character_anchor": {
                **self.anchor_status(),
                "detected": bool(self.character_anchor_detected),
                "used": bool(self.character_anchor_used),
                "screen": self.character_anchor_screen,
                "score": round(float(self.character_anchor_score), 3),
                "bbox": self.character_anchor_bbox,
            },
            "position": [round(self.wx, 1), round(self.wy, 1)],
            "facing": self.facing.facing,
            "facing_name": self.facing.facing_name,
            "facing_confidence": round(float(self.facing.confidence), 3),
            "is_facing_locked": bool(self.facing.is_facing_locked),
            "facing_source": self.facing.source,
            "attack_boxes": self._attack_boxes_payload(),
            "vision_overlay": self._vision_overlay_payload(),
            "front_target": dict(self.front_target or {}),
            "edge_fallback": (self.edge_detector.status() if self.edge_detector is not None
                              else {"available": False, "reason": "disabled"}),
            "recognize_range": {
                "extra_x": float((self.cfg.get("combat") or {}).get("recognize_extra_x", 100.0)),
                "extra_y": float((self.cfg.get("combat") or {}).get("recognize_extra_y", 100.0)),
            },
            "status": self._status_values(),
            "auto_combat": bool(getattr(self.combat, "auto_combat", True)),
            "patrol_mode": self.patrol_mode,
            "pending_patrol_mode": str(self._pending_patrol_mode or ""),
            "nav_params": {
                "speed_pct": float((self.cfg.get("physics") or {}).get("character_speed_pct", 100.0) or 100.0),
                "teleport_dist_x": float(
                    (self.cfg.get("physics") or {}).get("teleport_dist_x")
                    if (self.cfg.get("physics") or {}).get("teleport_dist_x") is not None
                    else getattr(self.physics, "teleport_dist_x", 180.0)),
                "cliff_margin_px": float((((self.cfg.get("navigation") or {}).get("cliff_margin_px"))
                                          if (self.cfg.get("navigation") or {}).get("cliff_margin_px") is not None
                                          else 12.0)),
            },
            "minimap_rect_norm": ((self.cfg.get("minimap") or {}).get("rect_norm")),
            "map_ocr_error": str(getattr(self.ocr_worker, "last_error", "") or ""),
            "skills": [{"name": s.name, "key": s.key,
                        "kind": (getattr(s, "kind", "") or ("support" if getattr(s, "is_support", False) else ("single" if getattr(s, "is_hold", False) else "aoe"))),
                        "reach_x": s.reach_x,
                        "behind_x": s.behind_x, "reach_y_up": s.reach_y_up,
                        "reach_y_down": s.reach_y_down, "cast_lock_ms": s.cast_lock_ms,
                        "min_targets": s.min_targets, "is_hold": s.is_hold,
                        "priority": int(getattr(s, "priority", 0) or 0),
                        "is_support": bool(getattr(s, "is_support", False)),
                        "interval_s": float(getattr(s, "interval_s", 0.0) or 0.0),
                        "jitter_ms": float(getattr(s, "jitter_ms", 0.0) or 0.0),
                        "tap_ms": int(getattr(s, "tap_ms", 50) or 50)}
                       for s in (getattr(self.combat, "skills", None) or [])],
            "random_ms": float(getattr(self.combat, "random_ms", 0.0) or 0.0),
            "cast_count": int(getattr(self.combat, "_cast_count", 0) or 0),
            "last_skill": str(getattr(self.combat, "last_skill_name", "") or ""),
            "keys": dict(self.cfg.get("keys") or {}),
            "preview_active": ov_active is False and self.preview_active(now),
            "preview_encodes": self.preview_encodes,
            "capture_crop_norm": list(self.crop_norm) if self.crop_norm else None,
            "raw_size": list(self.raw_size),
            "raw_capture_size": list(self.raw_capture_size),
            "crop_size": list(self.crop_size),
            "target_blocked": bool(self._target_block),
            "target_block_reason": self._target_block,
            "topology": self._topology_payload(),
            "calibration": (self.calibrator.status() if self.calibrator is not None else {}),
            "input": self.input_status(),
            "capture": self.capture_status(),
            "recognition": self._recognition_payload(),
            "combat_result": dict(getattr(self, "last_combat_result", {}) or {}),
            "combat_world": dict(getattr(self, "combat_world_debug", {}) or {}),
            "fsm_patrol": (self._fsm_worker.snapshot() if self._fsm_worker is not None else
                           {"running": False, "thread_alive": False, "fsm": {}, "last_error": ""}),
            "held_keys": (list(self.actions.held_keys())
                          if self.actions is not None and hasattr(self.actions, "held_keys") else []),
            "error": self.last_error,
        }

    def _minimap_overlay_box_norm(self):
        """Inner-box rect normalized to the /api/minimap_frame image view."""
        box = self.minimap_box_norm
        if not box:
            return None
        view = (self.cfg.get("minimap") or {}).get("rect_norm")
        if isinstance(view, (list, tuple)) and len(view) == 4:
            vx, vy, vw, vh = [float(v) for v in view]
        else:
            vx, vy, vw, vh = 0.0, 0.0, 1.0, 1.0
        if vw <= 0 or vh <= 0:
            return None
        return [round((float(box[0]) - vx) / vw, 5), round((float(box[1]) - vy) / vh, 5),
                round(float(box[2]) / vw, 5), round(float(box[3]) / vh, 5)]

    def status(self) -> dict:
        return self._snapshot(self.now_fn())

    # ---- loop ----
    def run_forever(self) -> None:
        period = 1.0 / 60.0
        next_t = self.now_fn()
        while self.running and not self._stop_event.is_set():
            try:
                self.tick()
            except Exception as exc:  # noqa: BLE001
                self.last_error = repr(exc)
            if self.override_active or self.human_paused:
                # low-power sleep while paused for minigame/human (20 Hz poll only)
                self._stop_event.wait(0.05)
                next_t = self.now_fn()
                continue
            next_t += period
            delay = next_t - self.now_fn()
            if delay > 0:
                self._stop_event.wait(min(delay, 0.05))
            else:
                next_t = self.now_fn()
