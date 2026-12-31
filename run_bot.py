"""CLI entrypoint: wires HID gateway, override server, runtime engine and localhost web console.

Graceful shutdown (SIGINT/SIGTERM/Ctrl+C) always releases all HID keys/buttons in a finally block.
"""
from __future__ import annotations

import argparse
import ctypes
import signal
import sys
import threading
import time
import webbrowser
from pathlib import Path

if getattr(sys, "frozen", False):
    # PyInstaller 封包：资源根目录为解包目录（onedir 下为 _internal）
    ROOT = Path(getattr(sys, "_MEIPASS", Path(sys.executable).resolve().parent))
else:
    ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cv2

cv2.setNumThreads(1)

from combat.combat_engine import CombatEngine
from kvm.capture_backend import build_frame_grabber
from kvm.character_actions import CharacterActions
from kvm.input_backend import build_hid_client
from kvm.override_server import OverrideServer
from vision.status_bar_reader import StatusBarReader
from vision.yolo_detector import OnnxYoloDetector, build_detector_from_config
from web.runtime_engine import RuntimeEngine, load_config
from web.server import BotWebServer


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="mxd_bot dual-machine KVM bot")
    ap.add_argument("--config", default=str(ROOT / "config" / "bot_config.json"),
                    help="path to bot_config.json")
    ap.add_argument("--web-host", default=None, help="loopback host override (default from config)")
    ap.add_argument("--web-port", type=int, default=None, help="web port override (default from config)")
    ap.add_argument("--no-web", action="store_true", help="disable the localhost web console")
    ap.add_argument("--open-browser", action="store_true",
                    help="open the local web console in the default browser after startup")
    ap.add_argument("--no-override", action="store_true", help="disable the minigame override TCP server")
    ap.add_argument("--ocr-probe", default="",
                    help="对指定图片执行一次 RapidOCR 自检并输出识别文本后退出")
    ap.add_argument("--ocr-roi", default="",
                    help="OCR 自检归一化裁剪区域 x1,y1,x2,y2（0..1）")
    ap.add_argument("--ocr-scale", type=float, default=3.0, help="OCR 自检裁剪图放大倍数")
    return ap.parse_args(argv)


def run_ocr_probe(args: argparse.Namespace) -> int:
    """独立 OCR 自检入口：用于验证封包后的 rapidocr 依赖与模型是否可用。"""
    import json

    import numpy as np

    from map_data.ocr_worker import _rapidocr_engine_factory

    try:
        if hasattr(sys.stdout, "reconfigure"):
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:  # noqa: BLE001
        pass
    path = Path(args.ocr_probe)
    if not path.is_file():
        print("[ocr-probe] 图片不存在: %s" % path)
        return 2
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
        img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    except Exception as exc:  # noqa: BLE001
        print("[ocr-probe] 图片读取失败: %r" % (exc,))
        return 2
    if img is None or getattr(img, "size", 0) == 0:
        print("[ocr-probe] 图片解码失败: %s" % path)
        return 2
    roi = str(args.ocr_roi or "").strip()
    if roi:
        try:
            x1, y1, x2, y2 = [float(v) for v in roi.split(",")]
            h, w = img.shape[:2]
            px1, py1 = max(0, int(x1 * w)), max(0, int(y1 * h))
            px2, py2 = min(w, int(x2 * w)), min(h, int(y2 * h))
            if px2 <= px1 or py2 <= py1:
                print("[ocr-probe] ROI 无效: %s" % roi)
                return 2
            img = img[py1:py2, px1:px2]
        except Exception as exc:  # noqa: BLE001
            print("[ocr-probe] ROI 解析失败: %r" % (exc,))
            return 2
    scale = float(args.ocr_scale or 1.0)
    if scale > 0 and abs(scale - 1.0) > 1e-3:
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    try:
        run = _rapidocr_engine_factory()
        items = run(img) or []
    except Exception as exc:  # noqa: BLE001
        print("[ocr-probe] OCR 引擎初始化/识别失败: %r" % (exc,))
        return 3
    out = [{"text": str(getattr(it, "text", "") or ""),
            "score": round(float(getattr(it, "score", 0.0) or 0.0), 4)} for it in items]
    print(json.dumps({"ok": True, "image": str(path), "shape": list(img.shape[:2]),
                      "items": out}, ensure_ascii=False))
    return 0


def build_components(cfg: dict, cfg_path: str | None = None):
    """Create wired runtime objects (does not start any thread or open sockets)."""
    hid_cfg = cfg.get("hid") or {}
    hid = build_hid_client(cfg)
    actions = CharacterActions(hid, cfg.get("keys") or {},
                               human_priority=bool(hid_cfg.get("human_priority", True)))
    actions.attach_human_listener()

    ov_cfg = cfg.get("override_server") or {}
    srv_host = str(ov_cfg.get("host", "127.0.0.1"))
    if srv_host not in ("127.0.0.1", "localhost", "::1"):
        srv_host = "127.0.0.1"
    override_srv = OverrideServer(
        actions, host=srv_host, port=int(ov_cfg.get("port", 24910)),
        default_ttl_ms=int(ov_cfg.get("default_ttl_ms", 2000)),
        min_ttl_ms=int(ov_cfg.get("min_ttl_ms", 500)),
        max_ttl_ms=int(ov_cfg.get("max_ttl_ms", 30000)))

    vis_cfg = cfg.get("vision") or {}
    detector = build_detector_from_config(vis_cfg)
    print("[run_bot] recognition method=%s (%s) weights=%s classes=%d ok=%s err=%s" % (
        getattr(detector, "profile_method", ""), getattr(detector, "profile_name", ""),
        detector.weights_path, len(detector.labels), detector.ok, detector.error))

    sb_cfg = cfg.get("status_bar") or {}
    status_reader = StatusBarReader(
        roi_norm=tuple(sb_cfg.get("roi_norm", (0.0, 0.92, 1.0, 0.08))),
        color_hz=float(sb_cfg.get("color_hz", 10.0)),
        ocr_hz=float(sb_cfg.get("ocr_hz", 0.5)))

    display = cfg.get("display") or {}
    work_size = (int(display.get("work_width", 1280)), int(display.get("work_height", 720)))
    grabber = build_frame_grabber(cfg, work_size=work_size)

    combat = CombatEngine(actions, cfg.get("combat") or {})

    engine = RuntimeEngine(cfg, cfg_path=cfg_path, grabber=grabber,
                           actions=actions, detector=detector,
                           combat_engine=combat, status_reader=status_reader,
                           override_server=override_srv)
    return {"hid": hid, "actions": actions, "override": override_srv, "detector": detector,
            "grabber": grabber, "combat": combat, "engine": engine}


def _enable_dpi_awareness() -> None:
    """本机窗口采集/键鼠映射需要物理像素坐标，避免 Windows 缩放导致坐标偏移。"""
    if sys.platform != "win32":
        return
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except Exception:  # noqa: BLE001
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:  # noqa: BLE001
            pass


def main(argv: list[str] | None = None) -> int:
    _enable_dpi_awareness()
    args = parse_args(argv)
    if args.ocr_probe:
        return run_ocr_probe(args)
    cfg = load_config(args.config)
    parts = build_components(cfg, cfg_path=args.config)
    hid = parts["hid"]
    actions = parts["actions"]
    override_srv = parts["override"]
    engine = parts["engine"]

    web_cfg = cfg.get("web") or {}
    web_host = args.web_host or str(web_cfg.get("host", "127.0.0.1"))
    if web_host not in ("127.0.0.1", "localhost", "::1"):
        print(f"[warn] web host {web_host!r} is not loopback; forcing 127.0.0.1")
        web_host = "127.0.0.1"
    web_port = int(args.web_port if args.web_port is not None else web_cfg.get("port", 8088))

    stop_evt = threading.Event()

    def _handle_signal(signum, _frame):
        print(f"\n[run_bot] signal {signum} received, shutting down...")
        stop_evt.set()

    for sig_name in ("SIGINT", "SIGTERM"):
        sig = getattr(signal, sig_name, None)
        if sig is not None:
            try:
                signal.signal(sig, _handle_signal)
            except (ValueError, OSError):
                pass

    web = None
    exit_code = 0
    try:
        hid.connect()
        if hasattr(hid, "describe"):
            print(f"[run_bot] HID connected: {hid.describe()}")
        elif hasattr(hid, "host"):
            print(f"[run_bot] HID gateway connected at {hid.host}:{hid.port}")
        else:
            st = hid.status() if hasattr(hid, "status") else {}
            print("[run_bot] input client: %s bound=%s err=%s" % (
                type(hid).__name__, st.get("bound"), st.get("last_error", "")))
        ov_enabled = bool(((cfg.get("override_server") or {}).get("enabled", True)))
        if not args.no_override and ov_enabled:
            override_srv.start()
            print(f"[run_bot] override server listening at {override_srv.host}:{override_srv.port}")
        engine.start()
        if engine.last_error:
            print(f"[run_bot] engine start warning: {engine.last_error}")
        if not args.no_web:
            web = BotWebServer(engine, web_host, web_port).start()
            url = f"http://{web_host}:{web.port}/"
            print(f"[run_bot] web console: {url}")
            if args.open_browser:
                def _open_browser(target: str = url) -> None:
                    time.sleep(0.8)
                    try:
                        webbrowser.open(target)
                    except Exception:  # noqa: BLE001
                        pass
                threading.Thread(target=_open_browser, daemon=True).start()
        print("[run_bot] running, press Ctrl+C to stop")
        while not stop_evt.is_set():
            time.sleep(0.2)
    except KeyboardInterrupt:
        pass
    except Exception as exc:  # noqa: BLE001
        print(f"[run_bot] fatal: {exc!r}")
        exit_code = 1
    finally:
        try:
            if web is not None:
                web.stop()
        except Exception:  # noqa: BLE001
            pass
        try:
            if not args.no_override and bool(((cfg.get("override_server") or {}).get("enabled", True))):
                override_srv.stop()
        except Exception:  # noqa: BLE001
            pass
        try:
            engine.stop()
        except Exception:  # noqa: BLE001
            pass
        try:
            actions.release_all(bypass=True)
        except Exception:  # noqa: BLE001
            pass
        try:
            hid.close()
        except Exception:  # noqa: BLE001
            pass
        print("[run_bot] shutdown complete, all inputs released")
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
