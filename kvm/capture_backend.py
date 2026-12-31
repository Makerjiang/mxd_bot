"""画面采集后端工厂：采集卡（DirectShow）/ 共享内存 / 本机窗口采集。"""
from __future__ import annotations

from kvm.direct_capture import DirectCaptureGrabber
from kvm.local_window_capture import LocalWindowGrabber
from kvm.shm_capture import KvmFrameGrabber


def config_capture_backend(cfg: dict | None) -> str:
    cap = (cfg or {}).get("capture") or {}
    b = str(cap.get("backend", "directshow")).strip().lower()
    if b in ("local_window", "window", "screen", "desktop", "local"):
        return "local_window"
    if b in ("directshow", "direct", "dshow", "capture", "capture_card"):
        return "directshow"
    return "shm"


def build_frame_grabber(cfg: dict | None, work_size: tuple[int, int] | None = None):
    """按配置构建采集器；默认保持原有采集卡/共享内存逻辑。"""
    cfg = cfg or {}
    cap = cfg.get("capture") or {}
    shm_cfg = cfg.get("shm") or {}
    backend = config_capture_backend(cfg)
    if backend == "local_window":
        lc = dict(cap.get("local_window") or {})
        if not lc.get("title_keywords"):
            auto = (cap.get("auto_locate") or {})
            lc["title_keywords"] = list(auto.get("keywords") or ["冒险岛怀旧服", "冒险岛"])
        return LocalWindowGrabber(
            title_keywords=lc.get("title_keywords"),
            class_contains=str(lc.get("class_contains", "") or ""),
            capture_method=str(lc.get("capture_method", "auto") or "auto"),
            black_fallback=bool(lc.get("black_fallback", True)),
            target_fps=float(cap.get("target_fps", shm_cfg.get("target_fps", 30))),
            work_size=work_size)
    if backend == "directshow":
        return DirectCaptureGrabber(
            index=int(cap.get("device_index", 0)),
            driver=str(cap.get("driver", "dshow")),
            width=int(cap.get("width", 1920)),
            height=int(cap.get("height", 1080)),
            fps=int(cap.get("fps", 60)),
            pixel_format=str(cap.get("pixel_format", "MJPG")),
            target_fps=float(cap.get("target_fps", shm_cfg.get("target_fps", 60))),
            work_size=work_size)
    return KvmFrameGrabber(
        shm_name=str(shm_cfg.get("name", "LocalKVM_Frame_v1")),
        target_fps=float(shm_cfg.get("target_fps", 60)),
        work_size=work_size)
