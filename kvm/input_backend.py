"""输入后端工厂：在飞易来 HID 模式与本机窗口键鼠模式之间切换。"""
from __future__ import annotations

from kvm.feiyilai_client import FeiyilaiHidClient
from kvm.hid_client import KvmHidClient
from kvm.local_window_client import LocalWindowHidClient

MODE_HID = "hid"
MODE_LOCAL_WINDOW = "local_window"
VALID_MODES = (MODE_HID, MODE_LOCAL_WINDOW)


def normalize_input_mode(mode: str | None) -> str:
    m = str(mode or MODE_HID).strip().lower()
    if m in ("local", "window", "local_keyboard_mouse", "local_mouse_keyboard", "本机"):
        return MODE_LOCAL_WINDOW
    if m in ("hardware", "feiyilai", "hid"):
        return MODE_HID
    if m not in VALID_MODES:
        raise ValueError("input mode must be 'hid' or 'local_window'")
    return m


def config_input_mode(cfg: dict | None) -> str:
    cfg = cfg or {}
    raw = (cfg.get("input") or {}).get("mode")
    if raw is None:
        raw = (cfg.get("hid") or {}).get("input_mode", MODE_HID)
    try:
        return normalize_input_mode(raw)
    except Exception:  # noqa: BLE001
        return MODE_HID


def build_hid_client(cfg: dict | None):
    """按配置构建输入客户端；默认 HID 模式保持原有行为。"""
    cfg = cfg or {}
    mode = config_input_mode(cfg)
    if mode == MODE_LOCAL_WINDOW:
        icfg = dict((cfg.get("input") or {}).get("local_window") or {})
        if not icfg.get("title_keywords"):
            auto = ((cfg.get("capture") or {}).get("auto_locate") or {})
            icfg["title_keywords"] = list(auto.get("keywords") or ["冒险岛怀旧服", "冒险岛"])
        return LocalWindowHidClient(icfg)
    hid_cfg = cfg.get("hid") or {}
    backend = str(hid_cfg.get("backend", "feiyilai")).lower()
    if backend in ("feiyilai", "direct", "hid"):
        return FeiyilaiHidClient(
            vid=hid_cfg.get("vid", "0x3553"), pid=hid_cfg.get("pid", "0xFC03"),
            index=int(hid_cfg.get("device_index", 0)),
            timeout_s=float(hid_cfg.get("timeout_s", 3.0)))
    return KvmHidClient(
        str(hid_cfg.get("host", "127.0.0.1")), int(hid_cfg.get("port", 24900)),
        timeout_s=float(hid_cfg.get("timeout_s", 3.0)),
        auth_token=str(hid_cfg.get("auth_token", "")))
