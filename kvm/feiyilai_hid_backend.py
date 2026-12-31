#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""飞易来纯 HID 后端：按 VID/PID 直接打开 HID 设备收发报文，不加载 msdk.dll。

报文格式由 msdk.dll 1.0.2025.1124 反汇编还原（见 feiyilai_hid_protocol.md）：

    WriteFile(handle, report, OutputReportByteLength)
    report = 00 | CMD | 00 00 | LEN | payload…            （report[0] 是 Report ID=0）

    CMD 0x00 输入上报
        payload = 80 | mods | 00 | k1..k6        键盘，9 字节
                = 04 | buttons | dx | dy | wheel 相对/按键/滚轮，5 字节（i8）
                = 06 | buttons | x:i16LE | y:i16LE | 00   绝对，7 字节，x=px*0x7FFF/(w-1)
    CMD 0xAB + "aZ"        打开握手，随后 HidD_GetFeature 读回
    CMD 0xFF + [0x17]      初始化（握手后立即发）
    CMD 0xFF + 33 字节     绝对模式开关：payload[5]=0xFF 绝对 / 0x01 相对

buttons 位：bit0 左、bit1 右、bit2 中；键盘 mods 位：bit0 LCtrl…bit7 RGUI（HID 0xE0..0xE7）。

只有本后端（或 msdk 后端）可以持有设备，二者不要同时打开。
"""

from __future__ import annotations

import ctypes
import os
import struct
from ctypes import wintypes as wt
from typing import Any, Callable, Protocol

DEFAULT_VID = 0x3553
DEFAULT_PID = 0xFC03

CMD_INPUT = 0x00
CMD_CTRL = 0xAA
CMD_QUERY = 0xAB
CMD_CFG = 0xFF

RT_KEYBOARD = 0x80
RT_REL = 0x04
RT_ABS = 0x06

BTN_LEFT, BTN_RIGHT, BTN_MIDDLE = 0x01, 0x02, 0x04

GENERIC_READ = 0x80000000
GENERIC_WRITE = 0x40000000
FILE_SHARE_READ = 0x00000001
FILE_SHARE_WRITE = 0x00000002
OPEN_EXISTING = 3
DIGCF_PRESENT = 0x02
DIGCF_DEVICEINTERFACE = 0x10
INVALID_HANDLE_VALUE = ctypes.c_void_p(-1).value


class HidError(RuntimeError):
    pass


# ------------------------------------------------------------------ Win32 绑定
class GUID(ctypes.Structure):
    _fields_ = [("Data1", wt.DWORD), ("Data2", wt.WORD), ("Data3", wt.WORD),
                ("Data4", ctypes.c_ubyte * 8)]


class SP_DEVICE_INTERFACE_DATA(ctypes.Structure):
    _fields_ = [("cbSize", wt.DWORD), ("InterfaceClassGuid", GUID),
                ("Flags", wt.DWORD), ("Reserved", ctypes.c_void_p)]


class SP_DEVICE_INTERFACE_DETAIL_DATA_W(ctypes.Structure):
    # cbSize 必须等于 sizeof(SP_DEVICE_INTERFACE_DETAIL_DATA_W)（x64 上是 8），
    # 真实路径缓冲自己按 SetupDiGetDeviceInterfaceDetailW 返回的 need 分配。
    _fields_ = [("cbSize", wt.DWORD), ("DevicePath", ctypes.c_wchar * 1)]


class HIDD_ATTRIBUTES(ctypes.Structure):
    _fields_ = [("Size", wt.ULONG), ("VendorID", wt.USHORT), ("ProductID", wt.USHORT),
                ("VersionNumber", wt.USHORT)]


class HIDP_CAPS(ctypes.Structure):
    _fields_ = [("Usage", wt.USHORT), ("UsagePage", wt.USHORT),
                ("InputReportByteLength", wt.USHORT), ("OutputReportByteLength", wt.USHORT),
                ("FeatureReportByteLength", wt.USHORT), ("Reserved", wt.USHORT * 17),
                ("NumberLinkCollectionNodes", wt.USHORT), ("NumberInputButtonCaps", wt.USHORT),
                ("NumberInputValueCaps", wt.USHORT), ("NumberInputDataIndices", wt.USHORT),
                ("NumberOutputButtonCaps", wt.USHORT), ("NumberOutputValueCaps", wt.USHORT),
                ("NumberOutputDataIndices", wt.USHORT), ("NumberFeatureButtonCaps", wt.USHORT),
                ("NumberFeatureValueCaps", wt.USHORT), ("NumberFeatureDataIndices", wt.USHORT)]


if os.name == "nt":
    _setupapi = ctypes.WinDLL("setupapi", use_last_error=True)
    _hid = ctypes.WinDLL("hid", use_last_error=True)
    _kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

    _setupapi.SetupDiGetClassDevsW.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p,
                                               ctypes.c_void_p, wt.DWORD]
    _setupapi.SetupDiGetClassDevsW.restype = ctypes.c_void_p
    _setupapi.SetupDiEnumDeviceInterfaces.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(GUID), wt.DWORD,
        ctypes.POINTER(SP_DEVICE_INTERFACE_DATA)]
    _setupapi.SetupDiEnumDeviceInterfaces.restype = wt.BOOL
    _setupapi.SetupDiGetDeviceInterfaceDetailW.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(SP_DEVICE_INTERFACE_DATA), ctypes.c_void_p,
        wt.DWORD, ctypes.POINTER(wt.DWORD), ctypes.c_void_p]
    _setupapi.SetupDiGetDeviceInterfaceDetailW.restype = wt.BOOL
    _setupapi.SetupDiDestroyDeviceInfoList.argtypes = [ctypes.c_void_p]
    _setupapi.SetupDiDestroyDeviceInfoList.restype = wt.BOOL

    _hid.HidD_GetHidGuid.argtypes = [ctypes.POINTER(GUID)]
    _hid.HidD_GetAttributes.argtypes = [ctypes.c_void_p, ctypes.POINTER(HIDD_ATTRIBUTES)]
    _hid.HidD_GetAttributes.restype = wt.BOOL
    _hid.HidD_GetProductString.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p, wt.ULONG]
    _hid.HidD_GetProductString.restype = wt.BOOL
    _hid.HidD_GetManufacturerString.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p, wt.ULONG]
    _hid.HidD_GetManufacturerString.restype = wt.BOOL
    _hid.HidD_GetSerialNumberString.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p, wt.ULONG]
    _hid.HidD_GetSerialNumberString.restype = wt.BOOL
    _hid.HidD_GetPreparsedData.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
    _hid.HidD_GetPreparsedData.restype = wt.BOOL
    _hid.HidD_FreePreparsedData.argtypes = [ctypes.c_void_p]
    _hid.HidD_FreePreparsedData.restype = wt.BOOL
    _hid.HidP_GetCaps.argtypes = [ctypes.c_void_p, ctypes.POINTER(HIDP_CAPS)]
    _hid.HidP_GetCaps.restype = ctypes.c_long
    _hid.HidD_GetFeature.argtypes = [ctypes.c_void_p, ctypes.c_void_p, wt.ULONG]
    _hid.HidD_GetFeature.restype = wt.BOOL
    _hid.HidD_SetFeature.argtypes = [ctypes.c_void_p, ctypes.c_void_p, wt.ULONG]
    _hid.HidD_SetFeature.restype = wt.BOOL

    _kernel32.CreateFileW.argtypes = [ctypes.c_wchar_p, wt.DWORD, wt.DWORD, ctypes.c_void_p,
                                      wt.DWORD, wt.DWORD, ctypes.c_void_p]
    _kernel32.CreateFileW.restype = ctypes.c_void_p
    _kernel32.CloseHandle.argtypes = [ctypes.c_void_p]
    _kernel32.CloseHandle.restype = wt.BOOL
    _kernel32.WriteFile.argtypes = [ctypes.c_void_p, ctypes.c_void_p, wt.DWORD,
                                    ctypes.POINTER(wt.DWORD), ctypes.c_void_p]
    _kernel32.WriteFile.restype = wt.BOOL


def _open_path(path: str) -> int:
    handle = _kernel32.CreateFileW(path, GENERIC_READ | GENERIC_WRITE,
                                   FILE_SHARE_READ | FILE_SHARE_WRITE, None,
                                   OPEN_EXISTING, 0, None)
    if not handle or handle == INVALID_HANDLE_VALUE:
        raise HidError(f"CreateFileW 失败 ({ctypes.get_last_error()}): {path}")
    return handle


def _close(handle: int) -> None:
    try:
        _kernel32.CloseHandle(ctypes.c_void_p(handle))
    except Exception:  # noqa: BLE001
        pass


def _caps(handle: int) -> HIDP_CAPS:
    preparsed = ctypes.c_void_p()
    if not _hid.HidD_GetPreparsedData(ctypes.c_void_p(handle), ctypes.byref(preparsed)):
        raise HidError("HidD_GetPreparsedData 失败")
    try:
        caps = HIDP_CAPS()
        hidp_status = _hid.HidP_GetCaps(preparsed, ctypes.byref(caps))
        if hidp_status < 0:
            raise HidError(f"HidP_GetCaps 失败 status={hidp_status}")
        return caps
    finally:
        _hid.HidD_FreePreparsedData(preparsed)


def enumerate_hid(vid: int, pid: int) -> list[dict[str, Any]]:
    """枚举匹配 VID/PID 的 HID 接口（已打开验证 caps），返回描述列表。"""
    guid = GUID()
    _hid.HidD_GetHidGuid(ctypes.byref(guid))
    devs = _setupapi.SetupDiGetClassDevsW(ctypes.byref(guid), None, None,
                                          DIGCF_PRESENT | DIGCF_DEVICEINTERFACE)
    out: list[dict[str, Any]] = []
    if devs == INVALID_HANDLE_VALUE:
        raise HidError("SetupDiGetClassDevsW 失败")
    try:
        index = 0
        while True:
            iface = SP_DEVICE_INTERFACE_DATA()
            iface.cbSize = ctypes.sizeof(SP_DEVICE_INTERFACE_DATA)
            if not _setupapi.SetupDiEnumDeviceInterfaces(devs, None, ctypes.byref(guid), index,
                                                         ctypes.byref(iface)):
                break
            index += 1
            need = wt.DWORD()
            _setupapi.SetupDiGetDeviceInterfaceDetailW(devs, ctypes.byref(iface), None, 0,
                                                       ctypes.byref(need), None)
            if need.value == 0:
                continue
            buf = ctypes.create_string_buffer(need.value)
            detail = ctypes.cast(buf, ctypes.POINTER(SP_DEVICE_INTERFACE_DETAIL_DATA_W))
            detail.contents.cbSize = ctypes.sizeof(SP_DEVICE_INTERFACE_DETAIL_DATA_W)
            if not _setupapi.SetupDiGetDeviceInterfaceDetailW(devs, ctypes.byref(iface), buf,
                                                              need.value, None, None):
                continue
            # 结构里 DevicePath 是变长数组，按偏移 4 后的 UTF-16 解到第一个 \0
            path = buf.raw[4:].decode("utf-16-le", "ignore").split("\x00", 1)[0]
            try:
                handle = _open_path(path)
            except HidError:
                continue
            try:
                attrs = HIDD_ATTRIBUTES()
                attrs.Size = ctypes.sizeof(HIDD_ATTRIBUTES)
                if not _hid.HidD_GetAttributes(ctypes.c_void_p(handle), ctypes.byref(attrs)):
                    continue
                if attrs.VendorID != vid or attrs.ProductID != pid:
                    continue
                caps = _caps(handle)
                product, manufacturer, serial = "", "", ""
                pbuf = ctypes.create_unicode_buffer(256)
                if _hid.HidD_GetProductString(ctypes.c_void_p(handle), pbuf, ctypes.sizeof(pbuf)):
                    product = pbuf.value
                mbuf = ctypes.create_unicode_buffer(256)
                if _hid.HidD_GetManufacturerString(ctypes.c_void_p(handle), mbuf,
                                                   ctypes.sizeof(mbuf)):
                    manufacturer = mbuf.value
                sbuf = ctypes.create_unicode_buffer(256)
                if _hid.HidD_GetSerialNumberString(ctypes.c_void_p(handle), sbuf,
                                                   ctypes.sizeof(sbuf)):
                    serial = sbuf.value
                out.append({
                    "path": path, "vid": attrs.VendorID, "pid": attrs.ProductID,
                    "version": attrs.VersionNumber, "product": product,
                    "manufacturer": manufacturer, "serial": serial,
                    "usage_page": caps.UsagePage, "usage": caps.Usage,
                    "output_len": caps.OutputReportByteLength,
                    "feature_len": caps.FeatureReportByteLength,
                    "input_len": caps.InputReportByteLength,
                })
            finally:
                _close(handle)
    finally:
        _setupapi.SetupDiDestroyDeviceInfoList(devs)
    return out


# ------------------------------------------------------------------ 传输层
class Transport(Protocol):
    def write(self, report: bytes) -> None: ...
    def get_feature(self, size: int) -> bytes: ...
    def close(self) -> None: ...


class RealTransport:
    """真实 HID 句柄；report 长度自动补齐到 OutputReportByteLength。"""

    def __init__(self, path: str):
        self.path = path
        self.handle = _open_path(path)
        caps = _caps(self.handle)
        self.out_len = caps.OutputReportByteLength or 65
        self.feature_len = caps.FeatureReportByteLength or 65

    def write(self, report: bytes) -> None:
        buf = bytes(report)
        if len(buf) < self.out_len:
            buf += b"\x00" * (self.out_len - len(buf))
        buf = buf[:self.out_len]
        written = wt.DWORD()
        ok = _kernel32.WriteFile(ctypes.c_void_p(self.handle), buf, len(buf),
                                 ctypes.byref(written), None)
        if not ok or written.value != len(buf):
            raise HidError(f"WriteFile 失败 err={ctypes.get_last_error()} "
                           f"written={written.value}/{len(buf)}")

    def get_feature(self, size: int | None = None) -> bytes:
        n = size or self.feature_len
        data = ctypes.create_string_buffer(n)
        data[0:1] = b"\x00"
        if not _hid.HidD_GetFeature(ctypes.c_void_p(self.handle), data, n):
            raise HidError(f"HidD_GetFeature 失败 err={ctypes.get_last_error()}")
        return bytes(data.raw)

    def close(self) -> None:
        _close(self.handle)


class LoopbackTransport:
    """自检用：记录报文，可按脚本返回 feature 数据。"""

    def __init__(self, feature_reply: bytes = b"", fail_write: bool = False):
        self.reports: list[bytes] = []
        self.feature_calls = 0
        self._reply = feature_reply
        self._fail = fail_write
        self.closed = False

    def write(self, report: bytes) -> None:
        if self._fail:
            raise HidError("模拟写失败")
        self.reports.append(bytes(report))

    def get_feature(self, size: int | None = None) -> bytes:
        self.feature_calls += 1
        n = size or 65
        return (self._reply + b"\x00" * n)[:n]

    def close(self) -> None:
        self.closed = True


# ------------------------------------------------------------------ 报文构造
def frame(cmd: int, payload: bytes) -> bytes:
    if len(payload) > 255:
        raise HidError("payload 超过 255 字节")
    return bytes([0x00, cmd, 0x00, 0x00, len(payload)]) + payload


def keyboard_payload(mods: int, keys: list[int]) -> bytes:
    slots = (list(keys) + [0] * 6)[:6]
    return bytes([RT_KEYBOARD, mods & 0xFF, 0x00, *slots])


def rel_payload(buttons: int, dx: int = 0, dy: int = 0, wheel: int = 0) -> bytes:
    clamp = lambda v: max(-127, min(127, int(v)))  # noqa: E731
    return bytes([RT_REL, buttons & 0x07]) + struct.pack("bbb", clamp(dx), clamp(dy), clamp(wheel))


def abs_payload(buttons: int, x: int, y: int, width: int, height: int) -> bytes:
    """x,y 是像素；按 msdk 的公式缩放到 0..0x7FFF，小端存放。"""
    width = max(2, int(width))
    height = max(2, int(height))
    sx = max(0, min(width - 1, int(x))) * 0x7FFF // (width - 1)
    sy = max(0, min(height - 1, int(y))) * 0x7FFF // (height - 1)
    return bytes([RT_ABS, buttons & 0x07]) + struct.pack("<HH", sx, sy) + b"\x00"


def abs_cfg_payload(absolute: bool) -> bytes:
    payload = bytearray(33)
    payload[5] = 0xFF if absolute else 0x01
    return bytes(payload)


# ------------------------------------------------------------------ 后端
class HidBackend:
    """按 VID/PID 打开飞易来 HID 设备并输出键鼠；接口与 MsdkBackend 兼容。"""

    def __init__(self, vid: int, pid: int, log: Callable[[str, dict], None],
                 transport: Transport | None = None, index: int = 0,
                 handshake: bool = True, read_after_input: bool = True):
        self.log = log
        self.vid, self.pid = vid, pid
        self._mods = 0
        self._keys: list[int] = []
        self._buttons = 0
        self.read_after_input = read_after_input
        self.abs_size: tuple[int, int] | None = None
        self.open_desc = f"HID {vid:04X}:{pid:04X}"

        if transport is None:
            devices = enumerate_hid(vid, pid)
            if not devices:
                raise HidError(f"未找到 VID_{vid:04X}&PID_{pid:04X} 的 HID 设备")
            for i, item in enumerate(devices):
                self.log("hid_candidate", {"index": i, "path": item["path"],
                                           "product": item["product"],
                                           "usage_page": hex(item["usage_page"]),
                                           "out_len": item["output_len"],
                                           "feature_len": item["feature_len"]})
            chosen = devices[min(index, len(devices) - 1)]
            transport = RealTransport(chosen["path"])
            self.product = chosen["product"]
            self.serial = chosen["serial"]
        else:
            self.product = "loopback"
            self.serial = ""
        self.t = transport
        if handshake:
            self._handshake()
        self.log("device_opened", {"via": self.open_desc, "product": self.product,
                                   "serial": self.serial, "handshake": handshake})

    # -- 初始化 -------------------------------------------------------
    def _send(self, cmd: int, payload: bytes, read_feature: bool = True) -> bytes:
        self.t.write(frame(cmd, payload))
        if read_feature:
            try:
                return self.t.get_feature()
            except HidError as exc:
                self.log("feature_read_failed", {"cmd": hex(cmd), "error": str(exc)})
        return b""

    def _handshake(self) -> None:
        reply = self._send(CMD_QUERY, b"aZ")
        self.log("handshake_query", {"reply_head": reply[:16].hex()})
        self._send(CMD_CFG, b"\x17")
        self.log("handshake_init", {"ok": True})

    def set_absolute(self, absolute: bool = True) -> None:
        self._send(CMD_CFG, abs_cfg_payload(absolute))
        self.log("absolute_mode", {"absolute": absolute})

    # -- 能力 ---------------------------------------------------------
    def capabilities(self) -> dict[str, Any]:
        return {"code_types": ["hid"], "wheel": True, "relative": True,
                "absolute": True, "buttons": ["left", "right", "middle"],
                "type_text": True, "backend": "hid"}

    # -- 原语 ---------------------------------------------------------
    def _input(self, payload: bytes) -> None:
        """输入上报；SDK 每发一帧都紧跟一次 HidD_GetFeature 取确认，这里照做。"""
        self.t.write(frame(CMD_INPUT, payload))
        if self.read_after_input:
            try:
                self.t.get_feature()
            except HidError as exc:
                self.log("input_ack_failed", {"error": str(exc)})

    def _send_keyboard(self) -> None:
        self._input(keyboard_payload(self._mods, self._keys))

    def _send_mouse(self, dx: int = 0, dy: int = 0, wheel: int = 0) -> None:
        self._input(rel_payload(self._buttons, dx, dy, wheel))

    def key(self, code: int, down: bool, code_type: str = "hid") -> None:
        if code_type not in ("hid",):
            raise HidError("纯 HID 后端只接受 USB HID usage 码")
        code = int(code) & 0xFF
        if 0xE0 <= code <= 0xE7:                    # 修饰键进 mods 字节
            bit = 1 << (code - 0xE0)
            self._mods = (self._mods | bit) if down else (self._mods & ~bit)
        else:
            if down:
                if code not in self._keys:
                    if len(self._keys) >= 6:
                        self.log("key_slots_full", {"dropped": self._keys[0], "new": code})
                        self._keys.pop(0)
                    self._keys.append(code)
            elif code in self._keys:
                self._keys.remove(code)
        self._send_keyboard()

    def button(self, button: str, down: bool) -> None:
        # 实测：盒子在绝对模式下按键/抬起也吃 0x04 相对报文（dx=dy=0，只带 buttons 位），
        # 想在 0x06 绝对报文里塞 buttons 位是无效的。
        bit = {"left": BTN_LEFT, "right": BTN_RIGHT, "middle": BTN_MIDDLE}[button]
        self._buttons = (self._buttons | bit) if down else (self._buttons & ~bit)
        self._send_mouse()

    def move_abs(self, x: int, y: int, width: int, height: int) -> None:
        if self.abs_size != (width, height):
            self.set_absolute(True)                 # 首次/换分辨率都要重下绝对配置
            self.abs_size = (int(width), int(height))
        self._input(abs_payload(self._buttons, x, y, width, height))

    def move_rel(self, dx: int, dy: int) -> None:
        if int(dx) == 0 and int(dy) == 0:
            return
        self._send_mouse(int(dx), int(dy))

    def wheel(self, delta: int) -> None:
        self._send_mouse(0, 0, int(delta))

    def release_all(self) -> None:
        self._mods = 0
        self._keys.clear()
        self._buttons = 0
        try:
            self._send_keyboard()
            self._send_mouse()
        except HidError as exc:
            self.log("release_failed", {"error": str(exc)})

    def close(self) -> None:
        try:
            self.release_all()
        finally:
            self.t.close()


# ------------------------------------------------------------------ 自检
def self_test() -> int:
    failures: list[str] = []

    def check(name: str, cond: bool, detail: str = "") -> None:
        print(f"  {'PASS' if cond else 'FAIL'}  {name}" + ("" if cond else f"  {detail}"))
        if not cond:
            failures.append(name)

    log = lambda ev, d=None: None  # noqa: E731
    print("纯 HID 后端自检（Loopback，不碰硬件）")

    print("[1] 报文布局")
    check("frame 头", frame(CMD_INPUT, b"\x04\x00\x00\x00\x00")[:5]
          == b"\x00\x00\x00\x00\x05")
    check("键盘 9 字节", keyboard_payload(0x02, [0x04]) == b"\x80\x02\x00\x04\x00\x00\x00\x00\x00")
    check("相对 5 字节", rel_payload(0x01, 10, -5, 1) == b"\x04\x01\x0a\xfb\x01")
    check("相对限幅 -128→-127", rel_payload(0, -300)[2] == 0x81)
    abs_center = abs_payload(0, 960, 540, 1920, 1080)
    check("绝对 7 字节", len(abs_center) == 7 and abs_center[0] == 0x06)
    cx = struct.unpack("<H", abs_center[2:4])[0]
    check("绝对坐标单调且居中(≈0x4000±0x20)", abs(cx - 0x4000) <= 0x20, hex(cx))
    check("左上角=0", struct.unpack("<HH", abs_payload(0, 0, 0, 1920, 1080)[2:6]) == (0, 0))
    check("绝对右下角=0x7FFF",
          struct.unpack("<H", abs_payload(0, 1919, 1079, 1920, 1080)[2:4])[0] == 0x7FFF)
    check("绝对模式 payload[5]=0xFF", abs_cfg_payload(True)[5] == 0xFF)
    check("相对模式 payload[5]=0x01", abs_cfg_payload(False)[5] == 0x01)

    print("[2] 键盘状态机")
    t = LoopbackTransport()
    be = HidBackend(DEFAULT_VID, DEFAULT_PID, log, transport=t, handshake=True)
    t.reports.clear()
    be.key(0x04, True)
    check("按下 A -> [80 00 00 04 0 0 0 0 0]",
          t.reports[-1][5:] == b"\x80\x00\x00\x04\x00\x00\x00\x00\x00", t.reports[-1].hex())
    be.key(0xE1, True)
    check("按下 LShift -> mods=0x02", t.reports[-1][6] == 0x02 and t.reports[-1][8] == 0x04)
    be.key(0x04, False)
    check("抬起 A 后空槽", t.reports[-1][8] == 0 and t.reports[-1][6] == 0x02)
    for code in (0x05, 0x06, 0x07, 0x08, 0x09, 0x0A):
        be.key(code, True)
    be.key(0x0B, True)
    check("第 7 键挤掉最旧（槽位上限 6）", 0x05 not in t.reports[-1][8:14]
          and 0x0B in t.reports[-1][8:14], str(t.reports[-1][8:14]))

    print("[3] 鼠标状态与顺序")
    t.reports.clear()
    be.button("left", True)
    check("左键按下 -> buttons=0x01", t.reports[-1][5] == 0x04 and t.reports[-1][6] == 0x01)
    be.button("middle", True)
    check("中键叠加 -> 0x05", t.reports[-1][6] == 0x05)
    be.move_rel(7, -3)
    check("相对移动带住按键位", t.reports[-1][6:9] == b"\x05\x07\xfd", t.reports[-1][6:9].hex())
    be.wheel(2)
    check("滚轮第 5 字节", t.reports[-1][9] == 0x02, t.reports[-1].hex())
    be.button("left", False)
    be.button("middle", False)
    check("全部抬起 -> 0x00", t.reports[-1][6] == 0x00)

    print("[4] 绝对模式切换与分辨率")
    t.reports.clear()
    be2 = HidBackend(DEFAULT_VID, DEFAULT_PID, log, transport=LoopbackTransport())
    be2.key(0x04, True)
    check("握手产生 2 条报文 + 键盘", len(be2.t.reports) == 3, str(len(be2.t.reports)))
    check("握手第 1 条 = AB 'aZ'", be2.t.reports[0][:7] == b"\x00\xab\x00\x00\x02aZ",
          be2.t.reports[0].hex())
    check("握手第 2 条 = FF 0x17", be2.t.reports[1][:6] == b"\x00\xff\x00\x00\x01\x17",
          be2.t.reports[1].hex())
    be2.t.reports.clear()
    be2.move_abs(100, 200, 1920, 1080)
    check("首次绝对移动先发 FF 配置", be2.t.reports[0][1] == CMD_CFG and
          be2.t.reports[0][5 + 5] == 0xFF, be2.t.reports[0].hex())
    check("随后 0x06 绝对报文", be2.t.reports[1][5] == 0x06)
    be2.t.reports.clear()
    be2.move_abs(101, 201, 1920, 1080)
    check("同分辨率不重复配置", len(be2.t.reports) == 1, str(be2.t.reports))
    be2.t.reports.clear()
    be2.move_abs(50, 50, 2560, 1440)
    check("分辨率变化重新配置", len(be2.t.reports) == 2)

    print("[5] 全释放")
    be2.t.reports.clear()
    be2.key(0x04, True)
    be2.button("right", True)
    be2.release_all()
    tail = be2.t.reports[-2:]
    check("发空键盘报文", tail[0][5:] == b"\x80\x00\x00\x00\x00\x00\x00\x00\x00", tail[0].hex())
    check("发空鼠标报文", tail[1][5] == 0x04 and tail[1][6] == 0x00, tail[1].hex())

    print()
    if failures:
        print(f"自检失败 {len(failures)} 项: {', '.join(failures)}")
        return 1
    print("自检全部通过")
    return 0


def probe(vid: int, pid: int, handshake: bool = True, verbose: bool = True) -> int:
    """列出所有匹配设备，逐个打开、握手、打印回读，用于确认报文是否被设备接受。"""
    devices = enumerate_hid(vid, pid)
    if not devices:
        print(f"未找到 VID_{vid:04X}&PID_{pid:04X} 的 HID 设备（请插盒后重试）")
        return 3
    for i, item in enumerate(devices):
        print(f"[{i}] {item['path']}")
        print(f"    product={item['product']!r} mfg={item['manufacturer']!r} sn={item['serial']!r}")
        print(f"    usage_page=0x{item['usage_page']:04X} usage=0x{item['usage']:04X} "
              f"in={item['input_len']} out={item['output_len']} feature={item['feature_len']}")
    rc = 0
    for i in range(len(devices)):
        print(f"--- 尝试打开 #{i} 并发握手 ---")
        try:
            be = HidBackend(vid, pid, lambda ev, d=None: print(f"    log {ev} {d or ''}"),
                            index=i, handshake=handshake)
        except Exception as exc:  # noqa: BLE001
            print(f"    打开失败: {exc}")
            rc = 5
            continue
        try:
            if verbose:
                be.t.write(frame(CMD_QUERY, b"aZ"))
                reply = be.t.get_feature()
                print(f"    0xAB 回读: {reply[:32].hex()}")
                be.t.write(frame(CMD_CFG, abs_cfg_payload(True)))
                print(f"    0xFF 绝对模式回读: {be.t.get_feature()[:32].hex()}")
                be.t.write(frame(CMD_INPUT, abs_payload(0, 5, 5, 1920, 1080)))
                print("    已发一次绝对移动（光标应到左上角附近）")
        finally:
            be.close()
    return rc


def main(argv: list[str] | None = None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description="飞易来纯 HID 后端（不依赖 msdk.dll）")
    ap.add_argument("--vid", default=f"{DEFAULT_VID:04X}")
    ap.add_argument("--pid", default=f"{DEFAULT_PID:04X}")
    ap.add_argument("--list", action="store_true", help="只枚举设备")
    ap.add_argument("--probe", action="store_true", help="打开设备并握手/试发报文")
    ap.add_argument("--no-handshake", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args(argv)
    vid, pid = int(args.vid, 16), int(args.pid, 16)
    if args.self_test:
        return self_test()
    if args.list:
        for i, item in enumerate(enumerate_hid(vid, pid) or []):
            print(i, item["path"], item["product"], item["output_len"], item["feature_len"])
        return 0
    if args.probe:
        return probe(vid, pid, handshake=not args.no_handshake)
    return probe(vid, pid, handshake=not args.no_handshake)


if __name__ == "__main__":
    raise SystemExit(main())
