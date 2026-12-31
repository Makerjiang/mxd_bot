"""Persistent TCP (NDJSON) client for the LocalKVM HID gateway (default 127.0.0.1:24900)."""
from __future__ import annotations

import json
import socket
import threading
import time
from typing import Callable

MAX_LINE = 64 * 1024


class KvmHidError(RuntimeError):
    pass


class KvmHidClient:
    def __init__(self, host: str = "127.0.0.1", port: int = 24900, timeout_s: float = 3.0,
                 auto_reconnect: bool = True, auth_token: str = ""):
        self.host, self.port = host, int(port)
        self.timeout_s = float(timeout_s)
        self.auto_reconnect = bool(auto_reconnect)
        self.auth_token = str(auth_token or "")
        self.human_active = False
        self._human_listeners: list[Callable[[bool], None]] = []
        self._sock: socket.socket | None = None
        self._buf = b""
        self._id = 0
        self._lock = threading.Lock()
        self._closed = False
        self.connects = 0

    # ---- human_priority signal ----
    def set_human_listener(self, fn: Callable[[bool], None] | None) -> None:
        self._human_listeners = [fn] if fn else []

    def _note_reply(self, resp: dict) -> bool | None:
        """Update human_active from a reply; returns new state if it changed.

        Listeners are fired by the caller OUTSIDE the socket lock so they may
        safely issue follow-up HID calls (e.g. release_all) without deadlocking.
        """
        if "human_active" in resp:
            active = bool(resp.get("human_active"))
            if active != self.human_active:
                self.human_active = active
                return active
        return None

    def _fire_human(self, active: bool) -> None:
        for fn in list(self._human_listeners):
            try:
                fn(active)
            except Exception:  # noqa: BLE001
                pass

    # ---- connection ----
    def connect(self) -> None:
        with self._lock:
            self._connect_locked()

    def _connect_locked(self) -> None:
        if self._sock is not None:
            return
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        s.settimeout(self.timeout_s)
        try:
            s.connect((self.host, self.port))
        except OSError as exc:
            s.close()
            raise KvmHidError(f"connect {self.host}:{self.port} failed: {exc}") from exc
        self._sock = s
        self._buf = b""
        self.connects += 1

    def close(self) -> None:
        self._closed = True
        with self._lock:
            self._drop_locked()

    def _drop_locked(self) -> None:
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
            self._sock = None
        self._buf = b""

    def __enter__(self):
        self.connect()
        return self

    def __exit__(self, *exc):
        self.close()
        return False

    # ---- low level ----
    def _recv_line_locked(self) -> dict:
        assert self._sock is not None
        while b"\n" not in self._buf:
            chunk = self._sock.recv(4096)
            if not chunk:
                raise KvmHidError("gateway closed connection")
            self._buf += chunk
            if len(self._buf) > MAX_LINE:
                raise KvmHidError("reply exceeds 64 KB")
        line, self._buf = self._buf.split(b"\n", 1)
        line = line.strip()
        if not line:
            return {}
        try:
            return json.loads(line.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise KvmHidError(f"reply is not JSON: {line[:120]!r}") from exc

    def _rpc(self, payload: dict, expect_reply: bool = True) -> dict:
        changed: bool | None = None
        resp: dict = {"ok": True, "noreply": True}
        with self._lock:
            if self._sock is None and self.auto_reconnect and not self._closed:
                self._connect_locked()
            if self._sock is None:
                raise KvmHidError("not connected")
            self._id += 1
            msg = dict(payload)
            msg["id"] = self._id
            if self.auth_token:
                msg["token"] = self.auth_token
            if not expect_reply:
                msg["noreply"] = True
            try:
                self._sock.sendall((json.dumps(msg, ensure_ascii=False) + "\n").encode("utf-8"))
            except OSError as exc:
                self._drop_locked()
                raise KvmHidError(f"send failed: {exc}") from exc
            if not expect_reply:
                return resp
            try:
                resp = self._recv_line_locked()
            except (OSError, KvmHidError) as exc:
                # closed/oversized/invalid stream: drop the socket so the next call reconnects
                self._drop_locked()
                if isinstance(exc, KvmHidError):
                    raise
                raise KvmHidError(f"recv failed: {exc}") from exc
            changed = self._note_reply(resp)
            if resp.get("id") != msg["id"]:
                raise KvmHidError(f"reply id mismatch: expected {msg['id']} got {resp.get('id')}")
            if not resp.get("ok", False):
                raise KvmHidError(f"gateway rejected {payload.get('op')}: {resp.get('error', resp)}")
        if changed is not None:
            self._fire_human(changed)
        return resp

    # ---- high level ----
    def ping(self) -> bool:
        r = self._rpc({"op": "ping"})
        return bool(r.get("pong"))

    def move_abs(self, x: int, y: int, width: int, height: int, noreply: bool = False) -> None:
        self._rpc({"op": "move_abs", "x": int(x), "y": int(y),
                   "width": int(width), "height": int(height)}, expect_reply=not noreply)

    def mouse_down(self, button: str = "left") -> None:
        self._rpc({"op": "mouse_down", "button": button})

    def mouse_up(self, button: str = "left") -> None:
        self._rpc({"op": "mouse_up", "button": button})

    def click(self, button: str = "left", x: int | None = None, y: int | None = None,
              width: int | None = None, height: int | None = None, hold_ms: int = 30) -> None:
        p = {"op": "click", "button": button, "hold_ms": int(hold_ms)}
        if x is not None and y is not None:
            p.update({"x": int(x), "y": int(y)})
            if width is not None and height is not None:
                p.update({"width": int(width), "height": int(height)})
        self._rpc(p)

    def key_down(self, key: str) -> None:
        self._rpc({"op": "key_down", "key": str(key)})

    def key_up(self, key: str) -> None:
        self._rpc({"op": "key_up", "key": str(key)})

    def press(self, key: str, duration_ms: int = 60) -> None:
        self.key_down(key)
        try:
            time.sleep(max(0, duration_ms) / 1000.0)
        finally:
            self.key_up(key)

    def release_all(self) -> None:
        self._rpc({"op": "release_all"})

    def send_input(self, events: list[dict]) -> None:
        self._rpc({"op": "send_input", "events": events})
