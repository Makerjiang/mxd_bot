"""High-priority minigame override TCP server (loopback NDJSON, default 127.0.0.1:24910).

Wire protocol (one JSON object per line, max 64 KB):
  -> {"id":1,"op":"ping"}
  <- {"id":1,"ok":true,"active":false,"session_seq":0}
  -> {"id":2,"op":"start","ttl_ms":2000,"mouse_mode":"absolute","game_type":"lying_detector","phase":"playing"}
  <- {"id":2,"ok":true,"session_seq":1,"ttl_ms":2000,"mouse_mode":"absolute"}
  -> {"op":"move_px","x":..,"y":..,"width":..,"height":..,"noreply":true}    # 60 Hz latest-wins
  -> {"id":3,"op":"mouse_down","button":"left"}
  -> {"id":4,"op":"mouse_up","button":"left"}
  -> {"id":5,"op":"click","x":..,"y":..,"width":..,"height":..,"button":"left"}
  -> {"id":6,"op":"heartbeat","ttl_ms":2000}
  -> {"id":7,"op":"release_all"}
  -> {"id":8,"op":"end"}

Rules:
- TTL clamped to 500..30000 ms (default 2000); heartbeat / control ops renew the lease.
- `start` takes ownership (new session_seq, releases any held buttons from an old owner),
  interrupts bot sleeps via actions.enter_override(), releases bot keys and switches mouse_mode.
- Control ops are rejected with code="not_active" or code="not_owner" when not allowed.
- A single coalescing worker sends the latest move_px (noreply) without holding _state_lock.
- Watchdog thread + socket close handler auto-release held inputs, restore mouse_mode and
  exit override if `end` is missed, TCP drops, or TTL expires.
"""
from __future__ import annotations

import json
import math
import socket
import threading
import time

MAX_LINE = 64 * 1024
DEFAULT_TTL_MS = 2000
MIN_TTL_MS = 500
MAX_TTL_MS = 30000


def clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else (hi if v > hi else v)


def map_px_to_hid16(x: float, y: float, width: float, height: float) -> tuple[int, int]:
    """Map pixel coords into signed 16-bit HID space [-32768..32767]."""
    w = max(1.0, float(width))
    h = max(1.0, float(height))
    cx = clamp(float(x), 0.0, w - 1.0)
    cy = clamp(float(y), 0.0, h - 1.0)
    hx = int(round(((cx + 0.5) / w) * 65535.0)) - 32768
    hy = int(round(((cy + 0.5) / h) * 65535.0)) - 32768
    return int(clamp(hx, -32768, 32767)), int(clamp(hy, -32768, 32767))


def _finite_num(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))


class KvmOverrideMover:
    """Single coalescing worker: keeps only the latest pending move_px (latest-wins)."""

    def __init__(self, server: "OverrideServer"):
        self.server = server
        self._cv = threading.Condition()
        self._pending: dict | None = None
        self._stop = False
        self._thread: threading.Thread | None = None
        self.sent = 0
        self.coalesced = 0

    def start(self) -> "KvmOverrideMover":
        if self._thread and self._thread.is_alive():
            return self
        self._stop = False
        self._thread = threading.Thread(target=self._run, name="KvmOverrideMover", daemon=True)
        self._thread.start()
        return self

    def submit(self, conn_id: int, x: float, y: float, width: float, height: float) -> None:
        with self._cv:
            if self._pending is not None:
                self.coalesced += 1
            self._pending = {"conn_id": conn_id, "x": float(x), "y": float(y),
                             "width": float(width), "height": float(height)}
            self._cv.notify()

    def clear(self) -> None:
        with self._cv:
            self._pending = None

    def stop(self) -> None:
        with self._cv:
            self._stop = True
            self._pending = None
            self._cv.notify_all()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=1.0)

    def _run(self) -> None:
        while True:
            with self._cv:
                while self._pending is None and not self._stop:
                    self._cv.wait(0.2)
                if self._stop and self._pending is None:
                    return
                item = self._pending
                self._pending = None
            if item is not None:
                if self.server._send_move(item):
                    self.sent += 1


class OverrideServer:
    def __init__(self, actions, host: str = "127.0.0.1", port: int = 24910,
                 default_ttl_ms: int = DEFAULT_TTL_MS, min_ttl_ms: int = MIN_TTL_MS,
                 max_ttl_ms: int = MAX_TTL_MS, watch_interval_s: float = 0.02):
        self.actions = actions
        self.host = host
        self.port = int(port)
        self.default_ttl_ms = int(default_ttl_ms)
        self.min_ttl_ms = int(min_ttl_ms)
        self.max_ttl_ms = int(max_ttl_ms)
        self.watch_interval_s = float(watch_interval_s)

        self._state_lock = threading.RLock()
        self._stats_lock = threading.Lock()
        self._active = False
        self._owner_conn = 0
        self._session_seq = 0
        self._deadline = 0.0
        self._ttl_ms = self.default_ttl_ms
        self._held: set[str] = set()
        self._mouse_mode = ""
        self._prev_mouse_mode: str | None = None
        self._game_type = ""
        self._phase = ""
        self._started_at = 0.0

        self._srv: socket.socket | None = None
        self._stop = threading.Event()
        self._accept_thread: threading.Thread | None = None
        self._watch_thread: threading.Thread | None = None
        self._clients: list[socket.socket] = []
        self._client_lock = threading.Lock()
        self._conn_ids = 0

        self.mover = KvmOverrideMover(self)

        # stats
        self.processed = 0
        self.rejected = 0
        self.expiries = 0
        self.disconnects = 0
        self.takeovers = 0

    # ---- lifecycle ----
    def start(self) -> "OverrideServer":
        if self._srv is not None:
            return self
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind((self.host, self.port))
        srv.listen(8)
        srv.settimeout(0.2)
        self.port = srv.getsockname()[1]
        self._srv = srv
        self._stop.clear()
        self.mover.start()
        self._accept_thread = threading.Thread(target=self._accept_loop, name="OverrideAccept", daemon=True)
        self._accept_thread.start()
        self._watch_thread = threading.Thread(target=self._watch_loop, name="OverrideWatch", daemon=True)
        self._watch_thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        try:
            if self._srv is not None:
                self._srv.close()
        except OSError:
            pass
        self._srv = None
        with self._client_lock:
            for c in self._clients:
                try:
                    c.close()
                except OSError:
                    pass
            self._clients.clear()
        if self._accept_thread and self._accept_thread.is_alive():
            self._accept_thread.join(timeout=1.0)
        if self._watch_thread and self._watch_thread.is_alive():
            self._watch_thread.join(timeout=1.0)
        self.mover.stop()
        with self._state_lock:
            if self._active or getattr(self.actions, "override_active", False):
                self._cleanup_locked()

    # ---- state properties ----
    @property
    def active(self) -> bool:
        with self._state_lock:
            return self._active

    # alias used by RuntimeEngine
    @property
    def override_active(self) -> bool:
        return self.active

    @property
    def game_type(self) -> str:
        with self._state_lock:
            return self._game_type

    @property
    def phase(self) -> str:
        with self._state_lock:
            return self._phase

    @property
    def started_at(self) -> float:
        with self._state_lock:
            return self._started_at

    @property
    def session_seq(self) -> int:
        with self._state_lock:
            return self._session_seq

    def lease_remaining_ms(self) -> int:
        with self._state_lock:
            if not self._active:
                return 0
            return max(0, int((self._deadline - time.monotonic()) * 1000))

    @property
    def lease_active(self) -> bool:
        return self.lease_remaining_ms() > 0

    def _clamp_ttl(self, ttl_ms) -> int:
        try:
            v = int(ttl_ms) if ttl_ms is not None else self.default_ttl_ms
        except (TypeError, ValueError):
            v = self.default_ttl_ms
        return max(self.min_ttl_ms, min(self.max_ttl_ms, v))

    def _set_mouse_mode_hid(self, mode: str) -> None:
        fn = getattr(getattr(self.actions, "hid", None), "set_mouse_mode", None)
        if callable(fn):
            try:
                fn(mode)
            except Exception:  # noqa: BLE001
                pass

    def _release_held_locked(self) -> None:
        """Release all override-held mouse buttons + bot keys. Caller holds _state_lock."""
        held = sorted(self._held)
        self._held.clear()
        hid = getattr(self.actions, "hid", None)
        with self.actions.hid_lock:
            for btn in held:
                try:
                    hid.mouse_up(btn)
                except Exception:  # noqa: BLE001
                    pass
            try:
                hid.release_all()
            except Exception:  # noqa: BLE001
                pass

    def _cleanup_locked(self) -> None:
        """Full teardown: flush moves, release inputs, restore mouse_mode, clear state."""
        self.mover.clear()
        self._release_held_locked()
        try:
            self.actions.exit_override()
        except Exception:  # noqa: BLE001
            pass
        if self._prev_mouse_mode is not None:
            self._set_mouse_mode_hid(self._prev_mouse_mode)
        self._active = False
        self._owner_conn = 0
        self._deadline = 0.0
        self._held.clear()
        self._mouse_mode = ""
        self._prev_mouse_mode = None
        self._game_type = ""
        self._phase = ""
        self._started_at = 0.0

    # ---- watchdog / disconnect ----
    def _watch_loop(self) -> None:
        while not self._stop.is_set():
            expired = False
            with self._state_lock:
                if self._active and time.monotonic() >= self._deadline:
                    self._cleanup_locked()
                    expired = True
            if expired:
                with self._stats_lock:
                    self.expiries += 1
            time.sleep(self.watch_interval_s)

    def _on_conn_closed(self, conn_id: int) -> None:
        closed_owner = False
        with self._state_lock:
            if self._active and self._owner_conn == conn_id:
                self._cleanup_locked()
                closed_owner = True
        if closed_owner:
            with self._stats_lock:
                self.disconnects += 1
            self._bump_rejected(0)

    def _bump_rejected(self, n: int = 1) -> None:
        if n:
            with self._stats_lock:
                self.rejected += n

    # ---- worker send ----
    def _send_move(self, item: dict) -> bool:
        # snapshot under state lock, never hold state lock while calling HID
        with self._state_lock:
            if not self._active or self._owner_conn != item["conn_id"]:
                return False
        hid = getattr(self.actions, "hid", None)
        if hid is None:
            return False
        x, y = clamp(item["x"], 0.0, item["width"] - 1.0), clamp(item["y"], 0.0, item["height"] - 1.0)
        try:
            with self.actions.hid_lock:
                hid.move_abs(int(x), int(y), int(item["width"]), int(item["height"]))
            self._bump_rejected(0)
            with self._stats_lock:
                self.processed += 1
            return True
        except Exception:  # noqa: BLE001
            return False

    # ---- request handling ----
    def handle_message(self, msg: dict, conn_id: int = 0) -> dict:
        rid = msg.get("id")
        op = msg.get("op", msg.get("cmd"))
        if op == "ping":
            with self._state_lock:
                return {"id": rid, "ok": True, "active": self._active,
                        "session_seq": self._session_seq,
                        "lease_ms": max(0, int((self._deadline - time.monotonic()) * 1000)) if self._active else 0}
        if op == "start":
            return self._op_start(rid, msg, conn_id)
        if op in ("heartbeat", "move_px", "mouse_down", "mouse_up", "click", "release_all", "end"):
            return self._op_control(rid, op, msg, conn_id)
        self._bump_rejected(1)
        return {"id": rid, "ok": False, "code": "bad_op", "error": f"unknown op: {op}"}

    def _op_start(self, rid, msg: dict, conn_id: int) -> dict:
        ttl = self._clamp_ttl(msg.get("ttl_ms"))
        mode = msg.get("mouse_mode")
        mode = str(mode) if isinstance(mode, str) and mode else "absolute"
        game_type = str(msg.get("game_type", "") or "")
        phase = str(msg.get("phase", "") or "")
        with self._state_lock:
            if self._active:
                # clean reconnect takeover: release old owner's held buttons first
                old_held = sorted(self._held)
                self._held.clear()
                self.mover.clear()
                hid = getattr(self.actions, "hid", None)
                with self.actions.hid_lock:
                    for btn in old_held:
                        try:
                            hid.mouse_up(btn)
                        except Exception:  # noqa: BLE001
                            pass
                    try:
                        hid.release_all()
                    except Exception:  # noqa: BLE001
                        pass
                self.takeovers += 1
            elif self._prev_mouse_mode is None:
                # save prior gateway mode (default "absolute") for restore on cleanup
                prior = getattr(getattr(self.actions, "hid", None), "mouse_mode", None)
                self._prev_mouse_mode = prior or "absolute"
            self._session_seq += 1
            self._active = True
            self._owner_conn = conn_id
            self._deadline = time.monotonic() + ttl / 1000.0
            self._ttl_ms = ttl
            self._mouse_mode = mode
            self._game_type = game_type
            self._phase = phase
            self._started_at = time.time()
            try:
                self.actions.enter_override()       # releases bot keys under hid_lock
            except Exception:  # noqa: BLE001
                pass
            self._set_mouse_mode_hid(mode)
            seq = self._session_seq
        with self._stats_lock:
            self.processed += 1
        return {"id": rid, "ok": True, "session_seq": seq, "ttl_ms": ttl,
                "mouse_mode": mode, "active": True}

    def _op_control(self, rid, op: str, msg: dict, conn_id: int) -> dict:
        if op == "heartbeat":
            with self._state_lock:
                if not self._active:
                    self._bump_rejected(1)
                    return {"id": rid, "ok": False, "code": "not_active"}
                if self._owner_conn != conn_id:
                    self._bump_rejected(1)
                    return {"id": rid, "ok": False, "code": "not_owner"}
                ttl = self._clamp_ttl(msg.get("ttl_ms") if msg.get("ttl_ms") is not None else self._ttl_ms)
                self._ttl_ms = ttl
                self._deadline = time.monotonic() + ttl / 1000.0
                remain = max(0, int((self._deadline - time.monotonic()) * 1000))
            with self._stats_lock:
                self.processed += 1
            return {"id": rid, "ok": True, "lease_ms": remain, "ttl_ms": ttl}

        if op == "end":
            with self._state_lock:
                if not self._active:
                    return {"id": rid, "ok": True, "active": False}
                if self._owner_conn != conn_id:
                    self._bump_rejected(1)
                    return {"id": rid, "ok": False, "code": "not_owner"}
                self._cleanup_locked()
            with self._stats_lock:
                self.processed += 1
            return {"id": rid, "ok": True, "active": False}

        # remaining ops are control ops: require active + owner
        with self._state_lock:
            if not self._active:
                self._bump_rejected(1)
                return {"id": rid, "ok": False, "code": "not_active"}
            if self._owner_conn != conn_id:
                self._bump_rejected(1)
                return {"id": rid, "ok": False, "code": "not_owner"}
            # renew lease on any control op
            self._deadline = max(self._deadline, time.monotonic() + self._ttl_ms / 1000.0)

            if op == "move_px":
                ok, err = self._validate_move(msg)
                if not ok:
                    self._bump_rejected(1)
                    return {"id": rid, "ok": False, "code": "bad_request", "error": err}
                self.mover.submit(conn_id, msg["x"], msg["y"], msg["width"], msg["height"])
                return {"id": rid, "ok": True, "queued": True}

            hid = getattr(self.actions, "hid", None)
            if op == "mouse_down":
                btn = self._button(msg)
                self._held.add(btn)
                try:
                    with self.actions.hid_lock:
                        hid.mouse_down(btn)
                except Exception as exc:  # noqa: BLE001
                    return {"id": rid, "ok": False, "code": "hid_error", "error": repr(exc)}
                with self._stats_lock:
                    self.processed += 1
                return {"id": rid, "ok": True, "button": btn}

            if op == "mouse_up":
                btn = self._button(msg)
                self._held.discard(btn)
                try:
                    with self.actions.hid_lock:
                        hid.mouse_up(btn)
                except Exception as exc:  # noqa: BLE001
                    return {"id": rid, "ok": False, "code": "hid_error", "error": repr(exc)}
                with self._stats_lock:
                    self.processed += 1
                return {"id": rid, "ok": True, "button": btn}

            if op == "click":
                btn = self._button(msg)
                ok, err = self._validate_click(msg)
                if not ok:
                    self._bump_rejected(1)
                    return {"id": rid, "ok": False, "code": "bad_request", "error": err}
                try:
                    with self.actions.hid_lock:
                        if _finite_num(msg.get("x")) and _finite_num(msg.get("y")) \
                                and _finite_num(msg.get("width")) and _finite_num(msg.get("height")):
                            hid.click(btn, int(clamp(msg["x"], 0, msg["width"] - 1)),
                                      int(clamp(msg["y"], 0, msg["height"] - 1)),
                                      int(msg["width"]), int(msg["height"]),
                                      int(msg.get("hold_ms", 30)))
                        else:
                            hid.click(btn, hold_ms=int(msg.get("hold_ms", 30)))
                except Exception as exc:  # noqa: BLE001
                    return {"id": rid, "ok": False, "code": "hid_error", "error": repr(exc)}
                with self._stats_lock:
                    self.processed += 1
                return {"id": rid, "ok": True, "button": btn}

            if op == "release_all":
                self._release_held_locked()
                with self._stats_lock:
                    self.processed += 1
                return {"id": rid, "ok": True, "active": True}

        self._bump_rejected(1)
        return {"id": rid, "ok": False, "code": "bad_op"}

    @staticmethod
    def _button(msg: dict) -> str:
        b = msg.get("button", "left")
        return b if b in ("left", "right", "middle") else "left"

    @staticmethod
    def _validate_move(msg: dict) -> tuple[bool, str]:
        for f in ("x", "y", "width", "height"):
            if not _finite_num(msg.get(f)):
                return False, f"{f} must be a finite number"
        if float(msg["width"]) <= 0 or float(msg["height"]) <= 0:
            return False, "width/height must be positive"
        return True, ""

    @staticmethod
    def _validate_click(msg: dict) -> tuple[bool, str]:
        coords = ("x", "y", "width", "height")
        present = [f for f in coords if f in msg and msg.get(f) is not None]
        if present and len(present) != 4:
            return False, "x/y/width/height must be provided together"
        if present:
            return OverrideServer._validate_move(msg)
        if "hold_ms" in msg and not _finite_num(msg.get("hold_ms")):
            return False, "hold_ms must be finite"
        return True, ""

    # ---- socket plumbing ----
    def _accept_loop(self) -> None:
        while not self._stop.is_set():
            srv = self._srv
            if srv is None:
                break
            try:
                conn, _ = srv.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            with self._client_lock:
                self._clients.append(conn)
            with self._stats_lock:
                self._conn_ids += 1
                conn_id = self._conn_ids
            threading.Thread(target=self._serve_conn, args=(conn, conn_id), daemon=True).start()

    def _serve_conn(self, conn: socket.socket, conn_id: int) -> None:
        buf = b""
        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        conn.settimeout(0.2)
        try:
            while not self._stop.is_set():
                try:
                    chunk = conn.recv(4096)
                except socket.timeout:
                    continue
                except OSError:
                    return
                if not chunk:
                    return
                buf += chunk
                if len(buf) > MAX_LINE and b"\n" not in buf:
                    self._bump_rejected(1)
                    return
                while b"\n" in buf:
                    line, buf = buf.split(b"\n", 1)
                    noreply = False
                    if len(line) > MAX_LINE:
                        self._bump_rejected(1)
                        resp = {"ok": False, "code": "line_too_long"}
                    else:
                        text = line.strip()
                        if not text:
                            continue
                        try:
                            msg = json.loads(text.decode("utf-8"))
                            if not isinstance(msg, dict):
                                raise ValueError("not an object")
                            noreply = msg.get("noreply") is True
                            resp = self.handle_message(msg, conn_id)
                        except Exception as exc:  # noqa: BLE001
                            self._bump_rejected(1)
                            resp = {"ok": False, "code": "bad_json", "error": str(exc)}
                    if noreply:
                        continue
                    try:
                        conn.sendall((json.dumps(resp, ensure_ascii=False) + "\n").encode("utf-8"))
                    except OSError:
                        return
        finally:
            try:
                conn.close()
            except OSError:
                pass
            with self._client_lock:
                if conn in self._clients:
                    self._clients.remove(conn)
            self._on_conn_closed(conn_id)
