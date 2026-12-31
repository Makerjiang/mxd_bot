"""Shared test utilities: synthetic LKVM SHM writer and mock HID gateway TCP server."""
from __future__ import annotations

import json
import socket
import threading
import time
import uuid
from multiprocessing.shared_memory import SharedMemory

import numpy as np

from kvm.shm_capture import (FMT_BGR, HEADER_SIZE, HEADER_STRUCT, SHM_MAGIC,
                             SHM_VERSION, expected_data_len)


class SyntheticShmWriter:
    """Test-only producer writing double-buffer LKVM SHM frames."""

    def __init__(self, name: str | None = None, width: int = 64, height: int = 36,
                 fmt: int = FMT_BGR, slot_size: int | None = None):
        self.name = name or ("lkvm_test_%s" % uuid.uuid4().hex[:10])
        self.width, self.height, self.fmt = width, height, fmt
        self.data_len = expected_data_len(fmt, width, height)
        self.slot_size = slot_size if slot_size is not None else self.data_len + 16
        self.seq = 0
        self.active = 0
        self.created = SharedMemory(name=self.name, create=True,
                                    size=HEADER_SIZE + 2 * self.slot_size)
        self._zero()
        self.created.buf[0:HEADER_SIZE] = self._header(0, 0)

    def _zero(self):
        self.created.buf[:] = b"\x00" * len(self.created.buf)

    def _header(self, active: int, seq: int, ts: int = 0, pid: int = 4321) -> bytes:
        return HEADER_STRUCT.pack(SHM_MAGIC, SHM_VERSION, self.slot_size, active,
                                  self.width, self.height, self.fmt, self.data_len,
                                  seq, ts, pid)

    def write_bytes(self, payload: bytes, rotate: bool = True, seq_inc: int = 1):
        if rotate:
            self.active = 1 - self.active
        self.seq += seq_inc
        off = HEADER_SIZE + self.active * self.slot_size
        self.created.buf[off:off + len(payload)] = payload
        h = self._header(self.active, self.seq, ts=time.time_ns(), pid=4321)
        self.created.buf[0:HEADER_SIZE] = h
        return self.seq

    def write_frame(self, frame: np.ndarray, rotate: bool = True, seq_inc: int = 1):
        if self.fmt == FMT_BGR:
            payload = frame.astype(np.uint8).tobytes()
        else:
            payload = frame.astype(np.uint8).tobytes()
        return self.write_bytes(payload, rotate=rotate, seq_inc=seq_inc)

    def set_active_header(self, active: int):
        self.created.buf[0:HEADER_SIZE] = self._header(active, self.seq, pid=4321)

    def close(self):
        try:
            self.created.close()
        finally:
            try:
                self.created.unlink()
            except FileNotFoundError:
                pass


class MockHidGateway:
    """Minimal NDJSON TCP gateway for tests."""

    def __init__(self, human_active: bool = False, drop_after: int | None = None):
        self.received: list[dict] = []
        self.connections = 0
        self.human_active = human_active
        self.drop_after = drop_after
        self._srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._srv.bind(("127.0.0.1", 0))
        self._srv.listen(4)
        self.host, self.port = self._srv.getsockname()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._accept_loop, daemon=True)
        self._clients: list[socket.socket] = []

    def start(self):
        self._thread.start()
        return self

    def _accept_loop(self):
        self._srv.settimeout(0.2)
        while not self._stop.is_set():
            try:
                conn, _ = self._srv.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            self.connections += 1
            self._clients.append(conn)
            threading.Thread(target=self._serve, args=(conn, self.connections),
                             daemon=True).start()

    def _serve(self, conn: socket.socket, conn_no: int):
        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        buf = b""
        served = 0
        try:
            while not self._stop.is_set():
                if self.drop_after is not None and conn_no == 1 and served >= self.drop_after:
                    conn.close()
                    return
                conn.settimeout(0.2)
                try:
                    chunk = conn.recv(4096)
                except socket.timeout:
                    continue
                except OSError:
                    return
                if not chunk:
                    return
                buf += chunk
                while b"\n" in buf:
                    line, buf = buf.split(b"\n", 1)
                    if not line.strip():
                        continue
                    msg = json.loads(line.decode("utf-8"))
                    self.received.append(msg)
                    served += 1
                    if msg.get("noreply"):
                        continue
                    resp = {"id": msg.get("id"), "ok": True}
                    op = msg.get("op")
                    if op == "ping":
                        resp["pong"] = True
                    resp["human_active"] = bool(self.human_active)
                    conn.sendall((json.dumps(resp) + "\n").encode("utf-8"))
        except OSError:
            pass
        finally:
            try:
                conn.close()
            except OSError:
                pass

    def drop_clients(self):
        for c in self._clients:
            try:
                c.close()
            except OSError:
                pass
        self._clients.clear()

    def stop(self):
        self._stop.set()
        self.drop_clients()
        try:
            self._srv.close()
        except OSError:
            pass
