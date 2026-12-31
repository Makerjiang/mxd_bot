"""Phase 6 tests: override protocol (op-based), ownership, TTL clamp/heartbeat/expiry,
coalesced noreply move_px, reconnect takeover, disconnect cleanup, HID coordinate mapping."""
from __future__ import annotations

import json
import socket
import time
import unittest

from kvm.character_actions import CharacterActions
from kvm.hid_client import KvmHidClient
from kvm.override_server import OverrideServer, map_px_to_hid16
from tests.helpers import MockHidGateway

KEYS = {"left": "left", "right": "right", "up": "up", "down": "down", "jump": "alt",
        "attack": "ctrl", "skill_1": "ctrl", "skill_2": "shift", "teleport": "d",
        "pickup": "z", "hp_pot": "end", "mp_pot": "pgdn"}


class OverrideHarness(unittest.TestCase):
    def setUp(self):
        self.gw = MockHidGateway().start()
        self.addCleanup(self.gw.stop)
        self.hid = KvmHidClient("127.0.0.1", self.gw.port, timeout_s=1.0)
        self.addCleanup(self.hid.close)
        self.modes: list[str] = []
        self.hid.set_mouse_mode = lambda m: self.modes.append(m)
        self.actions = CharacterActions(self.hid, KEYS)
        self.srv = OverrideServer(self.actions, host="127.0.0.1", port=0,
                                  default_ttl_ms=100, min_ttl_ms=60, max_ttl_ms=2000,
                                  watch_interval_s=0.01).start()
        self.addCleanup(self.srv.stop)
        self.sock = self._connect()
        self._buf = b""

    def _connect(self):
        s = socket.create_connection(("127.0.0.1", self.srv.port), timeout=2.0)
        self.addCleanup(s.close)
        return s

    def rpc(self, msg: dict, sock=None, wait=True) -> dict | None:
        sock = sock or self.sock
        sock.sendall((json.dumps(msg) + "\n").encode("utf-8"))
        if not wait or msg.get("noreply"):
            return None
        return self._read(sock)

    def _read(self, sock=None) -> dict:
        sock = sock or self.sock
        while b"\n" not in self._buf:
            chunk = sock.recv(4096)
            if not chunk:
                raise RuntimeError("closed")
            self._buf += chunk
        line, self._buf = self._buf.split(b"\n", 1)
        return json.loads(line.decode("utf-8"))

    def ops(self, op=None):
        return [m for m in self.gw.received if op is None or m.get("op") == op]

    def start_msg(self, **over):
        m = {"id": 1, "op": "start", "ttl_ms": 500, "mouse_mode": "absolute",
             "game_type": "lying_detector", "phase": "playing"}
        m.update(over)
        return m


class TestOverrideServer(OverrideHarness):
    def test_ping(self):
        r = self.rpc({"id": 1, "op": "ping"})
        self.assertTrue(r["ok"])
        self.assertFalse(r["active"])
        self.assertEqual(r["session_seq"], 0)

    def test_start_takes_ownership_and_blocks_bot(self):
        self.assertTrue(self.actions.key_down("left"))
        r = self.rpc(self.start_msg(ttl_ms=300))
        self.assertTrue(r["ok"])
        self.assertEqual(r["session_seq"], 1)
        self.assertEqual(r["ttl_ms"], 300)
        self.assertTrue(self.actions.override_active)
        self.assertEqual(self.actions.held_keys(), ())
        self.assertIn("release_all", [m.get("op") for m in self.gw.received])
        self.assertEqual(self.modes, ["absolute"])
        # normal bot writes hard-blocked while override owns HID
        self.assertFalse(self.actions.key_down("right"))
        self.assertGreaterEqual(self.actions.dropped_writes, 1)
        # mouse ops forwarded
        r = self.rpc({"id": 2, "op": "mouse_down", "button": "left"})
        self.assertTrue(r["ok"])
        r = self.rpc({"id": 3, "op": "mouse_up", "button": "left"})
        self.assertTrue(r["ok"])
        r = self.rpc({"id": 4, "op": "click", "button": "left", "x": 50, "y": 20, "width": 100, "height": 100})
        self.assertTrue(r["ok"])
        self.assertIn("mouse_down", [m.get("op") for m in self.gw.received])
        self.assertIn("mouse_up", [m.get("op") for m in self.gw.received])

    def test_ttl_clamp_heartbeat_and_validation(self):
        r = self.rpc(self.start_msg(ttl_ms=5))
        self.assertEqual(r["ttl_ms"], 60)             # clamped to min
        r = self.rpc({"id": 2, "op": "heartbeat", "ttl_ms": 999999})
        self.assertTrue(r["ok"])
        self.assertEqual(r["ttl_ms"], 2000)           # clamped to max
        r = self.rpc({"id": 3, "op": "end"})
        self.assertTrue(r["ok"])
        self.assertFalse(self.actions.override_active)
        # bad ops / non-finite numbers rejected
        r = self.rpc({"id": 4, "op": "launch_missile"})
        self.assertFalse(r["ok"])
        self.assertEqual(r["code"], "bad_op")
        r = self.rpc(self.start_msg(ttl_ms=300))
        self.assertTrue(r["ok"])
        bad = '{"id": 5, "op": "move_px", "x": NaN, "y": 0, "width": 100, "height": 100}'
        self.sock.sendall((bad + "\n").encode("utf-8"))
        r = self._read()
        self.assertFalse(r["ok"])
        self.assertEqual(r["code"], "bad_request")
        r = self.rpc({"id": 6, "op": "click", "x": 10, "y": 10})
        self.assertFalse(r["ok"])
        self.assertEqual(r["code"], "bad_request")
        self.assertGreaterEqual(self.srv.rejected, 3)
        # malformed JSON handled
        self.sock.sendall(b"{not json}\n")
        r = self._read()
        self.assertFalse(r["ok"])
        self.assertEqual(r["code"], "bad_json")

    def test_heartbeat_renewal_and_watchdog_expiry(self):
        self.rpc(self.start_msg(ttl_ms=120))
        time.sleep(0.06)
        r = self.rpc({"id": 2, "op": "heartbeat", "ttl_ms": 120})
        self.assertTrue(r["ok"])
        self.assertGreater(r["lease_ms"], 0)
        time.sleep(0.06)
        self.assertTrue(self.actions.override_active)   # renewed: 0.06 < 0.12
        time.sleep(0.16)                                # let it expire
        self.assertFalse(self.actions.override_active)
        self.assertGreaterEqual(self.srv.expiries, 1)
        # cleanup released keys and restored mouse mode
        self.assertIn("absolute", self.modes)
        self.assertGreaterEqual(len(self.ops("release_all")), 2)
        # bot can write again after expiry
        self.assertTrue(self.actions.key_down("right"))
        self.actions.release_all()

    def test_not_owner_and_not_active_codes(self):
        r = self.rpc({"id": 1, "op": "mouse_down"})
        self.assertFalse(r["ok"])
        self.assertEqual(r["code"], "not_active")
        self.rpc(self.start_msg(ttl_ms=500))
        other = self._connect()
        r = self.rpc({"id": 2, "op": "mouse_down"}, sock=other)
        self.assertFalse(r["ok"])
        self.assertEqual(r["code"], "not_owner")
        r = self.rpc({"id": 3, "op": "heartbeat"}, sock=other)
        self.assertEqual(r["code"], "not_owner")
        r = self.rpc({"id": 4, "op": "move_px", "x": 1, "y": 1, "width": 100, "height": 100}, sock=other)
        self.assertEqual(r["code"], "not_owner")

    def test_reconnect_takeover_releases_old_held_and_bumps_seq(self):
        self.rpc(self.start_msg(ttl_ms=500))
        self.rpc({"id": 2, "op": "mouse_down", "button": "left"})
        self.assertIn("left", self.srv._held)
        other = self._connect()
        r = self.rpc(self.start_msg(ttl_ms=500, game_type="other"), sock=other)
        self.assertTrue(r["ok"])
        self.assertGreater(r["session_seq"], 1)
        self.assertEqual(self.srv.game_type, "other")
        self.assertEqual(self.srv._held, set())
        ops = [m.get("op") for m in self.gw.received]
        self.assertGreaterEqual(ops.count("release_all"), 2)
        # old owner is now rejected
        r = self.rpc({"id": 3, "op": "mouse_down"}, sock=self.sock)
        self.assertEqual(r["code"], "not_owner")
        # new owner can control
        r = self.rpc({"id": 4, "op": "mouse_down"}, sock=other)
        self.assertTrue(r["ok"])

    def test_noreply_move_px_coalesces_latest_wins(self):
        self.rpc(self.start_msg(ttl_ms=500))
        before = len(self.ops("move_abs"))
        for i in range(8):
            self.rpc({"op": "move_px", "x": 10 + i, "y": 20 + i, "width": 100, "height": 100,
                      "noreply": True})
        deadline = time.time() + 1.0
        last_x = 0
        while time.time() < deadline:
            moves = self.ops("move_abs")[before:]
            if moves:
                last_x = moves[-1]["x"]
                if last_x == 17:
                    break
            time.sleep(0.02)
        self.assertEqual(last_x, 17)
        self.assertLessEqual(len(self.ops("move_abs")) - before, 8)

    def test_end_restores_mouse_mode_and_socket_close_cleans_up(self):
        self.rpc(self.start_msg(ttl_ms=500, mouse_mode="relative"))
        self.assertEqual(self.modes[-1], "relative")
        r = self.rpc({"id": 2, "op": "end"})
        self.assertTrue(r["ok"])
        self.assertFalse(self.actions.override_active)
        self.assertEqual(self.modes[-1], "absolute")   # restored
        self.assertFalse(self.srv.active)
        # reconnect, start, then drop socket -> finally cleanup
        s2 = self._connect()
        r = self.rpc(self.start_msg(ttl_ms=1000), sock=s2)
        self.assertTrue(r["ok"])
        self.rpc({"id": 3, "op": "mouse_down"}, sock=s2)
        s2.close()
        deadline = time.time() + 1.0
        while time.time() < deadline and self.actions.override_active:
            time.sleep(0.02)
        self.assertFalse(self.actions.override_active)
        self.assertFalse(self.srv.active)
        self.assertGreaterEqual(self.srv.disconnects, 1)

    def test_stop_releases_override_cleanly(self):
        self.rpc(self.start_msg(ttl_ms=1000))
        self.assertTrue(self.actions.override_active)
        before = len(self.ops("release_all"))
        self.srv.stop()
        self.assertFalse(self.actions.override_active)
        self.assertGreaterEqual(len(self.ops("release_all")), before + 1)
        self.assertTrue(self.actions.key_down("right"))
        self.actions.release_all()


class TestHidMapping(unittest.TestCase):
    def test_map_px_to_hid16_formula(self):
        # center-ish maps near 0
        hx, hy = map_px_to_hid16(50, 50, 100, 100)
        self.assertEqual(hx, int(round(((50 + 0.5) / 100) * 65535)) - 32768)
        self.assertEqual(hy, hx)
        # corners clamp pixel coords into [0, dim-1] before the 16-bit mapping
        hx, hy = map_px_to_hid16(-50, 500, 100, 100)
        self.assertEqual(hx, int(round((0.5 / 100) * 65535)) - 32768)
        self.assertEqual(hy, int(round(((99.5) / 100) * 65535)) - 32768)
        self.assertGreaterEqual(hx, -32768)
        self.assertLessEqual(hy, 32767)


if __name__ == "__main__":
    unittest.main()
