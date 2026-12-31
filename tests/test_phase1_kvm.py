"""Phase 1 tests: SHM reader (anti-tear / pause / read_raw), HID client, CharacterActions."""
from __future__ import annotations

import socket
import threading
import time
import unittest

import numpy as np

from kvm.character_actions import CharacterActions
from kvm.hid_client import KvmHidClient, KvmHidError
from kvm.shm_capture import (FMT_BGR, FMT_NV12, FMT_YUY2, HEADER_SIZE,
                             HEADER_STRUCT, KvmFrameGrabber, SHM_MAGIC,
                             ShmFrameError, ShmFrameReader, decode_frame)
from tests.helpers import MockHidGateway, SyntheticShmWriter

KEYS = {"left": "left", "right": "right", "up": "up", "down": "down", "jump": "alt",
        "attack": "ctrl", "skill_1": "ctrl", "skill_2": "shift", "teleport": "d",
        "pickup": "z", "hp_pot": "end", "mp_pot": "pgdn"}


class TestShmReader(unittest.TestCase):
    def _make(self, fmt=FMT_BGR, w=32, h=18):
        writer = SyntheticShmWriter(width=w, height=h, fmt=fmt)
        self.addCleanup(writer.close)
        return writer

    def test_bgr_read_and_unchanged_seq(self):
        w = self._make()
        reader = ShmFrameReader(w.name)
        self.addCleanup(reader.close)
        frame = np.random.randint(0, 255, (18, 32, 3), dtype=np.uint8)
        w.write_frame(frame)
        res = reader.read()
        self.assertIsNotNone(res)
        got, meta = res
        self.assertTrue(np.array_equal(got, frame))
        self.assertEqual(meta["width"], 32)
        self.assertEqual(meta["seq"], 1)
        # same seq -> None
        self.assertIsNone(reader.read())

    def test_yuy2_nv12_decode(self):
        for fmt, shape in ((FMT_YUY2, (18, 64)), (FMT_NV12, (27, 32))):
            w = self._make(fmt=fmt)
            reader = ShmFrameReader(w.name)
            self.addCleanup(reader.close)
            raw = np.zeros(shape, dtype=np.uint8)
            w.write_bytes(raw.tobytes())
            res = reader.read()
            self.assertIsNotNone(res)
            frame, meta = res
            self.assertEqual(frame.shape, (18, 32, 3))
            self.assertEqual(meta["fmt"], fmt)

    def test_validation_errors(self):
        w = self._make()
        name = w.name
        # corrupt magic
        h = bytearray(w.created.buf[0:HEADER_SIZE])
        h[0:4] = b"XXXX"
        w.created.buf[0:HEADER_SIZE] = bytes(h)
        with self.assertRaises(ShmFrameError):
            ShmFrameReader(name)

    def test_torn_read_rejected_then_recovered(self):
        w = self._make()
        reader = ShmFrameReader(w.name)
        self.addCleanup(reader.close)
        frame = np.full((18, 32, 3), 77, dtype=np.uint8)
        w.write_frame(frame)
        orig_hdr = bytes(w.created.buf[0:HEADER_SIZE])
        orig_read = reader._read_header
        calls = {"n": 0}

        def fake_read_header():
            calls["n"] += 1
            if calls["n"] == 2:
                # writer tore the frame: same slot but seq jumped +5 -> neither Case A nor Case B
                h = list(orig_read())
                w.created.buf[0:HEADER_SIZE] = w._header(h[3], h[8] + 5, ts=123)
            return orig_read()

        reader._read_header = fake_read_header
        self.assertIsNone(reader.read())
        reader._read_header = orig_read
        w.created.buf[0:HEADER_SIZE] = orig_hdr
        res = reader.read()
        self.assertIsNotNone(res)
        self.assertTrue(np.array_equal(res[0], frame))

    def test_rotated_case_b_accepted(self):
        w = self._make()
        reader = ShmFrameReader(w.name)
        self.addCleanup(reader.close)
        frame = np.full((18, 32, 3), 11, dtype=np.uint8)
        w.write_frame(frame)
        orig_read = reader._read_header
        calls = {"n": 0}

        def fake_read_header():
            calls["n"] += 1
            if calls["n"] == 2:
                # Case B: seq2 == seq1+1, slot alternates, dims/fmt unchanged
                h = list(orig_read())
                w.created.buf[0:HEADER_SIZE] = w._header(1 - h[3], h[8] + 1, ts=999)
            return orig_read()

        reader._read_header = fake_read_header
        res = reader.read()
        self.assertIsNotNone(res)
        self.assertTrue(np.array_equal(res[0], frame))

    def test_producer_restart_resets_last_seq(self):
        w = self._make()
        reader = ShmFrameReader(w.name)
        self.addCleanup(reader.close)
        f1 = np.full((18, 32, 3), 5, dtype=np.uint8)
        w.seq = 100
        w.write_frame(f1)
        self.assertIsNotNone(reader.read())
        self.assertEqual(reader.last_seq, 101)
        # producer restarted: seq restarts small
        w.seq = 2
        w.write_frame(f1)
        res = reader.read()
        self.assertIsNotNone(res)
        self.assertEqual(res[1]["seq"], 3)

    def test_read_raw_cancel(self):
        w = self._make()
        g = KvmFrameGrabber(shm_name=w.name, target_fps=30)
        ev = threading.Event()
        ev.set()
        t0 = time.monotonic()
        self.assertIsNone(g.read_raw(cancel_event=ev, timeout_s=1.0))
        self.assertLess(time.monotonic() - t0, 0.5)
        # now write a frame and read_raw gets it
        frame = np.full((18, 32, 3), 9, dtype=np.uint8)
        w.write_frame(frame)
        res = g.read_raw(timeout_s=1.0)
        self.assertIsNotNone(res)
        self.assertTrue(np.array_equal(res[0], frame))


class TestGrabber(unittest.TestCase):
    def test_grabber_pause_resume_and_work_size(self):
        w = SyntheticShmWriter(width=64, height=48, fmt=FMT_BGR)
        self.addCleanup(w.close)
        g = KvmFrameGrabber(shm_name=w.name, target_fps=60, work_size=(32, 24))
        g.start()
        self.addCleanup(g.stop)
        frame = np.full((48, 64, 3), 100, dtype=np.uint8)
        for _ in range(5):
            w.write_frame(frame, rotate=True)
            time.sleep(0.02)
        time.sleep(0.15)
        latest = g.get_latest()
        self.assertIsNotNone(latest)
        self.assertEqual(latest[0].shape, (24, 32, 3))
        count_before = g.frame_count
        self.assertGreaterEqual(count_before, 1)

        g.set_paused(True)
        time.sleep(0.1)
        for _ in range(10):
            w.write_frame(frame)
            time.sleep(0.01)
        time.sleep(0.1)
        self.assertEqual(g.frame_count, count_before)
        self.assertEqual(g.capture_fps, 0.0)
        self.assertFalse(g.stalled)

        g.set_paused(False)
        deadline = time.monotonic() + 1.0
        while g.frame_count == count_before and time.monotonic() < deadline:
            w.write_frame(frame)
            time.sleep(0.02)
        self.assertGreater(g.frame_count, count_before)


class TestHidClient(unittest.TestCase):
    def setUp(self):
        self.gw = MockHidGateway().start()
        self.addCleanup(self.gw.stop)

    def test_persistent_connection_and_ops(self):
        c = KvmHidClient("127.0.0.1", self.gw.port, timeout_s=2.0)
        self.addCleanup(c.close)
        self.assertTrue(c.ping())
        c.key_down("ctrl")
        c.key_up("ctrl")
        c.click("left", 10, 20, 100, 100, 30)
        c.send_input([{"op": "key_down", "key": "alt"}, {"sleep_ms": 50},
                      {"op": "key_up", "key": "alt"}])
        c.move_abs(1, 2, 3, 4, noreply=True)
        self.assertEqual(self.gw.connections, 1)   # persistent
        ops = [m["op"] for m in self.gw.received]
        self.assertIn("send_input", ops)
        combo = [m for m in self.gw.received if m["op"] == "send_input"][0]["events"]
        self.assertEqual([e.get("op") for e in combo], ["key_down", None, "key_up"])
        self.assertEqual(combo[1], {"sleep_ms": 50})
        # TCP_NODELAY set
        self.assertEqual(c._sock.getsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY), 1)

    def test_reconnect_after_drop(self):
        gw = MockHidGateway(drop_after=2).start()
        self.addCleanup(gw.stop)
        c = KvmHidClient("127.0.0.1", gw.port, timeout_s=1.0)
        self.addCleanup(c.close)
        c.key_down("a")   # served=1
        c.key_up("a")     # served=2
        with self.assertRaises(KvmHidError):
            c.key_down("a")   # server closes before reply
        c.key_down("a")   # auto reconnect
        self.assertGreaterEqual(gw.connections, 2)

    def test_human_active_sets_paused_and_releases(self):
        gw = MockHidGateway(human_active=True).start()
        self.addCleanup(gw.stop)
        c = KvmHidClient("127.0.0.1", gw.port, timeout_s=1.0)
        self.addCleanup(c.close)
        actions = CharacterActions(c, KEYS, human_priority=True)
        actions.attach_human_listener()
        actions.key_down("left")        # first reply says human_active -> paused + release_all
        self.assertTrue(actions.human_paused)
        ops = [m["op"] for m in gw.received]
        self.assertIn("release_all", ops)
        # further normal writes dropped
        self.assertFalse(actions.key_down("right"))
        self.assertGreaterEqual(actions.dropped_writes, 1)
        # human stops
        gw.human_active = False
        c.ping()
        self.assertFalse(actions.human_paused)
        self.assertTrue(actions.key_down("right"))


class TestCharacterActions(unittest.TestCase):
    def setUp(self):
        self.gw = MockHidGateway().start()
        self.addCleanup(self.gw.stop)
        self.c = KvmHidClient("127.0.0.1", self.gw.port, timeout_s=1.0)
        self.addCleanup(self.c.close)
        self.a = CharacterActions(self.c, KEYS)

    def test_override_gate_and_bypass(self):
        self.a.enter_override()
        self.assertFalse(self.a.key_down("left"))
        self.assertEqual(self.a.dropped_writes, 1)
        self.assertTrue(self.a.release_all(bypass=True))
        self.a.exit_override()
        self.assertTrue(self.a.key_down("left"))
        self.a.release_all()
        self.assertEqual(self.a.held_keys(), ())

    def test_wait_interruptible(self):
        self.assertEqual(self.a.wait_interruptible(0.02), "ok")
        self.a.enter_override()
        t0 = time.monotonic()
        self.assertEqual(self.a.wait_interruptible(1.0), "override")
        self.assertLess(time.monotonic() - t0, 0.2)
        self.a.exit_override()

    def test_tap_impulse_accumulates(self):
        self.a.tap_key("left", 0.03)
        self.a.tap_key("left", 0.03)
        self.a.tap_key("right", 0.05)
        imp = self.a.consume_tap_impulse()
        self.assertAlmostEqual(imp, -0.01, places=6)
        self.assertEqual(self.a.consume_tap_impulse(), 0.0)

    def test_jump_combo_and_teleport(self):
        self.assertTrue(self.a.jump("right"))
        combo = [m for m in self.gw.received if m["op"] == "send_input"][-1]["events"]
        self.assertEqual(combo[0], {"op": "key_down", "key": "right"})
        self.assertIn({"op": "key_down", "key": "alt"}, combo)
        self.assertEqual(combo[-1], {"op": "key_up", "key": "right"})
        self.assertTrue(self.a.teleport("left"))
        combo2 = [m for m in self.gw.received if m["op"] == "send_input"][-1]["events"]
        self.assertEqual(combo2[0], {"op": "key_down", "key": "left"})
        self.assertIn({"op": "key_down", "key": "d"}, combo2)
        self.assertEqual(combo2[-1], {"op": "key_up", "key": "left"})


if __name__ == "__main__":
    unittest.main()
