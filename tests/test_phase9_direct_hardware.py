"""Phase 9 tests: direct capture-card grabber + direct Feiyilai HID client (no LKVM gateway)."""
from __future__ import annotations

import threading
import time
import unittest
from unittest import mock

import numpy as np

from kvm.feiyilai_client import FeiyilaiHidClient, FeiyilaiHidError, key_code
from kvm.direct_capture import DirectCaptureGrabber


class FakeHidBackend:
    def __init__(self):
        self.calls = []
        self.closed = False

    def key(self, code, down):
        self.calls.append(("key", code, bool(down)))

    def move_abs(self, x, y, w, h):
        self.calls.append(("move_abs", x, y, w, h))

    def button(self, button, down):
        self.calls.append(("button", button, bool(down)))

    def release_all(self):
        self.calls.append(("release_all",))

    def close(self):
        self.closed = True
        self.release_all()

    product = "fake-feiyilai"


class FakeCapture:
    def __init__(self, w=64, h=48):
        self.w, self.h = w, h
        self.released = False
        self.props = {}

    def isOpened(self):
        return True

    def set(self, prop, value):
        self.props[prop] = value
        return True

    def read(self):
        time.sleep(0.002)
        return True, np.zeros((self.h, self.w, 3), dtype=np.uint8)

    def release(self):
        self.released = True


class TestFeiyilaiHidClient(unittest.TestCase):
    def test_key_code_mapping(self):
        self.assertEqual(key_code("a"), 0x04)
        self.assertEqual(key_code("pgdn"), 0x4E)
        self.assertEqual(key_code("pagedown"), 0x4E)
        self.assertEqual(key_code("space"), 0x2C)
        self.assertEqual(key_code("alt"), 0xE2)
        self.assertEqual(key_code("shift"), 0xE1)
        self.assertEqual(key_code("left"), 0x50)
        self.assertEqual(key_code("end"), 0x4D)
        with self.assertRaises(FeiyilaiHidError):
            key_code("not_a_key")

    def test_client_operations_against_fake_backend(self):
        c = FeiyilaiHidClient()
        fake = FakeHidBackend()
        c._hid = fake
        self.assertTrue(c.ping())
        c.key_down("a")
        c.key_up("a")
        self.assertEqual(fake.calls[:2], [("key", 0x04, True), ("key", 0x04, False)])
        c.release_all()
        self.assertEqual(fake.calls[-1], ("release_all",))
        c.move_abs(10, 20, 1920, 1080)
        self.assertIn(("move_abs", 10, 20, 1920, 1080), fake.calls)
        c.mouse_down("left")
        c.mouse_up("left")
        self.assertIn(("button", "left", True), fake.calls)
        self.assertIn(("button", "left", False), fake.calls)
        c.send_input([
            {"op": "key_down", "key": "d"},
            {"op": "key_down", "key": "space"},
            {"sleep_ms": 1},
            {"op": "key_up", "key": "space"},
            {"op": "key_up", "key": "d"},
        ])
        self.assertIn(("key", 0x07, True), fake.calls)
        self.assertIn(("key", 0x2C, True), fake.calls)
        self.assertIn(("key", 0x2C, False), fake.calls)
        self.assertIn(("key", 0x07, False), fake.calls)
        c.set_human_listener(lambda active: None)   # compatibility no-op
        c.close()
        self.assertTrue(fake.closed)
        self.assertIsNone(c._hid)

    def test_parse_vid_pid_strings(self):
        c = FeiyilaiHidClient(vid="0x3553", pid="0xFC03")
        self.assertEqual((c.vid, c.pid), (0x3553, 0xFC03))


class TestDirectCaptureGrabber(unittest.TestCase):
    def test_grabber_start_resize_pause_stop(self):
        fake = FakeCapture(64, 48)
        with mock.patch("kvm.direct_capture.cv2.VideoCapture", return_value=fake):
            g = DirectCaptureGrabber(index=0, work_size=(32, 24), target_fps=60)
            g.start()
            try:
                deadline = time.time() + 2.0
                while g.frame_count < 3 and time.time() < deadline:
                    time.sleep(0.01)
                latest = g.get_latest()
                self.assertIsNotNone(latest)
                frame, meta = latest
                self.assertEqual(frame.shape, (24, 32, 3))
                self.assertEqual(meta.get("source"), "directshow")
                self.assertEqual(meta.get("width"), 32)
                self.assertEqual(meta.get("height"), 24)
                self.assertEqual(g.frame_size, (32, 24))
                self.assertGreater(g.capture_fps, 0.0)
                self.assertEqual(g.last_error, "")
                # pause stops producing new frames
                g.set_paused(True)
                self.assertTrue(g.paused)
                time.sleep(0.05)
                seq_paused = g.get_latest()[1]["seq"]
                time.sleep(0.08)
                self.assertEqual(g.get_latest()[1]["seq"], seq_paused)
                self.assertEqual(g.capture_fps, 0.0)
                g.set_paused(False)
                time.sleep(0.1)
                self.assertGreater(g.get_latest()[1]["seq"], seq_paused)
            finally:
                g.stop()
            self.assertFalse(g._thread.is_alive())
            self.assertTrue(fake.released)

    def test_open_failure_sets_error_and_retries(self):
        class BadCap:
            def isOpened(self):
                return False

            def release(self):
                pass

        with mock.patch("kvm.direct_capture.cv2.VideoCapture", return_value=BadCap()):
            g = DirectCaptureGrabber()
            g.start()
            try:
                deadline = time.time() + 1.0
                while not g.last_error and time.time() < deadline:
                    time.sleep(0.02)
                self.assertIn("cannot be opened", g.last_error)
                self.assertIsNone(g.get_latest())
            finally:
                g.stop()


if __name__ == "__main__":
    unittest.main()
