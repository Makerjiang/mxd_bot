"""Phase 7 tests: runtime low-power override pause, preview leases, frame status semantics,
localhost HTTP security rules, command allowlist, topology/logs/state APIs."""
from __future__ import annotations

import http.client
import json
import os
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np

from combat.attack_skills import AttackSkill
from web.runtime_engine import RuntimeEngine, load_config
from web.server import BotWebServer

ROOT = Path(__file__).resolve().parent.parent


def _cfg(**over):
    cfg = {
        "vision": {"target_fps": 30, "facing": {"hysteresis": 2, "min_abs_dx": 2}},
        "display": {"work_width": 128, "work_height": 72},
        "web": {"preview_lease_s": 2.5, "preview_jpeg_quality": 70},
        "map_data": {"maps_dir": "e:/Po/mxd2/data/maps_json",
                     "map_base_dir": "e:/Po/mxd2/data/map_base"},
        "navigation": {"narrow_width_px": 70},
        "physics": {"character_speed_pct": 100, "teleport_dist_x": 180},
        "keys": {"left": "left", "right": "right", "jump": "alt", "attack": "ctrl"},
    }
    cfg.update(over)
    return cfg


class FakeGrabber:
    def __init__(self):
        self.seq = 10
        self.has_frame = True
        self.paused = False
        self.pause_calls = []
        self.frame = np.zeros((72, 128, 3), dtype=np.uint8)
        self.frame[:, :, 2] = 120
        self.capture_fps = 0.0 if self.paused else 58.0
        self.started = 0
        self.stopped = 0

    def start(self):
        self.started += 1
        return self

    def stop(self):
        self.stopped += 1

    def set_paused(self, paused: bool):
        self.paused = bool(paused)
        self.pause_calls.append(self.paused)

    def get_latest(self):
        if not self.has_frame:
            return None
        return self.frame.copy(), {"seq": self.seq}


class FakeDetector:
    def __init__(self):
        self.calls = 0
        self.shapes = []

    def detect(self, frame):
        self.calls += 1
        self.shapes.append(tuple(frame.shape[:2]))
        return []


class FakeActions:
    def __init__(self):
        self.override_active = False
        self.human_paused = False
        self.released = 0
        self.pressed = []

    def release_all(self, bypass=False):
        self.released += 1
        return True

    def press(self, key, duration_s=0.06, bypass=False):
        self.pressed.append((key, round(duration_s, 3)))
        return True


class FakeCombat:
    def __init__(self):
        self.ticks = 0
        self.resets = 0
        self.auto_combat = True
        self.skills = []

    def tick(self, now, px, py, objects, facing=None, platform_bounds=None):
        self.ticks += 1
        return {"mode": "idle"}

    def reset_transient_on_resume(self, now):
        self.resets += 1


class FakeNavigator:
    def __init__(self):
        self.resets = 0
        self.state = "IDLE"
        self.path = None
        self.step_idx = 0

    def reset_transient_on_resume(self, now=None):
        self.resets += 1


class FakeOverride:
    def __init__(self):
        self.active = False
        self.game_type = ""
        self.phase = ""
        self.started_at = 0.0


class EngineHarness(unittest.TestCase):
    def _make(self):
        self.grabber = FakeGrabber()
        self.detector = FakeDetector()
        self.actions = FakeActions()
        self.actions.keys = dict(_cfg()["keys"])
        self.combat = FakeCombat()
        self.nav = FakeNavigator()
        self.ov = FakeOverride()
        now_holder = {"t": 0.0}
        self.now_holder = now_holder
        self.eng = RuntimeEngine(_cfg(), grabber=self.grabber, actions=self.actions,
                                 detector=self.detector, combat_engine=self.combat,
                                 navigator=self.nav, override_server=self.ov,
                                 now_fn=lambda: now_holder["t"])
        return self.eng


class TestRuntimeEngine(EngineHarness):
    def test_override_pause_low_power_and_resume(self):
        eng = self._make()
        r = eng.tick(1.0)
        self.assertEqual(self.detector.calls, 1)
        self.assertEqual(self.combat.ticks, 1)
        eng.acquire_preview(1.0)
        self.assertTrue(eng.preview_active(1.0))
        # override begins: grabber paused, preview lease cancelled, no vision/combat
        self.ov.active = True
        self.ov.game_type = "lying_detector"
        self.ov.phase = "playing"
        self.ov.started_at = 1234567.0
        r = eng.tick(1.02)
        self.assertEqual(r["mode"], "override")
        self.assertTrue(r["paused"])
        self.assertTrue(r["override_active"])
        self.assertEqual(r["override_game_type"], "lying_detector")
        self.assertEqual(r["override_phase"], "playing")
        self.assertEqual(r["override_started_at"], 1234567.0)
        self.assertTrue(self.grabber.paused)
        self.assertIn(True, self.grabber.pause_calls)
        self.assertFalse(eng.preview_active(1.03))
        self.assertEqual(self.detector.calls, 1)
        self.assertEqual(self.combat.ticks, 1)
        self.assertGreaterEqual(self.nav.resets, 1)
        # override ends: resume grabber + transient reset + vision resumes
        self.ov.active = False
        nav_before, combat_before, rel_before = self.nav.resets, self.combat.resets, self.actions.released
        r = eng.tick(2.0)
        self.assertFalse(r["paused"])
        self.assertFalse(self.grabber.paused)
        self.assertEqual(self.detector.calls, 2)
        self.assertEqual(self.combat.ticks, 2)
        self.assertGreater(self.nav.resets, nav_before)
        self.assertGreater(self.combat.resets, combat_before)
        self.assertGreater(self.actions.released, rel_before)

    def test_capture_crop_applied_before_vision(self):
        eng = self._make()
        self.assertEqual(eng.crop_norm, None)
        norm = eng.set_crop_norm([0.0, 0.0, 0.5, 0.5])
        self.assertEqual(norm, [0.0, 0.0, 0.5, 0.5])
        r = eng.tick(1.0)
        self.assertEqual(r["raw_size"], [128, 72])
        self.assertEqual(r["crop_size"], [64, 36])
        self.assertEqual(r["capture_crop_norm"], [0.0, 0.0, 0.5, 0.5])
        # detector saw the cropped frame (36 rows x 64 cols)
        self.assertEqual(self.detector.shapes[-1], (36, 64))
        # disabling crop restores full frame
        eng.set_crop_norm(None)
        r = eng.tick(1.1)
        self.assertEqual(r["crop_size"], [128, 72])
        self.assertIsNone(r["capture_crop_norm"])
        self.assertEqual(self.detector.shapes[-1], (72, 128))
        # invalid norm is ignored
        self.assertIsNone(eng.set_crop_norm([0.8, 0.2, 0.1, 0.5]))

    def test_town_target_block(self):
        eng = self._make()
        eng.cfg["vision"]["target_filter"] = {"town_names": ["宠物公园"], "block_in_town": True}
        eng.map_name = "宠物公园"
        r = eng.tick(1.0)
        self.assertTrue(r["target_blocked"])
        self.assertEqual(r["target_block_reason"], "town")
        eng.map_name = "蚂蚁洞"
        r = eng.tick(1.1)
        self.assertFalse(r["target_blocked"])
        # MapData is_town also blocks
        import types
        eng.map_data = types.SimpleNamespace(is_town=True)
        r = eng.tick(1.2)
        self.assertTrue(r["target_blocked"])
        self.assertEqual(r["target_block_reason"], "town")

    def test_human_pause_low_power(self):
        eng = self._make()
        self.actions.human_paused = True
        r = eng.tick(3.0)
        self.assertEqual(r["mode"], "human_paused")
        self.assertTrue(r["paused"])
        self.assertEqual(self.detector.calls, 0)
        self.assertEqual(self.combat.ticks, 0)

    def test_frame_payload_status_semantics(self):
        eng = self._make()
        # no lease -> 204 (no encoding)
        st, data, hdr = eng.frame_payload(10.0)
        self.assertEqual(st, 204)
        self.assertIsNone(data)
        self.assertEqual(eng.preview_encodes, 0)
        eng.acquire_preview(10.0)
        # first frame -> 200 jpeg
        st, data, hdr = eng.frame_payload(10.1)
        self.assertEqual(st, 200)
        self.assertTrue(data[:2] == b"\xff\xd8")
        self.assertEqual(hdr["X-Frame-Seq"], "10")
        self.assertEqual(eng.preview_encodes, 1)
        # same seq -> 204 unchanged, no extra encode
        st, data, hdr = eng.frame_payload(10.2)
        self.assertEqual(st, 204)
        self.assertIsNone(data)
        self.assertEqual(hdr.get("X-Frame-Unchanged"), "1")
        self.assertEqual(eng.preview_encodes, 1)
        # new seq -> 200 again
        self.grabber.seq = 11
        st, data, hdr = eng.frame_payload(10.3)
        self.assertEqual(st, 200)
        self.assertEqual(hdr["X-Frame-Seq"], "11")
        self.assertEqual(eng.preview_encodes, 2)
        # override -> 204 + X-Override-Active: 1 (lease cancelled)
        self.ov.active = True
        st, data, hdr = eng.frame_payload(10.4)
        self.assertEqual(st, 204)
        self.assertEqual(hdr["X-Override-Active"], "1")
        self.ov.active = False
        # waiting for first frame -> 503
        eng.acquire_preview(11.0)
        self.grabber.has_frame = False
        st, data, hdr = eng.frame_payload(11.1)
        self.assertEqual(st, 503)
        self.assertIsNone(data)

    def test_minimap_payload_override_and_lease(self):
        eng = self._make()
        eng.acquire_preview(5.0)
        st, data, hdr = eng.minimap_payload(5.1)
        self.assertEqual(st, 200)
        self.assertTrue(data[:2] == b"\xff\xd8")
        self.ov.active = True
        st, data, hdr = eng.minimap_payload(5.2)
        self.assertEqual(st, 204)
        self.assertEqual(hdr["X-Override-Active"], "1")
        self.ov.active = False
        st, data, hdr = eng.minimap_payload(100.0)   # lease expired
        self.assertEqual(st, 204)


class TestWebServer(EngineHarness):
    def setUp(self):
        self._make()
        self.srv = BotWebServer(self.eng, "127.0.0.1", 0).start()
        self.addCleanup(self.srv.stop)

    def _req(self, method, path, body=None, headers=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.srv.port, timeout=3)
        try:
            hdrs = dict(headers or {})
            payload = None
            if body is not None:
                payload = json.dumps(body).encode("utf-8") if not isinstance(body, (bytes, str)) else (
                    body.encode("utf-8") if isinstance(body, str) else body)
                hdrs.setdefault("Content-Type", "application/json")
            conn.request(method, path, body=payload, headers=hdrs)
            resp = conn.getresponse()
            return resp.status, dict(resp.getheaders()), resp.read()
        finally:
            conn.close()

    def _cmd(self, body, headers=None):
        st, hdrs, data = self._req("POST", "/api/command", body, headers)
        return st, hdrs, json.loads(data)

    def test_loopback_bind_enforced(self):
        with self.assertRaises(ValueError):
            BotWebServer(self.eng, "0.0.0.0", 0)

    def test_static_allowlist_and_no_external_scripts(self):
        st, hdrs, data = self._req("GET", "/")
        self.assertEqual(st, 200)
        self.assertIn("text/html", hdrs.get("Content-Type", ""))
        self.assertIn(b"mxd_bot", data)
        st, hdrs, data = self._req("GET", "/static/app.js")
        self.assertEqual(st, 200)
        self.assertIn(b"/api/state", data)
        st, hdrs, data = self._req("GET", "/static/style.css")
        self.assertEqual(st, 200)
        for bad in ("/static/server.py", "/static/..%2fserver.py", "/static/../server.py", "/static/%2e%2e/app.py"):
            st, _, _ = self._req("GET", bad)
            self.assertEqual(st, 403, bad)
        # no CDN / external network URLs in static assets (SVG namespace URI allowed)
        for f in ("index.html", "app.js", "style.css"):
            st, _, body = self._req("GET", "/static/" + f)
            low = body.decode("utf-8").lower()
            self.assertNotIn("https://", low)
            cleaned = low.replace("http://www.w3.org/2000/svg", "")
            self.assertNotIn("http://", cleaned, f)

    def test_host_origin_sec_fetch_site_guards(self):
        st, _, body = self._req("GET", "/api/state", headers={"Host": "evil.example.com"})
        self.assertEqual(st, 403)
        self.assertFalse(json.loads(body)["ok"])
        st, _, _ = self._req("GET", "/api/state", headers={"Origin": "http://evil.example.com"})
        self.assertEqual(st, 403)
        st, _, _ = self._req("GET", "/api/state", headers={"Origin": "null"})
        self.assertEqual(st, 403)
        st, _, _ = self._req("GET", "/api/state", headers={"Sec-Fetch-Site": "cross-site"})
        self.assertEqual(st, 403)
        st, _, _ = self._req("GET", "/api/state",
                             headers={"Origin": "http://127.0.0.1:%d" % self.srv.port,
                                      "Sec-Fetch-Site": "same-origin"})
        self.assertEqual(st, 200)
        # POST requires application/json
        st, _, _ = self._req("POST", "/api/command", b'{"action":"preview_release"}',
                             headers={"Content-Type": "text/plain"})
        self.assertEqual(st, 415)

    def test_command_allowlist_non_finite_and_preview_flow(self):
        st, _, r = self._cmd({"action": "drop_table"})
        self.assertEqual(st, 400)
        self.assertEqual(r["code"], "bad_action")
        raw = '{"action":"set_nav_params","speed_pct":NaN,"teleport_dist_x":180}'
        st, _, data = self._req("POST", "/api/command", raw)
        self.assertEqual(st, 400)
        self.assertEqual(json.loads(data)["code"], "bad_json")
        st, _, r = self._cmd({"action": "set_nav_params", "speed_pct": 999, "teleport_dist_x": 180})
        self.assertEqual(st, 400)
        # preview via command + frame endpoint
        st, _, r = self._cmd({"action": "preview_acquire"})
        self.assertTrue(r["ok"])
        st, hdrs, data = self._req("GET", "/api/frame")
        self.assertEqual(st, 200)
        self.assertEqual(hdrs.get("Content-Type"), "image/jpeg")
        self.assertTrue(data[:2] == b"\xff\xd8")
        st, hdrs, data = self._req("GET", "/api/frame")
        self.assertEqual(st, 204)
        self.assertEqual(hdrs.get("X-Frame-Unchanged"), "1")
        st, hdrs, data = self._req("GET", "/api/minimap_frame")
        self.assertEqual(st, 200)
        self.assertTrue(data[:2] == b"\xff\xd8")
        # override -> 204 + X-Override-Active: 1 on both frame endpoints
        self.ov.active = True
        self.ov.game_type = "lying_detector"
        self.ov.phase = "playing"
        st, hdrs, data = self._req("GET", "/api/frame")
        self.assertEqual(st, 204)
        self.assertEqual(hdrs.get("X-Override-Active"), "1")
        st, hdrs, data = self._req("GET", "/api/minimap_frame")
        self.assertEqual(st, 204)
        self.assertEqual(hdrs.get("X-Override-Active"), "1")
        st, _, r = self._cmd({"action": "preview_release"})
        self.assertTrue(r["ok"])

    def test_commands_start_stop_keys_and_nav(self):
        st, _, r = self._cmd({"action": "start"})
        self.assertTrue(r["ok"])
        self.assertTrue(r["state"]["running"])
        st, _, r = self._cmd({"action": "key_test", "key": "jump", "duration_ms": 50})
        self.assertTrue(r["ok"])
        self.assertEqual(self.actions.pressed, [("alt", 0.05)])
        st, _, r = self._cmd({"action": "key_test", "key": "nope"})
        self.assertEqual(st, 400)
        st, _, r = self._cmd({"action": "set_nav_params", "speed_pct": 120, "teleport_dist_x": 200})
        self.assertTrue(r["ok"])
        self.assertEqual(self.eng.cfg["physics"]["character_speed_pct"], 120.0)
        st, _, r = self._cmd({"action": "set_auto_combat", "value": False})
        self.assertTrue(r["ok"])
        self.assertFalse(self.combat.auto_combat)
        from combat.attack_skills import AttackSkill
        self.combat.skills = [AttackSkill()]
        st, _, r = self._cmd({"action": "set_skill", "index": 0, "reach_x": 130, "behind_x": 40})
        self.assertTrue(r["ok"])
        self.assertEqual(self.combat.skills[0].reach_x, 130.0)
        st, _, r = self._cmd({"action": "set_skill", "index": 0, "reach_x": -5})
        self.assertEqual(st, 400)
        st, _, r = self._cmd({"action": "stop"})
        self.assertTrue(r["ok"])
        self.assertFalse(r["state"]["running"])
        self.assertGreaterEqual(self.actions.released, 1)

    def test_state_logs_topology_and_live(self):
        st, _, r = self._cmd({"action": "load_map", "map_id": 102000000})
        self.assertTrue(r["ok"], r)
        self.assertEqual(r["name"], "勇士部落")
        self.assertGreater(r["footholds"], 0)
        # state includes override fields
        st, _, body = self._req("GET", "/api/state")
        state = json.loads(body)["state"]
        for k in ("override_active", "override_game_type", "override_phase", "override_started_at"):
            self.assertIn(k, state)
        # logs
        st, _, body = self._req("GET", "/api/logs")
        logs = json.loads(body)
        self.assertTrue(logs["ok"])
        self.assertTrue(any("102000000" in ln for ln in logs["lines"]))
        # topology static layers
        st, _, body = self._req("GET", "/api/topology")
        topo = json.loads(body)
        self.assertTrue(topo["ok"])
        self.assertEqual(topo["map_id"], 102000000)
        self.assertGreater(len(topo["platforms"]), 10)
        self.assertGreater(len(topo["ropes"]), 0)
        self.assertIn("feet_offset", topo)
        pl = topo["platforms"][0]
        for k in ("id", "x1", "y", "x2", "y2", "is_narrow"):
            self.assertIn(k, pl)
        # live topology payload
        self.eng.wx, self.eng.wy = 123.5, 456.0
        st, _, body = self._req("GET", "/api/topology/live")
        live = json.loads(body)
        self.assertTrue(live["ok"])
        self.assertEqual(live["wx"], 123.5)
        self.assertEqual(live["wy"], 456.0)
        self.assertIn("override_active", live)
        self.assertIn("feet_offset", live)

    def test_set_key_skill_and_random_timing_commands(self):
        # function key rebinding
        st, _, r = self._cmd({"action": "set_key", "name": "jump", "key": "Space"})
        self.assertTrue(r["ok"])
        self.assertEqual(r["key"], "space")
        self.assertEqual(self.eng.cfg["keys"]["jump"], "space")
        self.assertEqual(self.actions.keys["jump"], "space")
        st, _, r = self._cmd({"action": "set_key", "name": "jump", "key": "bad key!"})
        self.assertEqual(st, 400)
        st, _, r = self._cmd({"action": "set_key", "name": "unknown_key", "key": "k"})
        self.assertEqual(st, 400)
        # global random jitter
        st, _, r = self._cmd({"action": "set_random_ms", "random_ms": 65})
        self.assertTrue(r["ok"])
        self.assertEqual(self.combat.random_ms, 65.0)
        self.assertEqual(self.eng.cfg["combat"]["random_ms"], 65.0)
        st, _, r = self._cmd({"action": "set_random_ms", "random_ms": -1})
        self.assertEqual(st, 400)
        # skill key + timing + jitter editing (including support skill interval)
        self.combat.skills = [
            AttackSkill(name="basic", key="attack", is_hold=True),
            AttackSkill(name="support_1", key="skill_3", is_support=True, interval_s=60.0),
        ]
        st, _, r = self._cmd({"action": "set_skill", "index": 0, "key": "a", "cast_lock_ms": 350,
                              "jitter_ms": 25, "tap_ms": 45})
        self.assertTrue(r["ok"], r)
        self.assertEqual(self.combat.skills[0].key, "a")
        self.assertEqual(self.combat.skills[0].cast_lock_ms, 350)
        self.assertEqual(self.combat.skills[0].jitter_ms, 25.0)
        self.assertEqual(self.combat.skills[0].tap_ms, 45)
        sec = self.eng.cfg["combat"]["skill"]
        self.assertEqual((sec["key"], sec["cast_lock_ms"], sec["jitter_ms"]), ("a", 350, 25.0))
        self.combat._support_next = 999.0
        st, _, r = self._cmd({"action": "set_skill", "index": 1, "key": "q", "interval_s": 45,
                              "cast_lock_ms": 280, "jitter_ms": 35})
        self.assertTrue(r["ok"], r)
        sup = self.combat.skills[1]
        self.assertEqual((sup.key, sup.interval_s, sup.jitter_ms), ("q", 45.0, 35.0))
        self.assertEqual(self.combat._support_next, 0.0)   # new interval applies next tick
        sup_sec = self.eng.cfg["combat"]["support"]
        self.assertEqual((sup_sec["key"], sup_sec["interval_s"]), ("q", 45.0))
        st, _, r = self._cmd({"action": "set_skill", "index": 0, "key": "bad key!"})
        self.assertEqual(st, 400)
        st, _, r = self._cmd({"action": "set_skill", "index": 1, "interval_s": 0.1})
        self.assertEqual(st, 400)
        st, _, r = self._cmd({"action": "set_skill", "index": 0, "jitter_ms": 5000})
        self.assertEqual(st, 400)
        # state exposes editable timing fields
        st, _, body = self._req("GET", "/api/state")
        state = json.loads(body)["state"]
        self.assertEqual(state["random_ms"], 65.0)
        self.assertEqual(state["skills"][0]["jitter_ms"], 25.0)
        self.assertTrue(state["skills"][1]["is_support"])

    def test_config_persistence_on_command(self):
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "bot_config.json")
            raw = {
                "physics_profile": str(ROOT / "config" / "physics_profile.json"),
                "map_data": {"ocr_aliases": str(ROOT / "config" / "map_ocr_aliases.json")},
                "keys": {"jump": "alt", "attack": "ctrl", "skill_3": "s"},
                "combat": {"random_ms": 40, "skill": {"name": "basic", "key": "attack"}},
            }
            with open(path, "w", encoding="utf-8") as fh:
                json.dump(raw, fh)
            cfg = load_config(path)
            self.assertTrue(os.path.isabs(cfg["physics_profile"]))
            actions = FakeActions()
            actions.keys = dict(cfg["keys"])
            eng = RuntimeEngine(cfg, cfg_path=path, grabber=FakeGrabber(), actions=actions,
                                combat_engine=FakeCombat(), navigator=FakeNavigator(),
                                override_server=FakeOverride())
            srv = BotWebServer(eng, "127.0.0.1", 0).start()
            self.addCleanup(srv.stop)
            conn = http.client.HTTPConnection("127.0.0.1", srv.port, timeout=3)
            try:
                body = json.dumps({"action": "set_key", "name": "jump", "key": "space"})
                conn.request("POST", "/api/command", body=body, headers={"Content-Type": "application/json"})
                resp = conn.getresponse()
                data = json.loads(resp.read())
                self.assertTrue(data["ok"], data)
            finally:
                conn.close()
            with open(path, "r", encoding="utf-8") as fh:
                saved = json.load(fh)
            self.assertEqual(saved["keys"]["jump"], "space")
            # workspace-internal path persisted relative (portable config)
            self.assertEqual(saved["physics_profile"], "config/physics_profile.json")
            self.assertEqual(saved["map_data"]["ocr_aliases"], "config/map_ocr_aliases.json")

    def test_set_capture_crop_command_and_validation(self):
        st, _, r = self._cmd({"action": "set_capture_crop", "crop_norm": [0.0, 0.0, 0.5, 0.6]})
        self.assertTrue(r["ok"], r)
        self.assertEqual(r["crop_norm"], [0.0, 0.0, 0.5, 0.6])
        self.assertEqual(self.eng.crop_norm, [0.0, 0.0, 0.5, 0.6])
        self.assertEqual(self.eng.cfg["capture"]["crop_norm"], [0.0, 0.0, 0.5, 0.6])
        st, _, body = self._req("GET", "/api/state")
        self.assertEqual(json.loads(body)["state"]["capture_crop_norm"], [0.0, 0.0, 0.5, 0.6])
        for bad in ([0.6, 0.0, 0.5, 0.5], [0.0, 0.0, 0.01, 0.01], [0.0, 0.0, 1.2, 0.5], "abc"):
            st, _, r = self._cmd({"action": "set_capture_crop", "crop_norm": bad})
            self.assertEqual(st, 400, bad)
        st, _, data = self._req("POST", "/api/command",
                                '{"action":"set_capture_crop","crop_norm":[0,0,NaN,1]}')
        self.assertEqual(st, 400)
        self.assertEqual(json.loads(data)["code"], "bad_json")
        # null clears the lock
        st, _, r = self._cmd({"action": "set_capture_crop", "crop_norm": None})
        self.assertTrue(r["ok"])
        self.assertIsNone(self.eng.crop_norm)

    def test_auto_locate_window_command(self):
        from types import SimpleNamespace
        from vision.window_locator import GameWindowLocator
        frame = np.zeros((600, 800, 3), dtype=np.uint8)
        frame[:] = (180, 80, 20)
        frame[10:35, 40:600] = (250, 250, 250)
        frame[35:320, 40:600] = (100, 100, 100)
        self.eng.grabber.get_raw_latest = lambda: (frame, {"seq": 1})
        self.eng.window_locator = GameWindowLocator(ocr_fn=lambda img: SimpleNamespace(
            txts=["冒险岛怀旧服"], scores=[0.88], boxes=[None]))
        st, _, r = self._cmd({"action": "auto_locate_window"})
        self.assertEqual(st, 200, r)
        self.assertTrue(r["ok"], r)
        self.assertEqual(r["text"], "冒险岛怀旧服")
        self.assertEqual(r["crop_norm"], [0.0475, 0.015, 0.7588, 0.535])
        self.assertEqual(self.eng.crop_norm, [0.0475, 0.015, 0.7588, 0.535])
        self.assertEqual(self.eng.cfg["capture"]["crop_norm"], [0.0475, 0.015, 0.7588, 0.535])
        # not found -> HTTP 400 with error, crop unchanged
        self.eng.window_locator = GameWindowLocator(ocr_fn=lambda img: SimpleNamespace(
            txts=["其他程序"], scores=[0.9], boxes=[None]))
        st, _, r = self._cmd({"action": "auto_locate_window"})
        self.assertEqual(st, 400)
        self.assertFalse(r["ok"])

    def test_startup_auto_locate_pending(self):
        cfg = _cfg()
        cfg["capture"] = {"auto_locate": {"auto_on_start": True}}
        eng = RuntimeEngine(cfg, grabber=self.grabber, actions=self.actions,
                            detector=self.detector, combat_engine=self.combat,
                            now_fn=lambda: 1.0)
        called = []
        eng.locate_game_window = lambda: called.append(1) or {"crop_norm": [0, 0, 1, 1]}
        eng.tick(1.0)
        self.assertEqual(called, [1])
        eng.tick(1.1)
        self.assertEqual(called, [1])
        # default config (auto_locate absent) never triggers auto locate
        eng2 = RuntimeEngine(_cfg(), grabber=self.grabber, actions=self.actions,
                             detector=self.detector, combat_engine=self.combat,
                             now_fn=lambda: 1.0)
        self.assertFalse(eng2._auto_locate_pending)

    def test_body_limit_and_bad_json(self):
        big = b'{"action":"start","pad":"' + b"a" * (70 * 1024) + b'"}'
        try:
            st, _, body = self._req("POST", "/api/command", big)
        except (ConnectionAbortedError, ConnectionResetError, BrokenPipeError):
            # server aborted the oversized upload before the client finished writing
            pass
        else:
            self.assertEqual(st, 400)
            self.assertFalse(json.loads(body)["ok"])
        st, _, body = self._req("POST", "/api/command", b"{not json")
        self.assertEqual(st, 400)
        st, _, body = self._req("GET", "/api/nope")
        self.assertEqual(st, 404)


if __name__ == "__main__":
    unittest.main()
