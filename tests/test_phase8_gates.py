"""Phase 8 gates: static isolation scan, config/external resource resolution, entrypoint & UI invariants."""
from __future__ import annotations

import os
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PROD_DIRS = ["kvm", "map_data", "navigation", "vision", "combat", "web"]
PROD_FILES = [ROOT / "run_bot.py"]
for d in PROD_DIRS:
    PROD_FILES.extend(sorted((ROOT / d).glob("*.py")))

FORBIDDEN = [
    ("SendInput", re.compile(r"\bSendInput\b")),
    ("SetCursorPos", re.compile(r"\bSetCursorPos\b")),
    ("keybd_event", re.compile(r"\bkeybd_event\b")),
    ("mss", re.compile(r"\bmss\b")),
    ("BitBlt", re.compile(r"\bBitBlt\b")),
    ("PIL.ImageGrab", re.compile(r"\bImageGrab\b")),
    ("ReadProcessMemory", re.compile(r"\bReadProcessMemory\b")),
    ("SharedMemory(create=True)", re.compile(r"SharedMemory\s*\([^)]*create\s*=\s*True")),
    (".unlink(", re.compile(r"\.unlink\s*\(")),
    ("hardcoded drive letter", re.compile(r"(?:^|[\s\"'(=])[A-Za-z]:[\\/]", re.MULTILINE)),
]


# 本机窗口键鼠模式（用户显式要求的第二种输入模式）允许使用的本地输入 API
LOCAL_INPUT_ALLOWED = {
    ROOT / "kvm" / "local_window_client.py",
    ROOT / "kvm" / "local_window_capture.py",
}
LOCAL_INPUT_LABELS = {"SendInput", "SetCursorPos", "keybd_event", "BitBlt"}


class TestStaticIsolation(unittest.TestCase):
    def test_production_files_discovered(self):
        names = {p.name for p in PROD_FILES}
        for expected in ("shm_capture.py", "hid_client.py", "character_actions.py",
                         "override_server.py", "runtime_engine.py", "server.py", "run_bot.py"):
            self.assertIn(expected, names)

    def test_zero_forbidden_hits(self):
        hits = []
        for path in PROD_FILES:
            text = path.read_text(encoding="utf-8")
            for label, rx in FORBIDDEN:
                if label in LOCAL_INPUT_LABELS and path in LOCAL_INPUT_ALLOWED:
                    continue
                for m in rx.finditer(text):
                    line_no = text.count("\n", 0, m.start()) + 1
                    hits.append(f"{path.relative_to(ROOT)}:{line_no} [{label}] {m.group(0)!r}")
        self.assertEqual(hits, [], "forbidden production patterns found:\n" + "\n".join(hits))

    def test_shm_reader_readonly(self):
        text = (ROOT / "kvm" / "shm_capture.py").read_text(encoding="utf-8")
        self.assertIn("create=False", text)
        self.assertNotIn("create=True", text)
        self.assertNotIn(".unlink(", text)
        self.assertIn("cv2.setNumThreads(1)", text)

    def test_constant_time_hid_no_local_input(self):
        text = (ROOT / "kvm" / "hid_client.py").read_text(encoding="utf-8")
        self.assertIn("TCP_NODELAY", text)
        self.assertIn("connect((self.host, self.port))", text)


class TestConfigAndResources(unittest.TestCase):
    def test_config_and_external_paths_resolve(self):
        from web.runtime_engine import load_config
        cfg = load_config()
        md = cfg["map_data"]
        self.assertTrue(os.path.isabs(md["maps_dir"]))
        self.assertTrue(Path(md["maps_dir"]).is_dir(), md["maps_dir"])
        self.assertTrue(Path(md["map_base_dir"]).is_dir(), md["map_base_dir"])
        self.assertTrue(Path(cfg["physics_profile"]).is_file())
        self.assertTrue(Path(md["ocr_aliases"]).is_file())
        self.assertTrue(Path(cfg["vision"]["weights_path"]).is_file(), cfg["vision"]["weights_path"])
        # required key bindings present
        for k in ("left", "right", "up", "down", "jump", "teleport", "attack",
                  "skill_1", "skill_2", "skill_3", "pickup", "hp_pot", "mp_pot"):
            self.assertIn(k, cfg["keys"])
            self.assertTrue(cfg["keys"][k])

    def test_physics_profile_fields(self):
        import json
        prof = json.loads((ROOT / "config" / "physics_profile.json").read_text(encoding="utf-8"))
        for k in ("gravity", "jump_vy0", "max_fall_speed", "walk_speed", "feet_offset", "obs_lag_sec"):
            self.assertIn(k, prof)

    def test_map_loader_external_map(self):
        from map_data.map_loader import load_map
        from web.runtime_engine import load_config
        cfg = load_config()
        md = load_map(102000000, cfg["map_data"]["maps_dir"], cfg["map_data"]["map_base_dir"])
        self.assertEqual(md.name, "勇士部落")
        self.assertGreater(len(md.footholds), 100)
        self.assertIsNotNone(md.minimap)


class TestEntrypointAndUI(unittest.TestCase):
    def test_run_bot_import_and_args(self):
        import run_bot
        self.assertTrue(callable(run_bot.main))
        self.assertTrue(callable(run_bot.build_components))
        args = run_bot.parse_args(["--no-web", "--no-override", "--web-port", "18088"])
        self.assertTrue(args.no_web)
        self.assertTrue(args.no_override)
        self.assertEqual(args.web_port, 18088)

    def test_frontend_files_and_override_card(self):
        static = ROOT / "web" / "static"
        html = (static / "index.html").read_text(encoding="utf-8")
        js = (static / "app.js").read_text(encoding="utf-8")
        css = (static / "style.css").read_text(encoding="utf-8")
        for token in ("小游戏高优接管中", "概览", "平台拓扑", "视觉与按键",
                      "page-overview", "page-topology", "page-vision",
                      "override-card", "live-canvas", "topo-svg", "minimap-img",
                      "skill-svg", "key-test-list", "bar-hp",
                      "功能按键", "key-edit-list", "btn-add-attack-skill",
                      "随机时间加减", "inp-random-ms", "技能编辑器（单攻 / 群攻 / 辅助）",
                      "框选游戏窗口", "btn-crop-apply", "crop-hint", "st-filter", "st-town",
                      "自动扫描窗口", "btn-crop-auto", "框选小地图", "sel-patrol-mode",
                      "启动脚本"):
            self.assertIn(token, html, token)
        for token in ("/api/state", "/api/command", "/api/frame", "/api/minimap_frame",
                      "/api/topology", "/api/topology/live", "/api/logs",
                      "override-card", "S.gen", "preview_acquire", "preview_release",
                      "set_key", "set_random_ms", "renderKeyEditor", "skillCategory",
                      "set_capture_crop", "drawOverlay", "target_blocked",
                      "auto_locate_window", "autoLocateWindow"):
            self.assertIn(token, js, token)
        self.assertIn("@media", css)
        # no external network URLs (SVG namespace is not a network fetch)
        low_js = js.lower().replace("http://www.w3.org/2000/svg", "")
        low_html = html.lower()
        for text in (low_js, low_html, css.lower()):
            self.assertNotIn("http://", text)
            self.assertNotIn("https://", text)
            self.assertNotIn("//cdn", text)


if __name__ == "__main__":
    unittest.main()
