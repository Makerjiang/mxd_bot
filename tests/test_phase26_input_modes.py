"""离线单元测试：输入后端两种模式（HID / 本机窗口键鼠）。"""
import unittest

import kvm.local_window_client as lwc
from kvm.character_actions import CharacterActions
from kvm.feiyilai_client import FeiyilaiHidClient
from kvm.input_backend import build_hid_client, config_input_mode, normalize_input_mode
from kvm.local_window_client import LocalWindowHidClient, LocalWindowError, find_window_by_keywords, resolve_vk


class TestInputBackend(unittest.TestCase):
    def test_mode_normalize_and_factory(self):
        self.assertEqual(normalize_input_mode("hid"), "hid")
        self.assertEqual(normalize_input_mode("local"), "local_window")
        self.assertEqual(normalize_input_mode("本机"), "local_window")
        with self.assertRaises(ValueError):
            normalize_input_mode("bad_mode")
        self.assertEqual(config_input_mode({}), "hid")
        hid_default = build_hid_client({"hid": {"backend": "feiyilai"}})
        self.assertIsInstance(hid_default, FeiyilaiHidClient)
        cfg_local = {"input": {"mode": "local_window",
                               "local_window": {"title_keywords": ["冒险岛"]}}}
        local = build_hid_client(cfg_local)
        self.assertIsInstance(local, LocalWindowHidClient)
        self.assertEqual(local.keywords, ["冒险岛"])

    def test_key_mapping(self):
        self.assertEqual(resolve_vk("left"), 0x25)
        self.assertEqual(resolve_vk("right"), 0x27)
        self.assertEqual(resolve_vk("up"), 0x26)
        self.assertEqual(resolve_vk("down"), 0x28)
        self.assertEqual(resolve_vk("space"), 0x20)
        self.assertEqual(resolve_vk("ctrl"), 0x11)
        self.assertEqual(resolve_vk("a"), ord("A"))
        self.assertEqual(resolve_vk("pgup"), 0x21)
        self.assertEqual(resolve_vk("f5"), 0x74)
        with self.assertRaises(LocalWindowError):
            resolve_vk("not_a_key_xxx")

    def test_find_window_keyword_priority(self):
        wins = [
            {"hwnd": 1, "title": "其他程序", "cls": "X", "area": 5000, "foreground": True},
            {"hwnd": 2, "title": "冒险岛怀旧服 - 窗口", "cls": "Maple", "area": 1000, "foreground": False},
            {"hwnd": 3, "title": "冒险岛 登录", "cls": "Maple", "area": 3000, "foreground": False},
        ]
        w = find_window_by_keywords(["冒险岛"], windows=wins)
        self.assertEqual(w["hwnd"], 3)   # 非前台时选择面积最大的匹配窗口
        wins[1]["foreground"] = True
        w = find_window_by_keywords(["冒险岛"], windows=wins)
        self.assertEqual(w["hwnd"], 2)   # 优先前台匹配窗口
        self.assertIsNone(find_window_by_keywords(["不存在的标题"], windows=wins))

    def test_local_send_input_and_release(self):
        c = LocalWindowHidClient({"title_keywords": ["冒险岛"]})
        key_events = []
        mouse_events = []

        def fake_prepare():
            return 123

        def fake_key(vk, down):
            key_events.append((vk, bool(down)))
            return True

        def fake_mouse(flags, dx=0, dy=0, mouse_data=0):
            mouse_events.append((flags, dx, dy))
            return True

        c._prepare_input = fake_prepare
        c._send_key_event = fake_key
        c._send_mouse_event = fake_mouse
        c.send_input([
            {"op": "key_down", "key": "right"},
            {"op": "key_down", "key": "space"},
            {"sleep_ms": 5},
            {"op": "key_up", "key": "space"},
            {"op": "key_up", "key": "right"},
        ])
        self.assertEqual(key_events, [(0x27, True), (0x20, True), (0x20, False), (0x27, False)])
        self.assertEqual(c._down_keys, set())
        st = c.send_stats()
        self.assertEqual(st["send_input_count"], 1)
        self.assertGreaterEqual(st["key_writes"], 4)

        # 单键按下后 release_all 必须补发抬起，避免卡键
        key_events.clear()
        c.key_down("left")
        self.assertIn("left", c._down_keys)
        c.mouse_down("left")
        c.release_all()
        self.assertIn((0x25, False), key_events)
        self.assertEqual(c._down_keys, set())
        self.assertIn(lwc.MOUSEEVENTF_LEFTUP, [e[0] for e in mouse_events])

        c.key_down("a")
        c.key_up("a")
        self.assertEqual(key_events[-2:], [(ord("A"), True), (ord("A"), False)])

    def test_local_status_unbound(self):
        c = LocalWindowHidClient({"title_keywords": ["冒险岛"]})
        c.hwnd = None
        st = c.status()
        self.assertEqual(st["mode"], "local_window")
        self.assertFalse(st["bound"])
        self.assertFalse(st["connected"])
        self.assertEqual(st["window"]["keywords"], ["冒险岛"])
        self.assertEqual(c.window_info()["bound"], False)

    def test_swap_hid_keeps_actions_reference(self):
        class FakeHid:
            def __init__(self):
                self.released = 0
                self.closed = 0
                self.listener = None
                self.human_active = False

            def set_human_listener(self, fn):
                self.listener = fn

            def release_all(self):
                self.released += 1

            def close(self):
                self.closed += 1

        old = FakeHid()
        new = FakeHid()
        acts = CharacterActions(old, {"left": "left", "right": "right", "jump": "space"})
        acts.attach_human_listener()
        acts.swap_hid(new)
        self.assertIs(acts.hid, new)
        self.assertEqual(old.released, 1)
        self.assertEqual(old.closed, 1)
        self.assertIsNotNone(new.listener)
        self.assertEqual(acts.held_keys(), ())


if __name__ == "__main__":
    unittest.main()
