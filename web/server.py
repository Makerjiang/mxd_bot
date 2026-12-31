"""Localhost-only HTTP control plane (stdlib ThreadingHTTPServer, no third-party deps).

Security:
- loopback bind only; Host must be localhost/127.0.0.1/[::1]
- Origin (when present) must be a loopback http origin; Sec-Fetch-Site must be same-origin/none
- POST /api/command is a strict action allowlist; NaN/Infinity and non-finite numbers rejected
- static files served from a basename allowlist (no traversal, no external URLs)

Endpoints:
  GET  /api/state            full runtime snapshot (override_* fields included)
  GET  /api/logs?since=N     ring-buffer log lines
  GET  /api/topology         static platform/rope/portal layers for SVG rendering
  GET  /api/topology/live    lightweight >=15 Hz dynamic payload (YOU dot, route, override)
  GET  /api/frame            200 JPEG / 204 unchanged / 204 + X-Override-Active:1 / 503 waiting
  GET  /api/minimap_frame    zoomed minimap JPEG (same status semantics)
  POST /api/command          {"action": <allowlisted>, ...params}
"""
from __future__ import annotations

import json
import math
import re
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from combat.attack_skills import AttackSkill, skill_to_config
from map_data.map_loader import list_maps, load_map

STATIC_DIR = Path(__file__).resolve().parent / "static"
ALLOWED_STATIC = {"index.html": "text/html; charset=utf-8",
                  "app.js": "application/javascript; charset=utf-8",
                  "style.css": "text/css; charset=utf-8"}
MAX_BODY = 64 * 1024
LOOPBACK_HOSTS = {"localhost", "127.0.0.1", "::1"}
COMMAND_ACTIONS = {"start", "stop", "preview_acquire", "preview_release", "release_all",
                   "load_map", "set_auto_combat", "set_skill", "set_nav_params",
                   "key_test", "set_live", "set_key", "set_random_ms", "set_capture_crop",
                   "auto_locate_window", "set_character_anchor", "clear_character_anchor",
                   "capture_anchor_snapshot", "compare_localization",
                   "plan_topology_route", "world_topology_route", "set_recognition_method",
                   "set_fsm_patrol", "set_recognize_range",
                   "set_calibration", "restore_topology_backup",
                   "set_input_mode", "bind_local_window",
                   "set_patrol_mode", "set_minimap_rect", "add_skill", "delete_skill",
                   "custom_topology_get", "custom_topology_save",
                   "custom_topology_activate", "custom_topology_delete"}
KEY_NAME_RE = re.compile(r"^[A-Za-z0-9_]{1,16}$")


def _finite(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))


def _bad_constant(name: str):
    raise ValueError(f"non-finite number rejected: {name}")


def _skill_dict(sk: AttackSkill) -> dict:
    return {
        "name": sk.name, "key": sk.key,
        "kind": (getattr(sk, "kind", "") or ("support" if getattr(sk, "is_support", False)
                                             else ("single" if getattr(sk, "is_hold", False) else "aoe"))),
        "reach_x": sk.reach_x, "behind_x": sk.behind_x,
        "reach_y_up": sk.reach_y_up, "reach_y_down": sk.reach_y_down,
        "cast_lock_ms": sk.cast_lock_ms, "min_targets": sk.min_targets,
        "priority": int(getattr(sk, "priority", 0) or 0),
        "is_hold": sk.is_hold,
        "is_support": bool(getattr(sk, "is_support", False)),
        "interval_s": float(getattr(sk, "interval_s", 0.0) or 0.0),
        "jitter_ms": float(getattr(sk, "jitter_ms", 0.0) or 0.0),
        "tap_ms": int(getattr(sk, "tap_ms", 50) or 50),
    }


def _sync_skill_list_config(eng) -> list:
    """Materialize current runtime skills into cfg['combat']['skills'] and keep list in sync."""
    combat_cfg = (getattr(eng, "cfg", {}) or {}).setdefault("combat", {})
    skills = list(getattr(getattr(eng, "combat", None), "skills", None) or [])
    cur = combat_cfg.get("skills")
    if not isinstance(cur, list) or len(cur) != len(skills):
        cur = [skill_to_config(s) for s in skills]
        combat_cfg["skills"] = cur
    return cur


def _host_of(netloc: str) -> str:
    netloc = (netloc or "").strip().lower()
    if not netloc:
        return ""
    if netloc.startswith("["):
        end = netloc.find("]")
        return netloc[1:end] if end > 0 else ""
    return netloc.split(":", 1)[0]


class _Handler(BaseHTTPRequestHandler):
    engine = None
    server_version = "mxdBot/1.0"

    def log_message(self, fmt, *args):  # silence default stderr spam
        return

    # ---- helpers ----
    def _send_bytes(self, data: bytes, status: int = 200, ctype: str = "application/octet-stream",
                    extra: dict | None = None) -> None:
        self.send_response(status)
        if status != 204:
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
        else:
            self.send_header("Content-Length", "0")
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        for k, v in (extra or {}).items():
            self.send_header(k, str(v))
        self.end_headers()
        if status != 204 and data:
            try:
                self.wfile.write(data)
            except OSError:
                pass

    def _json(self, obj, status: int = 200) -> None:
        self._send_bytes(json.dumps(obj, ensure_ascii=False).encode("utf-8"), status,
                         "application/json; charset=utf-8")

    def _read_json_body(self) -> dict:
        try:
            length = int(self.headers.get("Content-Length", "0") or 0)
        except ValueError:
            length = 0
        if length < 0 or length > MAX_BODY:
            raise ValueError("body too large")
        raw = self.rfile.read(length) if length > 0 else b""
        if not raw:
            return {}
        try:
            obj = json.loads(raw.decode("utf-8"), parse_constant=_bad_constant)
        except (UnicodeDecodeError, ValueError, json.JSONDecodeError) as exc:
            raise ValueError(f"bad json: {exc}") from exc
        if not isinstance(obj, dict):
            raise ValueError("body must be an object")
        return obj

    def _security_ok(self) -> tuple[bool, str]:
        host_hdr = self.headers.get("Host", "")
        h = _host_of(host_hdr)
        if h not in LOOPBACK_HOSTS:
            return False, "host"
        origin = self.headers.get("Origin")
        if origin:
            try:
                u = urlparse(origin)
            except ValueError:
                return False, "origin"
            if u.scheme != "http" or (u.hostname or "").lower() not in LOOPBACK_HOSTS:
                return False, "origin"
        sfs = (self.headers.get("Sec-Fetch-Site") or "").strip().lower()
        if sfs and sfs not in ("same-origin", "none"):
            return False, "sec-fetch-site"
        return True, ""

    def _guard(self) -> bool:
        ok, why = self._security_ok()
        if not ok:
            self._json({"ok": False, "code": "forbidden", "error": f"blocked: {why}"}, status=403)
            return False
        return True

    # ---- routes ----
    def do_GET(self):
        if not self._guard():
            return
        url = urlparse(self.path)
        path = url.path
        if path in ("/", "/index.html"):
            return self._static("index.html")
        if path.startswith("/static/"):
            return self._static(path[len("/static/"):])
        if path == "/api/state":
            return self._json({"ok": True, "state": self.engine.status()})
        if path == "/api/logs":
            since = (parse_qs(url.query).get("since") or ["0"])[0]
            try:
                since_i = max(0, int(since))
            except ValueError:
                since_i = 0
            return self._json({"ok": True, "lines": self.engine.logs(since_i), "total": len(self.engine.logs(0))})
        if path == "/api/maps":
            eng = self.engine
            md_cfg = (getattr(eng, "cfg", {}) or {}).get("map_data") or {}
            maps: dict[int, str] = {}
            try:
                maps = list_maps(md_cfg.get("maps_dir", ""), md_cfg.get("map_base_dir"),
                                 names_csv=md_cfg.get("map_names_csv"))
            except Exception:  # noqa: BLE001
                maps = {}
            for k, v in ((getattr(eng, "cfg", {}) or {}).get("map_name_overrides") or {}).items():
                try:
                    maps[int(k)] = str(v)
                except (TypeError, ValueError):
                    continue
            items = [{"map_id": int(mid), "name": str(name or mid)}
                     for mid, name in sorted(maps.items())]
            return self._json({"ok": True, "maps": items,
                               "current": int(getattr(eng, "map_id", 0) or 0)})
        if path == "/api/topology":
            return self._json(self._topology())
        if path == "/api/topology/live":
            return self._json(self._topology_live())
        if path == "/api/frame":
            status, data, headers = self.engine.frame_payload()
            if status == 200:
                return self._send_bytes(data, 200, "image/jpeg", headers)
            return self._send_bytes(b"waiting" if status == 503 else b"", status,
                                    "text/plain; charset=utf-8", headers)
        if path == "/api/minimap_frame":
            status, data, headers = self.engine.minimap_payload()
            if status == 200:
                return self._send_bytes(data, 200, "image/jpeg", headers)
            return self._send_bytes(b"waiting" if status == 503 else b"", status,
                                    "text/plain; charset=utf-8", headers)
        if path == "/api/anchor_frame":
            data = self.engine.anchor_snapshot_jpeg()
            if data:
                return self._send_bytes(data, 200, "image/jpeg", {"Cache-Control": "no-store"})
            return self._send_bytes(b"waiting", 503, "text/plain; charset=utf-8")
        self._json({"ok": False, "code": "not_found", "error": "not found"}, status=404)

    def do_POST(self):
        if not self._guard():
            return
        url = urlparse(self.path)
        if url.path != "/api/command":
            return self._json({"ok": False, "code": "not_found", "error": "not found"}, status=404)
        ctype = (self.headers.get("Content-Type") or "").split(";")[0].strip().lower()
        if ctype != "application/json":
            return self._json({"ok": False, "code": "bad_content_type", "error": "application/json required"},
                              status=415)
        try:
            body = self._read_json_body()
        except ValueError as exc:
            return self._json({"ok": False, "code": "bad_json", "error": str(exc)}, status=400)
        action = body.get("action")
        if action not in COMMAND_ACTIONS:
            return self._json({"ok": False, "code": "bad_action", "error": f"unknown action: {action}"},
                              status=400)
        try:
            result = self._run_command(action, body)
        except ValueError as exc:
            return self._json({"ok": False, "code": "bad_request", "error": str(exc)}, status=400)
        except Exception as exc:  # noqa: BLE001
            return self._json({"ok": False, "code": "error", "error": repr(exc)}, status=500)
        if not isinstance(result, dict):
            result = {"ok": True, "result": result}
        result.setdefault("ok", True)
        return self._json(result)

    # ---- static ----
    def _static(self, name: str):
        base = Path(name).name
        if base != name or base not in ALLOWED_STATIC:
            return self._json({"ok": False, "code": "forbidden", "error": "forbidden"}, status=403)
        p = STATIC_DIR / base
        if not p.is_file():
            return self._json({"ok": False, "code": "not_found", "error": "missing static file"}, status=404)
        return self._send_bytes(p.read_bytes(), 200, ALLOWED_STATIC[base])

    # ---- topology ----
    def _physics(self) -> dict:
        cfg = getattr(self.engine, "cfg", {}) or {}
        prof_path = cfg.get("physics_profile")
        if prof_path:
            try:
                with open(prof_path, "r", encoding="utf-8-sig") as fh:
                    return json.load(fh)
            except Exception:  # noqa: BLE001
                pass
        return cfg.get("physics") or {}

    def _topology(self) -> dict:
        eng = self.engine
        md = getattr(eng, "map_data", None)
        cfg = getattr(eng, "cfg", {}) or {}
        nav_cfg = cfg.get("navigation") or {}
        narrow_px = float(nav_cfg.get("narrow_width_px", 70))
        phys = self._physics()
        feet_offset = float(phys.get("feet_offset", 56))
        try:
            setattr(eng, "_topo_feet_offset", feet_offset)
        except Exception:  # noqa: BLE001
            pass
        entry = getattr(eng, "topology_entry", None)
        if isinstance(entry, dict) and entry.get("custom") and entry.get("graph") is not None:
            graph = entry["graph"]
            platforms = []
            minx = miny = float("inf")
            maxx = maxy = float("-inf")
            for n in graph.nodes:
                x1, x2 = sorted((float(n.x_min), float(n.x_max)))
                y1 = float(n.y)
                platforms.append({"id": int(n.id), "x1": x1, "y": y1, "x2": x2, "y2": y1,
                                  "layer_id": int(getattr(n, "layer", 0) or 0),
                                  "is_narrow": (x2 - x1) < narrow_px})
                minx, maxx = min(minx, x1, x2), max(maxx, x1, x2)
                miny, maxy = min(miny, y1), max(maxy, y1)
            ropes = [{"id": int(r.id), "x": float(r.x), "y1": float(r.y1), "y2": float(r.y2),
                      "is_ladder": bool(r.is_ladder),
                      "top_platform_id": r.top_platform_id,
                      "bottom_platform_id": r.bottom_platform_id}
                     for r in graph.ladder_ropes]
            for r in graph.ladder_ropes:
                minx, maxx = min(minx, float(r.x)), max(maxx, float(r.x))
                miny, maxy = min(miny, float(r.y1), float(r.y2)), max(maxy, float(r.y1), float(r.y2))
            portals = []
            for i, p in enumerate(graph.portals or []):
                portals.append({
                    "index": i,
                    "name": str(p.get("name") or p.get("portalName") or i),
                    "x": float(p.get("x", 0) or 0), "y": float(p.get("y", 0) or 0),
                    "to_map": int(p.get("toMap", p.get("tm", 0)) or 0),
                })
            if not platforms and not ropes:
                minx, miny, maxx, maxy = 0.0, 0.0, 1.0, 1.0
            return {"ok": True, "custom": True,
                    "map_id": int(graph.map_id or eng.map_id or 0),
                    "map_name": str(graph.map_name or eng.map_name or ""),
                    "platforms": platforms, "ropes": ropes, "portals": portals,
                    "bounds": [minx, miny, maxx, maxy],
                    "feet_offset": feet_offset, "narrow_width_px": narrow_px,
                    "mobs": len(getattr(md, "mobs", [])) if md is not None else 0,
                    "doc04": eng._topology_payload() if hasattr(eng, "_topology_payload") else None}
        if md is None:
            return {"ok": True, "map_id": 0, "map_name": "", "platforms": [], "ropes": [],
                    "portals": [], "bounds": [0, 0, 1, 1], "feet_offset": feet_offset,
                    "narrow_width_px": narrow_px}
        platforms = []
        minx = miny = float("inf")
        maxx = maxy = float("-inf")
        for f in md.footholds:
            x1, x2 = sorted((float(f.x1), float(f.x2)))
            y1, y2 = float(f.y1), float(f.y2)
            platforms.append({"id": int(f.id), "x1": x1, "y": y1, "x2": x2, "y2": y2,
                              "layer_id": int(getattr(f, "layer_id", 0) or 0),
                              "is_narrow": (x2 - x1) < narrow_px})
            minx, maxx = min(minx, x1, x2), max(maxx, x1, x2)
            miny, maxy = min(miny, y1, y2), max(maxy, y1, y2)
        ropes = [{"id": int(r.id), "x": float(r.x), "y1": float(r.y1), "y2": float(r.y2),
                  "is_ladder": bool(getattr(r, "is_ladder", False))} for r in md.ropes]
        portals = [{"index": int(p.index), "name": getattr(p, "name", "") or getattr(p, "portal_name", ""),
                    "x": float(p.x), "y": float(p.y), "to_map": int(getattr(p, "to_map", 0) or 0)}
                   for p in md.portals]
        if not platforms:
            minx, miny, maxx, maxy = 0.0, 0.0, 1.0, 1.0
        return {"ok": True, "map_id": int(md.map_id), "map_name": md.name,
                "platforms": platforms, "ropes": ropes, "portals": portals,
                "bounds": [minx, miny, maxx, maxy],
                "feet_offset": feet_offset, "narrow_width_px": narrow_px,
                "mobs": len(md.mobs),
                "doc04": eng._topology_payload() if hasattr(eng, "_topology_payload") else None}

    def _topology_live(self) -> dict:
        eng = self.engine
        now = eng.now_fn()
        ov = eng.override_active
        route = None
        nav_state = ""
        nav = getattr(eng, "navigator", None)
        if nav is not None:
            nav_state = str(getattr(nav, "state", ""))
            path = getattr(nav, "path", None)
            steps = getattr(path, "steps", None)
            idx = int(getattr(nav, "step_idx", 0) or 0)
            if steps:
                route = []
                for s in steps[idx:idx + 6]:
                    edge = getattr(s, "edge", s)
                    route.append({"kind": str(getattr(edge, "kind", "")),
                                  "from_pid": int(getattr(s, "from_pid", 0) or 0),
                                  "to_pid": int(getattr(s, "to_pid", 0) or 0),
                                  "takeoff_x": float(getattr(edge, "takeoff_x", 0.0) or 0.0),
                                  "land_x": float(getattr(edge, "land_x", 0.0) or 0.0)})
        feet = float(getattr(eng, "_topo_feet_offset", 56.0) or 56.0)
        return {"ok": True, "ts": time.time(), "wx": round(float(eng.wx), 2), "wy": round(float(eng.wy), 2),
                "feet_offset": feet, "facing": int(eng.facing.facing), "mode": eng.mode,
                "nav_state": nav_state, "route": route, "paused": bool(eng.mode in ("override", "human_paused")),
                "override_active": bool(ov), "override_game_type": eng.override_game_type if ov else "",
                "override_phase": eng.override_phase if ov else "",
                "override_started_at": eng.override_started_at if ov else 0.0}

    # ---- commands ----
    def _run_command(self, action: str, body: dict) -> dict:
        eng = self.engine
        if action == "start":
            return {"ok": True, "state": eng.start()}
        if action == "stop":
            return {"ok": True, "state": eng.stop()}
        if action == "preview_acquire":
            return eng.acquire_preview()
        if action == "preview_release":
            return eng.release_preview()
        if action == "release_all":
            if eng.actions is not None:
                eng.actions.release_all(bypass=True)
            return {"ok": True}
        if action == "load_map":
            mid = body.get("map_id")
            if isinstance(mid, bool) or not isinstance(mid, (int, str)):
                raise ValueError("map_id required")
            try:
                map_id = int(mid)
            except ValueError as exc:
                raise ValueError("map_id must be int") from exc
            res = eng.apply_map_data(map_id, source="ui")
            return {"ok": True, **res}
        if action == "set_auto_combat":
            v = body.get("value")
            if not isinstance(v, bool):
                raise ValueError("value must be bool")
            if v and eng._fsm_worker is not None and eng._fsm_worker.running:
                eng.set_fsm_patrol(False)
            if eng.combat is not None:
                eng.combat.auto_combat = v
            eng.log("自动战斗: %s" % ("开" if v else "关"))
            return {"ok": True, "auto_combat": v}
        if action == "set_fsm_patrol":
            v = body.get("value")
            if not isinstance(v, bool):
                raise ValueError("value must be bool")
            route = body.get("route")
            ao = body.get("attack_only")
            if ao is not None and not isinstance(ao, bool):
                raise ValueError("attack_only must be bool")
            ae = body.get("attack_enabled")
            if ae is not None and not isinstance(ae, bool):
                raise ValueError("attack_enabled must be bool")
            return eng.set_fsm_patrol(v, route=route, attack_only=ao, attack_enabled=ae)
        if action == "set_patrol_mode":
            return eng.set_patrol_mode(str(body.get("mode") or body.get("value") or "off"))
        if action == "custom_topology_get":
            mid = body.get("map_id")
            if mid in ("", None):
                mid = None
            return eng.get_custom_topology(mid, blank=bool(body.get("blank", False)),
                                           map_name=str(body.get("map_name") or ""))
        if action == "custom_topology_save":
            return eng.save_custom_topology(body)
        if action == "custom_topology_activate":
            mid = body.get("map_id")
            if mid in ("", None):
                mid = None
            return eng.activate_custom_topology(mid)
        if action == "custom_topology_delete":
            mid = body.get("map_id")
            if mid in ("", None):
                mid = None
            return eng.delete_custom_topology(mid)
        if action == "set_minimap_rect":
            rect = body.get("rect_norm")
            return eng.set_minimap_rect(rect)
        if action == "auto_locate_window":
            res = eng.locate_game_window()
            return {"ok": True, **res}
        if action == "set_capture_crop":
            norm = body.get("crop_norm")
            if norm is None:
                eng.set_crop_norm(None)
                eng.save_config()
                eng.log("已解除游戏窗口锁定（全画面）")
                return {"ok": True, "crop_norm": None}
            if not isinstance(norm, (list, tuple)) or len(norm) != 4:
                raise ValueError("crop_norm must be [x1,y1,x2,y2]")
            if not all(_finite(v) for v in norm):
                raise ValueError("crop_norm values must be finite numbers")
            x1, y1, x2, y2 = [float(v) for v in norm]
            if not (0.0 <= x1 < x2 <= 1.0 and 0.0 <= y1 < y2 <= 1.0):
                raise ValueError("crop_norm must satisfy 0<=x1<x2<=1 and 0<=y1<y2<=1")
            if (x2 - x1) < 0.05 or (y2 - y1) < 0.05:
                raise ValueError("crop region too small")
            applied = eng.set_crop_norm([x1, y1, x2, y2])
            if applied is None:
                raise ValueError("invalid crop_norm")
            eng.save_config()
            eng.log("锁定游戏窗口裁剪: %s" % applied)
            return {"ok": True, "crop_norm": applied}
        if action == "set_character_anchor":
            res = eng.save_character_anchor(body.get("rect_norm"), standard=body.get("standard", "auto"))
            return res
        if action == "clear_character_anchor":
            return eng.clear_character_anchor()
        if action == "capture_anchor_snapshot":
            return eng.capture_anchor_snapshot()
        if action == "compare_localization":
            return eng.compare_localization()
        if action == "plan_topology_route":
            return eng.plan_topology_route(goal_pid=body.get("goal_pid"),
                                           goal_x=body.get("goal_x"),
                                           goal_y=body.get("goal_y"))
        if action == "world_topology_route":
            return eng.world_topology_route(body.get("target_map_id", body.get("to_map")))
        if action == "set_recognition_method":
            return eng.set_recognition_method(str(body.get("method") or body.get("value") or ""))
        if action == "set_key":
            name = body.get("name")
            keys = (eng.cfg or {}).get("keys")
            if not isinstance(keys, dict) or not isinstance(name, str) or name not in keys:
                raise ValueError("unknown key name")
            raw = body.get("key")
            if not isinstance(raw, str) or not KEY_NAME_RE.match(raw.strip()):
                raise ValueError("key must be 1..16 chars [A-Za-z0-9_]")
            key_val = raw.strip().lower()
            keys[name] = key_val
            if eng.actions is not None and isinstance(getattr(eng.actions, "keys", None), dict):
                eng.actions.keys[name] = key_val
            eng.save_config()
            eng.log("改键: %s -> %s" % (name, key_val))
            return {"ok": True, "name": name, "key": key_val, "keys": dict(keys)}
        if action == "set_random_ms":
            v = body.get("random_ms")
            if not _finite(v) or not (0 <= float(v) <= 1000):
                raise ValueError("random_ms must be within 0..1000")
            eng.combat.random_ms = float(v)
            (eng.cfg.setdefault("combat", {}))["random_ms"] = float(v)
            eng.save_config()
            eng.log("随机时间 ± %d ms" % int(float(v)))
            return {"ok": True, "random_ms": eng.combat.random_ms}
        if action == "set_skill":
            idx = body.get("index")
            if isinstance(idx, bool) or not isinstance(idx, int):
                raise ValueError("index must be int")
            skills = getattr(eng.combat, "skills", None) or []
            if idx < 0 or idx >= len(skills):
                raise ValueError("skill index out of range")
            sk = skills[idx]
            kind_req = body.get("kind")
            if kind_req is not None:
                kind_req = str(kind_req or "").strip().lower()
                if kind_req not in ("single", "aoe", "support"):
                    raise ValueError("kind must be single/aoe/support")
                sk.kind = kind_req
                if kind_req == "support":
                    sk.is_support = True
                    sk.is_hold = False
                    sk.min_targets = 0
                    if not sk.interval_s or sk.interval_s <= 0:
                        sk.interval_s = 60.0
                    if sk.priority < 100:
                        sk.priority = 100
                elif kind_req == "aoe":
                    sk.is_support = False
                    sk.is_hold = False
                    sk.min_targets = max(2, int(sk.min_targets or 2))
                    if sk.priority < 10:
                        sk.priority = 10
                    sk.interval_s = 0.0
                else:
                    sk.is_support = False
                    sk.is_hold = True
                    sk.min_targets = 1
                    sk.priority = 0
                    sk.interval_s = 0.0
            limits = {"reach_x": (0.0, 400.0), "behind_x": (0.0, 400.0),
                      "reach_y_up": (0.0, 300.0), "reach_y_down": (0.0, 300.0),
                      "cast_lock_ms": (50.0, 3000.0), "jitter_ms": (0.0, 1000.0),
                      "tap_ms": (20.0, 300.0), "interval_s": (0.5, 3600.0)}
            for field_name, (lo, hi) in limits.items():
                if field_name in body:
                    v = body[field_name]
                    if not _finite(v):
                        raise ValueError(f"{field_name} must be finite")
                    val = float(v)
                    if val < lo or val > hi:
                        raise ValueError(f"{field_name} out of range")
                    if field_name in ("cast_lock_ms", "tap_ms"):
                        setattr(sk, field_name, int(val))
                    else:
                        setattr(sk, field_name, val)
            if "min_targets" in body:
                v = body["min_targets"]
                if not _finite(v) or not (1 <= int(v) <= 20):
                    raise ValueError("min_targets must be within 1..20")
                sk.min_targets = int(v)
            if "priority" in body:
                v = body["priority"]
                if not _finite(v) or not (-100 <= int(v) <= 1000):
                    raise ValueError("priority must be within -100..1000")
                sk.priority = int(v)
            if "key" in body:
                raw = body["key"]
                if not isinstance(raw, str) or not KEY_NAME_RE.match(raw.strip()):
                    raise ValueError("key must be 1..16 chars [A-Za-z0-9_]")
                sk.key = raw.strip().lower()
            if getattr(sk, "is_support", False):
                # new interval/key/params take effect immediately on the next tick
                try:
                    eng.combat._support_next = 0.0
                    eng.combat._support_next_by_name.clear()
                except Exception:  # noqa: BLE001
                    pass
            # persist to unified combat.skills list and legacy sections
            combat_cfg = (eng.cfg or {}).setdefault("combat", {})
            _sync_skill_list_config(eng)
            slist = combat_cfg.get("skills")
            if isinstance(slist, list) and idx < len(slist):
                slist[idx] = skill_to_config(sk)
            sec_name = "support" if getattr(sk, "is_support", False) else ("skill" if sk.is_hold else "aoe")
            sec = combat_cfg.get(sec_name)
            if not isinstance(sec, dict):
                sec = {}
                combat_cfg[sec_name] = sec
            sec.update({"name": sk.name, "key": sk.key, "cast_lock_ms": int(sk.cast_lock_ms),
                        "jitter_ms": float(sk.jitter_ms), "tap_ms": int(getattr(sk, "tap_ms", 50))})
            if getattr(sk, "is_support", False):
                sec["interval_s"] = float(sk.interval_s)
            else:
                sec.update({"reach_x": sk.reach_x, "behind_x": sk.behind_x,
                            "reach_y_up": sk.reach_y_up, "reach_y_down": sk.reach_y_down,
                            "min_targets": int(getattr(sk, "min_targets", 1) or 1)})
            eng.save_config()
            eng.log("技能更新: %s [%s] key=%s lock=%dms jitter=±%dms" %
                    (sk.name, getattr(sk, "kind", ""), sk.key, int(sk.cast_lock_ms), int(sk.jitter_ms)))
            return {"ok": True, "skill": _skill_dict(sk)}
        if action == "add_skill":
            kind = str(body.get("kind") or "single").strip().lower()
            if kind not in ("single", "aoe", "support"):
                raise ValueError("kind must be single/aoe/support")
            skills = getattr(eng.combat, "skills", None)
            if skills is None:
                raise ValueError("combat not ready")
            existing_names = {s.name for s in skills}
            prefix = {"single": "single", "aoe": "aoe", "support": "aux"}[kind]
            n = 1
            name = str(body.get("name") or "").strip() or f"{prefix}_{n}"
            while name in existing_names:
                n += 1
                name = f"{prefix}_{n}"
            default_key = "attack" if kind == "single" else ("skill_2" if kind == "aoe" else "skill_3")
            d = {"name": name, "key": str(body.get("key") or default_key), "kind": kind,
                 "cast_lock_ms": 380 if kind == "single" else (560 if kind == "aoe" else 300),
                 "priority": 0 if kind == "single" else (10 if kind == "aoe" else 100),
                 "jitter_ms": float(getattr(eng.combat, "random_ms", 0.0) or 0.0),
                 "tap_ms": 50}
            if kind == "support":
                d["interval_s"] = float(body.get("interval_s", 60.0) or 60.0)
                sk = AttackSkill(name=name, key=d["key"], kind="support", cast_lock_ms=300,
                                 min_targets=0, priority=100, is_support=True,
                                 interval_s=d["interval_s"], tap_ms=50,
                                 jitter_ms=d["jitter_ms"])
            elif kind == "aoe":
                sk = AttackSkill(name=name, key=d["key"], kind="aoe",
                                 reach_x=170, behind_x=60, reach_y_up=50, reach_y_down=90,
                                 cast_lock_ms=560, min_targets=2, priority=10, is_hold=False,
                                 tap_ms=50, jitter_ms=d["jitter_ms"])
            else:
                sk = AttackSkill(name=name, key=d["key"], kind="single",
                                 reach_x=95, behind_x=65, reach_y_up=40, reach_y_down=70,
                                 cast_lock_ms=380, min_targets=1, priority=0, is_hold=True,
                                 tap_ms=50, jitter_ms=d["jitter_ms"])
            skills.append(sk)
            combat_cfg = (eng.cfg or {}).setdefault("combat", {})
            combat_cfg["skills"] = [skill_to_config(s) for s in skills]
            try:
                eng.combat._support_next_by_name.clear()
            except Exception:  # noqa: BLE001
                pass
            eng.save_config()
            eng.log("已添加%s技能: %s key=%s" %
                    ({"single": "单体", "aoe": "群攻", "support": "辅助"}[kind], sk.name, sk.key))
            return {"ok": True, "index": len(skills) - 1, "skill": _skill_dict(sk),
                    "skills": [_skill_dict(s) for s in skills]}
        if action == "delete_skill":
            idx = body.get("index")
            if isinstance(idx, bool) or not isinstance(idx, int):
                raise ValueError("index must be int")
            skills = getattr(eng.combat, "skills", None) or []
            if idx < 0 or idx >= len(skills):
                raise ValueError("skill index out of range")
            victim = skills[idx]
            if not getattr(victim, "is_support", False):
                remain_attack = [s for i, s in enumerate(skills)
                                 if i != idx and not getattr(s, "is_support", False)]
                if not remain_attack:
                    raise ValueError("至少保留一个攻击技能")
            skills.pop(idx)
            combat_cfg = (eng.cfg or {}).setdefault("combat", {})
            combat_cfg["skills"] = [skill_to_config(s) for s in skills]
            try:
                eng.combat._support_next = 0.0
                eng.combat._support_next_by_name.clear()
            except Exception:  # noqa: BLE001
                pass
            if eng.actions is not None and hasattr(eng.actions, "release_all"):
                try:
                    eng.actions.release_all(bypass=True)
                except Exception:  # noqa: BLE001
                    pass
            eng.save_config()
            eng.log("已删除技能: %s" % victim.name)
            return {"ok": True, "skills": [_skill_dict(s) for s in skills]}
        if action == "set_recognize_range":
            combat_cfg = (eng.cfg or {}).setdefault("combat", {})
            out = {}
            for key_name in ("recognize_extra_x", "recognize_extra_y"):
                if key_name in body:
                    v = body[key_name]
                    if not _finite(v):
                        raise ValueError(f"{key_name} must be finite")
                    val = float(v)
                    if val < 0.0 or val > 2000.0:
                        raise ValueError(f"{key_name} must be within 0..2000")
                    combat_cfg[key_name] = val
                    out[key_name] = val
            if not out:
                raise ValueError("recognize_extra_x or recognize_extra_y required")
            ex = float(combat_cfg.get("recognize_extra_x", 100.0))
            ey = float(combat_cfg.get("recognize_extra_y", 100.0))
            eng.save_config()
            eng.log("识别范围扩展已更新: X=±%d Y=±%d" % (int(ex), int(ey)))
            return {"ok": True, "recognize_extra_x": ex, "recognize_extra_y": ey,
                    "vision_overlay": eng._vision_overlay_payload()}
        if action == "set_nav_params":
            phys_cfg = (eng.cfg or {}).setdefault("physics", {})
            out = {}
            if "speed_pct" in body:
                v = body["speed_pct"]
                if not _finite(v) or not (50 <= float(v) <= 200):
                    raise ValueError("speed_pct must be within 50..200")
                phys_cfg["character_speed_pct"] = float(v)
                out["speed_pct"] = float(v)
                # 同步运行中的小地图速度上限，确保改速度立即生效
                tracker = getattr(eng, "tracker", None)
                if tracker is not None and getattr(eng, "physics", None) is not None:
                    try:
                        new_speed = float(eng.physics.walk_speed_at(float(v)))
                        tracker.walk_speed = new_speed
                        if getattr(tracker, "kx", None) is not None:
                            tracker.kx.v_max = new_speed * 1.8
                    except Exception:  # noqa: BLE001
                        pass
            if "teleport_dist_x" in body:
                v = body["teleport_dist_x"]
                if not _finite(v) or not (40 <= float(v) <= 500):
                    raise ValueError("teleport_dist_x must be within 40..500")
                phys_cfg["teleport_dist_x"] = float(v)
                out["teleport_dist_x"] = float(v)
                # 同步物理配置对象与拓扑服务，避免界面回退到旧值/传送边仍按旧距离生成
                if getattr(eng, "physics", None) is not None:
                    try:
                        eng.physics.teleport_dist_x = float(v)
                    except Exception:  # noqa: BLE001
                        pass
                ts = getattr(eng, "topology_service", None)
                if ts is not None:
                    try:
                        ts.teleport_distance_px = float(v)
                    except Exception:  # noqa: BLE001
                        pass
                eng.cfg.setdefault("navigation", {})["teleport_distance_px"] = float(v)
            if "cliff_margin_px" in body:
                v = body["cliff_margin_px"]
                if not _finite(v) or not (0 <= float(v) <= 60):
                    raise ValueError("cliff_margin_px must be within 0..60")
                cm = float(v)
                eng.cfg.setdefault("navigation", {})["cliff_margin_px"] = cm
                eng.cfg.setdefault("combat", {}).setdefault("fsm_patrol", {})["cliff_margin"] = cm
                nav = getattr(eng, "navigator", None)
                if nav is not None:
                    try:
                        nav.set_cliff_margin(cm)
                    except Exception:  # noqa: BLE001
                        try:
                            nav.cfg.cliff_margin_px = cm
                        except Exception:  # noqa: BLE001
                            pass
                worker = getattr(eng, "_fsm_worker", None)
                if worker is not None and hasattr(worker, "update_cliff_margin"):
                    worker.update_cliff_margin(cm)
                out["cliff_margin_px"] = cm
            if not out:
                raise ValueError("speed_pct, teleport_dist_x or cliff_margin_px required")
            try:
                eng.save_config()
            except Exception:  # noqa: BLE001
                pass
            eng.log("导航参数更新: %s" % out)
            return {"ok": True, "params": out}
        if action == "set_input_mode":
            mode = body.get("mode")
            if not isinstance(mode, str) or not mode:
                raise ValueError("mode must be 'hid' or 'local_window'")
            return eng.set_input_mode(mode)
        if action == "bind_local_window":
            return eng.bind_local_window()
        if action == "set_calibration":
            auto_v = body.get("auto_enabled")
            rec_v = body.get("record_mode")
            if auto_v is not None and not isinstance(auto_v, bool):
                raise ValueError("auto_enabled must be bool")
            if rec_v is not None and not isinstance(rec_v, bool):
                raise ValueError("record_mode must be bool")
            if auto_v is None and rec_v is None:
                raise ValueError("auto_enabled or record_mode required")
            return eng.set_calibration(auto_enabled=auto_v, record_mode=rec_v)
        if action == "restore_topology_backup":
            return eng.restore_topology_backup()
        if action == "key_test":
            if eng.override_active or eng.human_paused:
                return {"ok": False, "code": "paused", "error": "override/human pause active"}
            if eng.actions is None:
                return {"ok": False, "code": "not_ready", "error": "actions not initialized"}
            name = body.get("key")
            keys = (eng.cfg or {}).get("keys") or {}
            if not isinstance(name, str) or name not in keys:
                raise ValueError("unknown key name")
            dur = body.get("duration_ms", 60)
            if not _finite(dur) or not (20 <= float(dur) <= 300):
                raise ValueError("duration_ms must be within 20..300")
            ok = bool(eng.actions.press(str(keys[name]), duration_s=float(dur) / 1000.0))
            eng.log("按键测试: %s -> %s" % (name, keys[name]))
            return {"ok": ok, "key": name, "hid_key": keys[name]}
        if action == "set_live":
            changed = {}
            pipe = eng.pipeline
            if "target_fps" in body:
                v = body["target_fps"]
                if not _finite(v) or not (5 <= float(v) <= 60):
                    raise ValueError("target_fps must be within 5..60")
                pipe.target_fps = float(v)
                changed["target_fps"] = pipe.target_fps
            if "use_cv" in body:
                v = body["use_cv"]
                if not isinstance(v, bool):
                    raise ValueError("use_cv must be bool")
                pipe.use_cv = v
                changed["use_cv"] = v
            if "use_yolo" in body:
                v = body["use_yolo"]
                if not isinstance(v, bool):
                    raise ValueError("use_yolo must be bool")
                pipe.detector = eng.detector if v else None
                changed["use_yolo"] = v
            if "recognition_method" in body:
                res = eng.set_recognition_method(str(body["recognition_method"] or ""))
                if not res.get("ok"):
                    raise ValueError(res.get("error") or "recognition method switch failed")
                changed["recognition_method"] = res["recognition"]["method"]
            if "show_labels" in body:
                v = body["show_labels"]
                if not isinstance(v, bool):
                    raise ValueError("show_labels must be bool")
                eng.cfg.setdefault("vision", {})["show_box_labels"] = v
                changed["show_labels"] = v
            if "facing_hysteresis" in body:
                v = body["facing_hysteresis"]
                if not _finite(v) or not (1 <= int(v) <= 10):
                    raise ValueError("facing_hysteresis must be within 1..10")
                eng.facing.hysteresis = int(v)
                changed["facing_hysteresis"] = int(v)
            if not changed:
                raise ValueError("no live parameter provided")
            return {"ok": True, "changed": changed}
        raise ValueError("unsupported action")


class _QuietThreadingHTTPServer(ThreadingHTTPServer):
    """Ignore noisy client-disconnect errors (page closed/polling aborted)."""

    def handle_error(self, request, client_address):
        exc = sys.exc_info()[1]
        if isinstance(exc, (ConnectionResetError, ConnectionAbortedError, BrokenPipeError)):
            return
        super().handle_error(request, client_address)


class BotWebServer:
    """Owns the ThreadingHTTPServer; loopback only; port=0 picks an ephemeral port."""

    def __init__(self, engine, host: str = "127.0.0.1", port: int = 8088):
        if host not in LOOPBACK_HOSTS:
            raise ValueError("loopback host required")
        self.engine = engine
        self.host = host
        self.port = int(port)
        self.httpd: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    def start(self) -> "BotWebServer":
        if self.httpd is not None:
            return self
        handler = type("BotHandler", (_Handler,), {"engine": self.engine})
        self.httpd = _QuietThreadingHTTPServer((self.host, self.port), handler)
        self.httpd.daemon_threads = True
        self.port = self.httpd.server_address[1]
        self._thread = threading.Thread(target=self.httpd.serve_forever,
                                        kwargs={"poll_interval": 0.1},
                                        name="BotWebServer", daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        if self.httpd is not None:
            try:
                self.httpd.shutdown()
                self.httpd.server_close()
            except Exception:  # noqa: BLE001
                pass
            self.httpd = None
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=1.5)
