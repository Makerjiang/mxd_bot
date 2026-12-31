"""Unified map loader for exported WZ/JSON map directories.

Expected JSON schema (per map file <maps_dir>/<mapId>.json):
  mapId, mapInfo{}, miniMap{width,height,centerX,centerY,magnification},
  footholds{id: {id, x1, y1, x2, y2, prev, next, piece, layerId, groupId}},
  ladderRopes[{id, x, y1, y2, isLadder}],
  portals[{index, portalName, toName, type, toMap, x, y}],
  mobs[{index, id, x, y, footholdId}]
Map display names are resolved from <map_base_dir>/<mapId>_<name>/ folders.
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(frozen=True)
class Foothold:
    id: int
    x1: float
    y1: float
    x2: float
    y2: float
    prev: int = 0
    next: int = 0
    layer_id: int = 0
    group_id: int = 0
    piece: int = 0

    @property
    def min_x(self) -> float:
        return min(self.x1, self.x2)

    @property
    def max_x(self) -> float:
        return max(self.x1, self.x2)

    @property
    def is_sloped(self) -> bool:
        return abs(self.y2 - self.y1) > 1e-6

    def y_at(self, x: float) -> float | None:
        lo, hi = self.min_x, self.max_x
        if x < lo or x > hi:
            return None
        if abs(self.x2 - self.x1) < 1e-6:
            return min(self.y1, self.y2)
        t = (x - self.x1) / (self.x2 - self.x1)
        return self.y1 + (self.y2 - self.y1) * t


@dataclass(frozen=True)
class Rope:
    id: int
    x: float
    y1: float
    y2: float
    is_ladder: bool = False

    @property
    def top_y(self) -> float:
        return min(self.y1, self.y2)

    @property
    def bottom_y(self) -> float:
        return max(self.y1, self.y2)


@dataclass(frozen=True)
class Portal:
    index: int
    name: str
    to_name: str
    type: int
    to_map: int
    x: float
    y: float


@dataclass(frozen=True)
class MobSpawn:
    index: int
    mob_id: int
    x: float
    y: float
    foothold_id: int = 0


@dataclass(frozen=True)
class MiniMapMeta:
    width: int
    height: int
    center_x: float
    center_y: float
    magnification: int


@dataclass
class MapData:
    map_id: int
    name: str = ""
    footholds: list[Foothold] = field(default_factory=list)
    ropes: list[Rope] = field(default_factory=list)
    portals: list[Portal] = field(default_factory=list)
    mobs: list[MobSpawn] = field(default_factory=list)
    minimap: MiniMapMeta | None = None
    is_town: bool = False
    map_mark: str = ""
    return_map: int | None = None
    canvas: np.ndarray | None = None

    def foothold_by_id(self, fid: int) -> Foothold | None:
        for f in self.footholds:
            if f.id == fid:
                return f
        return None

    def portal(self, name: str) -> Portal | None:
        for p in self.portals:
            if p.name == name:
                return p
        return None


def load_map_name_csv(csv_path: str | Path | None) -> dict[int, str]:
    """Load {map_id: name} from a two-column CSV (地图ID, 地图名)."""
    out: dict[int, str] = {}
    if not csv_path:
        return out
    p = Path(csv_path)
    if not p.is_file():
        return out
    import csv
    for enc in ("utf-8-sig", "gbk"):
        try:
            with open(p, "r", encoding=enc, newline="") as fh:
                rows = list(csv.reader(fh))
            break
        except (UnicodeDecodeError, OSError):
            rows = None
    if not rows:
        return out
    for row in rows:
        if len(row) < 2:
            continue
        mid_s, name = str(row[0]).strip(), str(row[1]).strip()
        if mid_s.isdigit() and name:
            out.setdefault(int(mid_s), name)
    return out


def _scan_map_names(map_base_dir: str | Path | None,
                    names_csv: str | Path | None = None) -> dict[int, str]:
    out = load_map_name_csv(names_csv)
    if not map_base_dir:
        return out
    base = Path(map_base_dir)
    if not base.is_dir():
        return out
    for d in base.iterdir():
        if not d.is_dir() or "_" not in d.name:
            continue
        head, _, tail = d.name.partition("_")
        if head.isdigit() and tail:
            out[int(head)] = tail
    return out


def _load_map_json(map_id: int, maps_dir: str | Path) -> dict[str, Any]:
    path = Path(maps_dir) / f"{int(map_id)}.json"
    with open(path, "r", encoding="utf-8-sig") as fh:
        return json.load(fh)


def decode_minimap_canvas(mm: dict[str, Any]) -> np.ndarray | None:
    """Decode miniMap.canvas (data:image/png;base64,... or raw base64) to opaque BGR ndarray."""
    raw = mm.get("canvas") if isinstance(mm, dict) else None
    if not raw or not isinstance(raw, str):
        return None
    try:
        import base64
        import cv2
        b64 = raw.split(",", 1)[1] if raw.startswith("data:") and "," in raw else raw
        arr = np.frombuffer(base64.b64decode(b64), dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_UNCHANGED)
        if img is None or img.size == 0:
            return None
        if img.ndim == 3 and img.shape[2] == 4:
            alpha = img[:, :, 3:4].astype(np.float32) / 255.0
            bgr = img[:, :, :3].astype(np.float32)
            bg = np.full_like(bgr, 30.0)
            img = (bgr * alpha + bg * (1.0 - alpha)).astype(np.uint8)
        elif img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        return img
    except Exception:  # noqa: BLE001
        return None


def parse_map_dict(data: dict[str, Any], name: str = "",
                   canvas: np.ndarray | None = None) -> MapData:
    map_id = int(data.get("mapId", 0))
    fhs = data.get("footholds") or {}
    if isinstance(fhs, dict):
        fh_iter = fhs.values()
    else:
        fh_iter = fhs
    footholds = [
        Foothold(
            id=int(f.get("id", 0)),
            x1=float(f.get("x1", 0)), y1=float(f.get("y1", 0)),
            x2=float(f.get("x2", 0)), y2=float(f.get("y2", 0)),
            prev=int(f.get("prev", 0)), next=int(f.get("next", 0)),
            layer_id=int(f.get("layerId", 0)), group_id=int(f.get("groupId", 0)),
            piece=int(f.get("piece", 0)),
        )
        for f in fh_iter
    ]
    ropes = sorted(
        (Rope(id=int(r.get("id", 0)), x=float(r.get("x", 0)),
              y1=float(r.get("y1", 0)), y2=float(r.get("y2", 0)),
              is_ladder=bool(r.get("isLadder", False)))
         for r in (data.get("ladderRopes") or [])),
        key=lambda r: (r.top_y, r.id),
    )
    portals = [
        Portal(index=int(p.get("index", 0)), name=str(p.get("portalName", "")),
               to_name=str(p.get("toName", "")), type=int(p.get("type", 0)),
               to_map=int(p.get("toMap", 0)), x=float(p.get("x", 0)), y=float(p.get("y", 0)))
        for p in (data.get("portals") or [])
    ]
    mobs = [
        MobSpawn(index=int(m.get("index", 0)), mob_id=int(m.get("id", 0)),
                 x=float(m.get("x", 0)), y=float(m.get("y", 0)),
                 foothold_id=int(m.get("footholdId", 0) or 0))
        for m in (data.get("mobs") or [])
    ]
    mm = data.get("miniMap") or data.get("minimap")
    minimap = None
    if mm:
        minimap = MiniMapMeta(
            width=int(mm.get("width", 0)), height=int(mm.get("height", 0)),
            center_x=float(mm.get("centerX", 0)), center_y=float(mm.get("centerY", 0)),
            magnification=int(mm.get("magnification", 0)),
        )
        if canvas is None:
            canvas = decode_minimap_canvas(mm)
    info = data.get("mapInfo") or {}
    return MapData(
        map_id=map_id, name=name or str(data.get("mapName") or info.get("mapName") or ""),
        footholds=footholds, ropes=ropes, portals=portals, mobs=mobs, minimap=minimap,
        is_town=bool(data.get("isTown", False)),
        map_mark=str(data.get("mapMark") or info.get("mapMark") or ""),
        return_map=data.get("returnMap"), canvas=canvas,
    )


def load_minimap_asset_canvas(map_id: int, minimap_dir: str | Path | None,
                              meta: MiniMapMeta | None = None) -> np.ndarray | None:
    """Load <minimap_dir>/Map*/<mapId>_0.png as opaque canvas aligned to native minimap size."""
    if not minimap_dir:
        return None
    base = Path(minimap_dir)
    if not base.is_dir():
        return None
    cands = list(base.glob(f"Map*/{int(map_id)}_0.png")) + list(base.glob(f"{int(map_id)}_*.png"))
    if not cands:
        return None
    try:
        import cv2
    except Exception:  # noqa: BLE001
        return None
    img = cv2.imread(str(cands[0]), cv2.IMREAD_UNCHANGED)
    if img is None or img.size == 0:
        return None
    if img.ndim == 3 and img.shape[2] == 4:
        ys, xs = np.where(img[:, :, 3] > 0)
        if len(xs) == 0:
            return None
        content = img[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
        alpha = content[:, :, 3:4].astype(np.float32) / 255.0
        bgr = content[:, :, :3].astype(np.float32)
        bg = np.full_like(bgr, 30.0)
        content = (bgr * alpha + bg * (1.0 - alpha)).astype(np.uint8)
    elif img.ndim == 2:
        content = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    else:
        content = img
    if meta is None or meta.magnification <= 0 or meta.width <= 0 or meta.height <= 0:
        return content
    scale = float(2 ** int(meta.magnification))
    nw = max(1, int(math.floor(float(meta.width) / scale + 0.5)))
    nh = max(1, int(math.floor(float(meta.height) / scale + 0.5)))
    ch, cw = content.shape[:2]
    if cw > nw or ch > nh:
        return content
    canvas = np.full((nh, nw, 3), 30, dtype=np.uint8)
    x0 = min(3, nw - cw)
    y0 = max(0, min(nh - ch, nh - 2 - ch))
    canvas[y0:y0 + ch, x0:x0 + cw] = content
    return canvas


def _try_load_canvas(map_id: int, map_base_dir: str | Path | None) -> np.ndarray | None:
    if not map_base_dir:
        return None
    base = Path(map_base_dir)
    if not base.is_dir():
        return None
    cands = [d for d in base.iterdir() if d.is_dir() and d.name.startswith(f"{int(map_id)}_")]
    try:
        import cv2
    except Exception:  # noqa: BLE001
        return None
    for d in cands:
        for fn in ("minimap_canvas.png", "minimap.png", "canvas.png"):
            p = d / fn
            if p.is_file():
                img = cv2.imread(str(p))
                if img is not None:
                    return img
    return None


def load_map(map_id: int, maps_dir: str | Path, map_base_dir: str | Path | None = None,
             name_overrides: dict[int, str] | None = None,
             minimap_dir: str | Path | None = None,
             names_csv: str | Path | None = None) -> MapData:
    data = _load_map_json(map_id, maps_dir)
    names = _scan_map_names(map_base_dir, names_csv)
    for k, v in (name_overrides or {}).items():
        try:
            names[int(k)] = str(v)
        except (TypeError, ValueError):
            continue
    name = names.get(int(map_id), "")
    md = parse_map_dict(data, name=name, canvas=None)
    if md.canvas is None:
        md.canvas = load_minimap_asset_canvas(map_id, minimap_dir, md.minimap)
    if md.canvas is None:
        md.canvas = _try_load_canvas(map_id, map_base_dir)
    if not md.name:
        md.name = name
    return md


def list_maps(maps_dir: str | Path, map_base_dir: str | Path | None = None,
              names_csv: str | Path | None = None) -> dict[int, str]:
    """Return {map_id: display_name} for every JSON map file under maps_dir."""
    names = _scan_map_names(map_base_dir, names_csv)
    out: dict[int, str] = {}
    d = Path(maps_dir)
    if not d.is_dir():
        return out
    for p in d.glob("*.json"):
        if p.stem.isdigit():
            out[int(p.stem)] = names.get(int(p.stem), "")
    for mid, nm in names.items():
        if nm and mid not in out and (d / f"{mid}.json").is_file():
            out[mid] = nm
    return out
