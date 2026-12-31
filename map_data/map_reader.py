"""Map title ROI cropping, OCR text normalization, fuzzy JSON matching and canvas disambiguation."""
from __future__ import annotations

import difflib
import json
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np

from map_data.map_loader import list_maps

_CJK_RE = r"\u3400-\u9fff"
_TRAILING_ROMAN_RE = re.compile(r"([" + _CJK_RE + r"\)]?)([IVX]{1,4}|[lL|])(?=$)")


@dataclass
class MapMatch:
    map_id: int
    name: str
    score: float
    raw_title: str = ""
    method: str = "ocr"


def _roman_tokens(cfg: dict[str, Any] | None) -> tuple[dict[str, int], set[str]]:
    roman = {"I": 1, "II": 2, "III": 3, "IV": 4, "V": 5, "VI": 6, "VII": 7,
             "VIII": 8, "IX": 9, "X": 10}
    one_chars = {"l", "L", "|"}
    if cfg:
        for k, v in (cfg.get("roman") or {}).items():
            try:
                roman[str(k).upper()] = int(v)
            except (TypeError, ValueError):
                pass
        for k, v in (cfg.get("lookalikes") or {}).items():
            if str(v) == "1" and not str(k).upper().startswith(("I", "V", "X")):
                one_chars.add(str(k))
    return roman, one_chars


def _normalize_core(text: str, alias_cfg: dict[str, Any] | None = None) -> str:
    if text is None:
        return ""
    s = unicodedata.normalize("NFKC", str(text))
    s = s.replace("\u3000", " ").strip()
    s = re.sub(r"\s+", "", s)
    for suf in ((alias_cfg or {}).get("strip_suffixes") or []):
        suf = str(suf).strip()
        if suf and s.endswith(suf):
            s = s[: -len(suf)]
    roman, one_chars = _roman_tokens(alias_cfg)
    # trailing roman / lookalike numeral: I / II / III / IV / l / |
    m = re.search(r"(IIII|III|II|IV|VI|VII|VIII|IX|V|X|I|l|L|\|)$", s)
    if m:
        token = m.group(0)
        head = s[: m.start()]
        numeral: str | None = None
        if token in roman:
            numeral = str(roman[token])
        elif token in one_chars:
            numeral = "1"
        if numeral is not None and head:
            # only convert when trailing looks like a level suffix (avoid eating latin words)
            if _has_cjk(head) or re.search(r"[0-9)\]]$", head):
                s = head + numeral
    return s


def normalize_title(text: str, alias_cfg: dict[str, Any] | None = None) -> str:
    """Normalize OCR/JSON map titles: NFKC, strip spaces/suffixes, Roman numeral -> digits."""
    core = _normalize_core(text, alias_cfg)
    aliases = (alias_cfg or {}).get("aliases") or {}
    for k, v in aliases.items():
        if _normalize_core(str(k), alias_cfg) == core:
            return _normalize_core(str(v), alias_cfg)
    return core


def normalize_plain(text: str) -> str:
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", str(text or "")).strip())


def _has_cjk(s: str) -> bool:
    return any("\u3400" <= ch <= "\u9fff" for ch in s)


def similarity(a: str, b: str) -> float:
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0
    return difflib.SequenceMatcher(None, a, b).ratio()


def clamp_title_roi(frame_shape: tuple[int, ...], roi_norm: tuple[float, float, float, float]) -> tuple[int, int, int, int]:
    """Clamp a normalized (x1,y1,x2,y2) ROI strictly into the frame so bright skies never bloat crops."""
    h, w = int(frame_shape[0]), int(frame_shape[1])
    x1f, y1f, x2f, y2f = [float(v) for v in roi_norm]
    if max(x1f, y1f, x2f, y2f) > 1.0:
        # pixel rect
        x1, y1, x2, y2 = int(x1f), int(y1f), int(x2f), int(y2f)
    else:
        x1, y1 = int(x1f * w), int(y1f * h)
        x2, y2 = int(x2f * w), int(y2f * h)
    x1 = max(0, min(w - 2, x1))
    y1 = max(0, min(h - 2, y1))
    x2 = max(x1 + 1, min(w, x2))
    y2 = max(y1 + 1, min(h, y2))
    return x1, y1, x2, y2


def _load_alias_cfg(path: str | Path | None) -> dict[str, Any]:
    if not path:
        return {}
    p = Path(path)
    if not p.is_file():
        return {}
    try:
        with open(p, "r", encoding="utf-8-sig") as fh:
            return json.load(fh)
    except Exception:  # noqa: BLE001
        return {}


class MapReader:
    def __init__(self, maps_dir: str | Path, map_base_dir: str | Path | None = None,
                 aliases_path: str | Path | None = None, threshold: float = 0.58,
                 name_overrides: dict | None = None,
                 names_csv: str | Path | None = None):
        self.maps_dir = str(maps_dir)
        self.map_base_dir = str(map_base_dir) if map_base_dir else None
        self.names_csv = str(names_csv) if names_csv else None
        self.alias_cfg = _load_alias_cfg(aliases_path)
        self.threshold = float(threshold)
        self.name_overrides: dict[int, str] = {}
        for k, v in (name_overrides or {}).items():
            try:
                self.name_overrides[int(k)] = str(v)
            except (TypeError, ValueError):
                continue
        self._names: dict[int, str] = {}
        self._norm_names: dict[int, str] = {}
        self.refresh()

    def refresh(self) -> None:
        self._names = list_maps(self.maps_dir, self.map_base_dir, self.names_csv)
        if self.name_overrides:
            self._names.update(self.name_overrides)
        self._norm_names = {mid: normalize_title(nm, self.alias_cfg)
                            for mid, nm in self._names.items() if nm}

    def map_name(self, map_id: int) -> str:
        return self._names.get(int(map_id), "")

    def match_text(self, text: str, top_k: int = 5) -> list[MapMatch]:
        norm = normalize_title(text, self.alias_cfg)
        if not norm:
            return []
        scored: list[MapMatch] = []
        for mid, nn in self._norm_names.items():
            sc = similarity(norm, nn)
            if sc >= self.threshold:
                scored.append(MapMatch(mid, self._names.get(mid, nn), sc, raw_title=str(text)))
        scored.sort(key=lambda m: (-m.score, m.map_id))
        return scored[:top_k]

    def read_title(self, frame: np.ndarray, ocr_fn: Callable[[np.ndarray], Any] | None = None,
                   roi_norm: tuple[float, float, float, float] = (0.0, 0.0, 0.35, 0.06)) -> str:
        if frame is None or frame.size == 0:
            return ""
        x1, y1, x2, y2 = clamp_title_roi(frame.shape, roi_norm)
        crop = frame[y1:y2, x1:x2]
        if ocr_fn is None or crop.size == 0:
            return ""
        try:
            out = ocr_fn(crop)
        except Exception:  # noqa: BLE001
            return ""
        if out is None:
            return ""
        if isinstance(out, str):
            return out.strip()
        # list of OcrItem / dict / tuple(text, score)
        best_text, best_score = "", -1.0
        for item in out:
            if isinstance(item, str):
                t, sc = item, 1.0
            elif isinstance(item, dict):
                t, sc = str(item.get("text", "")), float(item.get("score", 0.0))
            elif hasattr(item, "text"):
                t, sc = str(item.text), float(getattr(item, "score", 1.0))
            else:
                try:
                    t, sc = str(item[0]), float(item[1])
                except Exception:  # noqa: BLE001
                    continue
            if t and sc >= best_score:
                best_text, best_score = t, sc
        return best_text.strip()

    def identify(self, frame: np.ndarray, ocr_fn: Callable[[np.ndarray], Any] | None = None,
                 roi_norm: tuple[float, float, float, float] = (0.0, 0.0, 0.35, 0.06),
                 canvas_scorer: Callable[[int], float | None] | None = None,
                 canvas_margin: float = 0.08) -> MapMatch | None:
        title = self.read_title(frame, ocr_fn, roi_norm)
        return self.identify_text(title, canvas_scorer=canvas_scorer, canvas_margin=canvas_margin)

    def identify_text(self, title: str, canvas_scorer: Callable[[int], float | None] | None = None,
                      canvas_margin: float = 0.08) -> MapMatch | None:
        cands = self.match_text(title)
        if not cands:
            return None
        best = cands[0]
        close = [c for c in cands if best.score - c.score <= canvas_margin]
        if len(close) > 1 and canvas_scorer is not None:
            best_canvas, best_cv = None, None
            for c in close:
                try:
                    cv = canvas_scorer(c.map_id)
                except Exception:  # noqa: BLE001
                    cv = None
                if cv is not None and (best_cv is None or cv > best_cv):
                    best_canvas, best_cv = c, cv
            if best_canvas is not None:
                best_canvas.method = "ocr+canvas"
                return best_canvas
        return best
