"""Studio Asset & Template Repository: templates, themes, LUTs, character packs, effects, and SFX."""

from dataclasses import asdict, dataclass, field
import json
import os
from typing import Any, Dict, List, Optional, Tuple

from config import REPO_DIR, REPO_PACKS_DIR, get_logger

_LOGGER = get_logger("assets.repo")


@dataclass(frozen=True)
class TemplateSpec:
  """Complete production template governing shot cadence, theme, transitions, and captions."""

  template_id: str
  name_ar: str
  name_en: str
  mode_keys: Tuple[str, ...] = ("course",)
  theme_id: str = "midnight_studio"
  default_shot_sequence: Tuple[str, ...] = ("wide_stage", "split_screen", "diagram_focus")
  transition_style: str = "smooth"
  card_style: str = "glass"
  caption_style: str = "standard"
  fps_hint: int = 30
  post_fx: Tuple[str, ...] = ("vignette",)

  def to_dict(self) -> Dict[str, Any]:
    return asdict(self)


@dataclass(frozen=True)
class ThemeSpec:
  """Visual theme specification including palette, 3D LUT path, and Post-FX strengths."""

  theme_id: str
  name_ar: str
  name_en: str
  bg_top: Tuple[int, int, int] = (11, 18, 36)
  bg_bot: Tuple[int, int, int] = (19, 32, 62)
  card_bg: Tuple[int, int, int] = (16, 27, 52)
  card_border: Tuple[int, int, int] = (35, 52, 86)
  accent: Tuple[int, int, int] = (56, 189, 248)
  accent_soft: Tuple[int, int, int] = (14, 48, 78)
  tip_bg: Tuple[int, int, int] = (12, 38, 60)
  tip_text: Tuple[int, int, int] = (186, 230, 253)
  card_style: str = "glass"  # "glass" | "solid" | "neon" | "cinema_bar"
  bg_theme: str = "studio"
  lut_file: str = ""
  vignette_strength: float = 0.22
  grain_strength: float = 0.0
  overlay_effect: str = ""

  def to_palette_dict(self) -> Dict[str, Tuple[int, int, int]]:
    return {
        "bg_top": self.bg_top,
        "bg_bot": self.bg_bot,
        "card_bg": self.card_bg,
        "card_border": self.card_border,
        "accent": self.accent,
        "accent_soft": self.accent_soft,
        "tip_bg": self.tip_bg,
        "tip_text": self.tip_text,
    }

  def to_dict(self) -> Dict[str, Any]:
    return asdict(self)


@dataclass(frozen=True)
class CharacterPackSpec:
  """Character pack binding visual backend, voice identity, consistency seed, and asset paths."""

  character_id: str
  name_ar: str
  name_en: str
  backend: str = "puppet_2d"  # "puppet_2d" | "prebaked_3d" | "talking_head" | "actor_rig"
  ar_voice: str = "ar-SA-HamedNeural"
  en_voice: str = "en-US-GuyNeural"
  style_seed: int = 101
  parts_dir: str = ""
  portrait_path: str = ""
  clips: Dict[str, str] = field(default_factory=dict)

  def to_dict(self) -> Dict[str, Any]:
    return asdict(self)


@dataclass(frozen=True)
class EffectSpec:
  """Reusable visual overlay, transition, LUT, or text preset."""

  effect_id: str
  kind: str  # "overlay" | "transition" | "text_preset" | "lut"
  name_ar: str
  name_en: str
  path: str = ""
  blend_mode: str = "screen"
  opacity: float = 0.35
  params: Dict[str, Any] = field(default_factory=dict)

  def to_dict(self) -> Dict[str, Any]:
    return asdict(self)


def _rgb_tuple(val: Any, fallback: Tuple[int, int, int]) -> Tuple[int, int, int]:
  if isinstance(val, (list, tuple)) and len(val) >= 3:
    return (int(val[0]), int(val[1]), int(val[2]))
  return fallback


class StudioRepository:
  """Unified registry of built-in and downloaded templates, themes, characters, effects, and audio."""

  def __init__(self, repo_dir: str = REPO_DIR, packs_dir: str = REPO_PACKS_DIR):
    self.repo_dir = repo_dir
    self.packs_dir = packs_dir

  def _search_roots(self, *subdirs: str) -> List[str]:
    roots = []
    for base in (self.repo_dir, self.packs_dir):
      p = os.path.join(base, *subdirs)
      if os.path.isdir(p):
        roots.append(p)
    return roots

  def list_templates(self, mode_key: Optional[str] = None) -> List[TemplateSpec]:
    items: Dict[str, TemplateSpec] = {}
    for root in self._search_roots("templates"):
      for fname in sorted(os.listdir(root)):
        if not fname.endswith(".json"):
          continue
        fp = os.path.join(root, fname)
        try:
          with open(fp, "r", encoding="utf-8") as fh:
            d = json.load(fh)
          tid = str(d.get("template_id") or os.path.splitext(fname)[0]).strip()
          spec = TemplateSpec(
              template_id=tid,
              name_ar=str(d.get("name_ar") or tid),
              name_en=str(d.get("name_en") or tid),
              mode_keys=tuple(d.get("mode_keys") or ("course",)),
              theme_id=str(d.get("theme_id") or "midnight_studio"),
              default_shot_sequence=tuple(d.get("default_shot_sequence") or ("wide_stage", "split_screen")),
              transition_style=str(d.get("transition_style") or "smooth"),
              card_style=str(d.get("card_style") or "glass"),
              caption_style=str(d.get("caption_style") or "standard"),
              fps_hint=int(d.get("fps_hint") or 30),
              post_fx=tuple(d.get("post_fx") or ("vignette",)),
          )
          items[tid] = spec
        except Exception as err:
          _LOGGER.warning("Failed to load template %s: %s", fp, err)

    out = list(items.values())
    if mode_key:
      filtered = [t for t in out if mode_key in t.mode_keys]
      return filtered or out
    return out

  def get_template(self, template_id: str, mode_key: str = "course") -> Optional[TemplateSpec]:
    all_t = {t.template_id: t for t in self.list_templates()}
    if template_id and template_id != "auto" and template_id in all_t:
      return all_t[template_id]
    by_mode = self.list_templates(mode_key=mode_key)
    return by_mode[0] if by_mode else (next(iter(all_t.values()), None))

  def list_themes(self) -> List[ThemeSpec]:
    items: Dict[str, ThemeSpec] = {}
    for root in self._search_roots("themes"):
      for entry in sorted(os.listdir(root)):
        full = os.path.join(root, entry)
        fp = os.path.join(full, "theme.json") if os.path.isdir(full) else (full if entry.endswith(".json") else "")
        if not fp or not os.path.isfile(fp):
          continue
        try:
          with open(fp, "r", encoding="utf-8") as fh:
            d = json.load(fh)
          th_id = str(d.get("theme_id") or os.path.splitext(entry)[0]).strip()
          lut_rel = str(d.get("lut_file") or "").strip()
          lut_abs = self.resolve_lut_path(lut_rel) if lut_rel else ""
          items[th_id] = ThemeSpec(
              theme_id=th_id,
              name_ar=str(d.get("name_ar") or th_id),
              name_en=str(d.get("name_en") or th_id),
              bg_top=_rgb_tuple(d.get("bg_top"), (11, 18, 36)),
              bg_bot=_rgb_tuple(d.get("bg_bot"), (19, 32, 62)),
              card_bg=_rgb_tuple(d.get("card_bg"), (16, 27, 52)),
              card_border=_rgb_tuple(d.get("card_border"), (35, 52, 86)),
              accent=_rgb_tuple(d.get("accent"), (56, 189, 248)),
              accent_soft=_rgb_tuple(d.get("accent_soft"), (14, 48, 78)),
              tip_bg=_rgb_tuple(d.get("tip_bg"), (12, 38, 60)),
              tip_text=_rgb_tuple(d.get("tip_text"), (186, 230, 253)),
              card_style=str(d.get("card_style") or "glass"),
              bg_theme=str(d.get("bg_theme") or "studio"),
              lut_file=lut_abs or lut_rel,
              vignette_strength=float(d.get("vignette_strength", 0.22)),
              grain_strength=float(d.get("grain_strength", 0.0)),
              overlay_effect=str(d.get("overlay_effect") or ""),
          )
        except Exception as err:
          _LOGGER.warning("Failed to load theme %s: %s", fp, err)
    return list(items.values())

  def get_theme(self, theme_id: str) -> Optional[ThemeSpec]:
    themes = {t.theme_id: t for t in self.list_themes()}
    if theme_id and theme_id != "auto" and theme_id in themes:
      return themes[theme_id]
    return themes.get("midnight_studio") or next(iter(themes.values()), None)

  def list_characters(self) -> List[CharacterPackSpec]:
    items: Dict[str, CharacterPackSpec] = {}
    for root in self._search_roots("characters"):
      for entry in sorted(os.listdir(root)):
        cdir = os.path.join(root, entry)
        cjson = os.path.join(cdir, "character.json")
        if not os.path.isdir(cdir) or not os.path.isfile(cjson):
          continue
        try:
          with open(cjson, "r", encoding="utf-8") as fh:
            d = json.load(fh)
          cid = str(d.get("character_id") or entry).strip().lower()
          parts_dir = os.path.join(cdir, "parts")
          portrait = str(d.get("portrait_file") or "")
          portrait_abs = os.path.join(cdir, portrait) if portrait and os.path.isfile(os.path.join(cdir, portrait)) else ""
          clips_raw = d.get("clips") or {}
          clips_abs = {
              k: os.path.join(cdir, v)
              for k, v in clips_raw.items()
              if isinstance(v, str) and os.path.isfile(os.path.join(cdir, v))
          }
          items[cid] = CharacterPackSpec(
              character_id=cid,
              name_ar=str(d.get("name_ar") or cid),
              name_en=str(d.get("name_en") or cid),
              backend=str(d.get("backend") or "puppet_2d"),
              ar_voice=str(d.get("ar_voice") or "ar-SA-HamedNeural"),
              en_voice=str(d.get("en_voice") or "en-US-GuyNeural"),
              style_seed=int(d.get("style_seed") or 101),
              parts_dir=parts_dir if os.path.isdir(parts_dir) else "",
              portrait_path=portrait_abs,
              clips=clips_abs,
          )
        except Exception as err:
          _LOGGER.warning("Failed to load character pack %s: %s", cjson, err)
    return list(items.values())

  def get_character_pack(self, character_id: str) -> Optional[CharacterPackSpec]:
    key = str(character_id or "").strip().lower()
    for ch in self.list_characters():
      if ch.character_id == key:
        return ch
    return None

  def resolve_lut_path(self, lut_name_or_path: str) -> str:
    if not lut_name_or_path:
      return ""
    if os.path.isabs(lut_name_or_path) and os.path.isfile(lut_name_or_path):
      return lut_name_or_path
    for root in self._search_roots("luts"):
      cand = os.path.join(root, lut_name_or_path)
      if os.path.isfile(cand):
        return cand
    return ""

  def resolve_sfx_path(self, cue_name: str) -> str:
    name = str(cue_name or "").strip().lower()
    if not name:
      return ""
    for root in self._search_roots("audio_packs", "sfx"):
      for ext in (".wav", ".mp3", ".ogg"):
        cand = os.path.join(root, f"{name}{ext}")
        if os.path.isfile(cand):
          return cand
      # Prefix match (e.g., whoosh_01.wav)
      for fname in sorted(os.listdir(root)):
        if fname.lower().startswith(name) and fname.lower().endswith((".wav", ".mp3", ".ogg")):
          return os.path.join(root, fname)

    # Search extracted Kenney, Openverse, and custom audio packs recursively
    fallback_match = ""
    local_packs_dir = os.path.join(self.repo_dir, "local_packs")
    for subdir in ("kenney", "openverse", "audio"):
      for base_p in (self.packs_dir, local_packs_dir):
        pack_root = os.path.join(base_p, subdir)
        if not os.path.isdir(pack_root):
          continue
        for root, _, files in os.walk(pack_root):
          for fname in sorted(files):
            low = fname.lower()
            if not low.endswith((".wav", ".mp3", ".ogg")):
              continue
            stem = os.path.splitext(low)[0]
            if stem == name:
              return os.path.join(root, fname)
            if not fallback_match and (stem.startswith(name) or name in stem):
              fallback_match = os.path.join(root, fname)
    return fallback_match

  def list_bgm_tracks(self, mood: str = "calm") -> List[str]:
    tracks: List[str] = []
    seen = set()
    for root in self._search_roots("audio_packs", "bgm", mood):
      for fname in sorted(os.listdir(root)):
        if fname.lower().endswith((".wav", ".mp3", ".ogg", ".m4a")):
          fp = os.path.join(root, fname)
          if fp not in seen and os.path.getsize(fp) > 1000:
            seen.add(fp)
            tracks.append(fp)
    ov_dir = os.path.join(self.packs_dir, "openverse")
    if os.path.isdir(ov_dir):
      for root, _, files in os.walk(ov_dir):
        for fname in sorted(files):
          if fname.lower().endswith((".wav", ".mp3", ".ogg", ".m4a")):
            fp = os.path.join(root, fname)
            if fp not in seen and os.path.getsize(fp) > 1000:
              seen.add(fp)
              tracks.append(fp)
    return tracks

  def list_effects(self, kind: Optional[str] = None) -> List[EffectSpec]:
    out: List[EffectSpec] = []
    for sub in ("overlays", "transitions", "text_presets"):
      for root in self._search_roots("effects", sub):
        for fname in sorted(os.listdir(root)):
          fp = os.path.join(root, fname)
          if not os.path.isfile(fp):
            continue
          eid = os.path.splitext(fname)[0]
          ekind = "overlay" if sub == "overlays" else ("transition" if sub == "transitions" else "text_preset")
          if kind and ekind != kind:
            continue
          out.append(EffectSpec(effect_id=eid, kind=ekind, name_ar=eid, name_en=eid, path=fp))
    for root in self._search_roots("luts"):
      for fname in sorted(os.listdir(root)):
        if fname.endswith(".cube") and (kind is None or kind == "lut"):
          eid = os.path.splitext(fname)[0]
          out.append(EffectSpec(effect_id=eid, kind="lut", name_ar=eid, name_en=eid, path=os.path.join(root, fname)))
    return out
