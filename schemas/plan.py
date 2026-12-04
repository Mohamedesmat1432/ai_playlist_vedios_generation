"""Strict Pydantic v2 schemas and format profiles (with stdlib fallback)."""

from typing import Any, Dict, List, Literal, Optional, Tuple

try:
  from pydantic import BaseModel, ConfigDict, Field, field_validator
  HAS_PYDANTIC = True
except ImportError:
  HAS_PYDANTIC = False
  BaseModel = object  # type: ignore


LayoutType = Literal["cards", "steps", "comparison", "dialogue", "cinema"]
CharacterType = Literal["auto", "teacher", "robot", "student", "hero", "presenter_f", "none"]
MoodType = Literal["explaining", "happy", "thinking", "excited", "pointing"]
CameraMotionType = Literal["auto", "zoom_in", "zoom_out", "pan_lr", "punch_in", "snap_zoom", "static"]
BgmMoodType = Literal["calm", "upbeat", "cinematic", "none"]
ShotType = Literal[
    "auto",
    "wide_stage",
    "close_up_speaker",
    "broll_fullscreen",
    "split_screen",
    "diagram_focus",
    "reels_kinetic",
]

CONTENT_MODES: Dict[str, Dict[str, Any]] = {
    "كورس احترافي (Course)": {
        "key": "course",
        "default_aspect": (1280, 720),
        "badge_ar": "كورس تدريبي",
        "badge_en": "Course",
        "tip_ar": "نصيحة ذهبية: ",
        "tip_en": "Pro Tip: ",
        "bgm_mood": "calm",
        "default_layout": "cards",
        "default_camera": "zoom_in",
    },
    "محتوى تعليمي مشوّق (Educational)": {
        "key": "educational",
        "default_aspect": (1280, 720),
        "badge_ar": "محتوى تعليمي",
        "badge_en": "Educational",
        "tip_ar": "خلاصة ذكية: ",
        "tip_en": "Key Insight: ",
        "bgm_mood": "calm",
        "default_layout": "cards",
        "default_camera": "zoom_in",
    },
    "قصة / كرتون (Cartoon Story)": {
        "key": "cartoon",
        "default_aspect": (1280, 720),
        "badge_ar": "قصة كرتونية",
        "badge_en": "Story Scene",
        "tip_ar": "عبرة المشهد: ",
        "tip_en": "Story Moral: ",
        "bgm_mood": "upbeat",
        "default_layout": "dialogue",
        "default_camera": "zoom_in",
    },
    "فيلم قصصي / وثائقي سينمائي (Cinema Film)": {
        "key": "cinema",
        "default_aspect": (1280, 720),
        "badge_ar": "مشهد سينمائي",
        "badge_en": "Scene",
        "tip_ar": "اقتباس المشهد: ",
        "tip_en": "Narrative Note: ",
        "bgm_mood": "cinematic",
        "default_layout": "cinema",
        "default_camera": "pan_lr",
    },
    "نصائح وإرشادات (Tips & Hacks)": {
        "key": "tips",
        "default_aspect": (1280, 720),
        "badge_ar": "نصائح عملية",
        "badge_en": "Action Tip",
        "tip_ar": "سر التميّز: ",
        "tip_en": "Quick Win: ",
        "bgm_mood": "upbeat",
        "default_layout": "steps",
        "default_camera": "zoom_in",
    },
    "فيديوهات قصيرة (Shorts / Reels 9:16)": {
        "key": "shorts",
        "default_aspect": (720, 1280),
        "badge_ar": "فيديو قصير",
        "badge_en": "Short",
        "tip_ar": "الخلاصة السريعة: ",
        "tip_en": "Takeaway: ",
        "bgm_mood": "upbeat",
        "default_layout": "cards",
        "default_camera": "zoom_in",
    },
}

ASPECT_OPTIONS: Dict[str, Optional[Tuple[int, int]]] = {
    "تلقائي حسب النمط": None,
    "أفقي يوتيوب / سينما (16:9 - 1280x720)": (1280, 720),
    "أفقي Full HD (16:9 - 1920x1080)": (1920, 1080),
    "عمودي شورتس/ريلز (9:16 - 720x1280)": (720, 1280),
    "عمودي ريلز Full HD (9:16 - 1080x1920)": (1080, 1920),
}

VIDEO_QUALITY_PRESETS: Dict[str, Dict[str, Any]] = {
    "متوازن (جودة عالية + سرعة ممتازة)": {"fps": 24, "preset": "veryfast", "crf": 18, "tune": None},
    "أقصى سرعة (Ultra Fast)": {"fps": 12, "preset": "ultrafast", "crf": 22, "tune": None},
    "سوشيال ريلز / تيك توك (30fps سريع)": {"fps": 30, "preset": "veryfast", "crf": 19, "tune": None},
    "سوشيال فائق النعومة (60fps Motion)": {"fps": 60, "preset": "ultrafast", "crf": 20, "tune": None},
    "أقصى جودة + حركة ناعمة (Studio 24fps)": {"fps": 24, "preset": "faster", "crf": 18, "tune": None},
    "سينمائي / ريلز فائق النعومة (30fps Film)": {"fps": 30, "preset": "faster", "crf": 17, "tune": "film"},
    "كرتون فائق الوضوح (30fps Animation)": {"fps": 30, "preset": "faster", "crf": 17, "tune": "animation"},
}

CONTENT_MODE_BY_KEY: Dict[str, str] = {
    cfg["key"]: label for label, cfg in CONTENT_MODES.items()
}


def resolve_content_mode(mode_or_key: str) -> Tuple[str, Dict[str, Any]]:
  """Resolve either a localized UI content_mode label or canonical key ('course', etc.)."""
  raw = str(mode_or_key or "").strip()
  if raw in CONTENT_MODES:
    return raw, CONTENT_MODES[raw]
  lowered = raw.lower()
  if lowered in CONTENT_MODE_BY_KEY:
    lbl = CONTENT_MODE_BY_KEY[lowered]
    return lbl, CONTENT_MODES[lbl]
  default_lbl = "كورس احترافي (Course)"
  return default_lbl, CONTENT_MODES[default_lbl]

_VALID_LAYOUTS = {"cards", "steps", "comparison", "dialogue", "cinema"}
_VALID_CHARS = {"auto", "teacher", "robot", "student", "hero", "presenter_f", "none"}
_VALID_MOODS = {"explaining", "happy", "thinking", "excited", "pointing"}
_VALID_CAMERAS = {"auto", "zoom_in", "zoom_out", "pan_lr", "punch_in", "snap_zoom", "static"}
_VALID_BGMS = {"calm", "upbeat", "cinematic", "none"}
_VALID_MEDIA_TYPES = {"video", "image", "audio"}
_VALID_AUDIO_MODES = {"mute", "mix", "replace"}
_VALID_FIT_MODES = {"cover", "contain", "blur_pad"}
_VALID_DIAGRAM_TYPES = {"flowchart", "timeline", "bar_chart", "code_block"}
_VALID_SHOT_TYPES = {
    "auto",
    "wide_stage",
    "close_up_speaker",
    "broll_fullscreen",
    "split_screen",
    "diagram_focus",
    "reels_kinetic",
}


def _clean_diagram_spec(raw: Any) -> Optional[Dict[str, Any]]:
  if not isinstance(raw, dict):
    return None
  d_type = str(raw.get("diagram_type") or "").strip().lower()
  if d_type not in _VALID_DIAGRAM_TYPES:
    return None
  raw_items = raw.get("items") or []
  items: List[Dict[str, Any]] = []
  if isinstance(raw_items, list):
    for it in raw_items[:8]:
      if isinstance(it, dict):
        lbl = str(it.get("label") or "").strip()
        if not lbl:
          continue
        entry: Dict[str, Any] = {"label": lbl}
        if "value" in it and it["value"] is not None:
          try:
            entry["value"] = float(it["value"])
          except (TypeError, ValueError):
            pass
        if it.get("sub"):
          entry["sub"] = str(it["sub"]).strip()
        items.append(entry)
      elif isinstance(it, str) and it.strip():
        items.append({"label": it.strip()})
  code = str(raw.get("code") or "").strip()
  if d_type != "code_block" and not items:
    return None
  if d_type == "code_block" and not code and not items:
    return None
  return {
      "diagram_type": d_type,
      "title": str(raw.get("title") or "").strip(),
      "items": items,
      "code": code,
      "language": str(raw.get("language") or "python").strip(),
  }


def _clean_dialogue_turns(raw: Any) -> List[Dict[str, Any]]:
  if not isinstance(raw, list):
    return []
  turns: List[Dict[str, Any]] = []
  for item in raw[:8]:
    if not isinstance(item, dict):
      continue
    txt = str(item.get("text") or "").strip()
    if not txt:
      continue
    sp = str(item.get("speaker") or "teacher").strip().lower()
    if sp not in {"teacher", "robot", "student", "hero", "presenter_f"}:
      sp = "teacher"
    md = str(item.get("mood") or "explaining").strip().lower()
    if md not in _VALID_MOODS:
      md = "explaining"
    turns.append({
        "speaker": sp,
        "text": txt,
        "mood": md,
        "voice_override": str(item.get("voice_override") or "").strip() or None,
    })
  return turns


def _clean_story_bible(raw: Any) -> Optional[Dict[str, Any]]:
  if not isinstance(raw, dict):
    return None
  return {
      "theme": str(raw.get("theme") or "").strip(),
      "cast": dict(raw.get("cast") or {}),
      "story_arc_summary": str(raw.get("story_arc_summary") or "").strip(),
      "episode_summaries": [str(s).strip() for s in (raw.get("episode_summaries") or []) if str(s).strip()],
  }


def _clean_media_ref(raw: Any) -> Optional[Dict[str, Any]]:
  if not isinstance(raw, dict):
    return None
  src_path = str(raw.get("source_path") or "").strip()
  if not src_path:
    return None
  m_type = str(raw.get("media_type") or "video").strip().lower()
  if m_type not in _VALID_MEDIA_TYPES:
    m_type = "video"
  a_mode = str(raw.get("audio_mode") or "replace").strip().lower()
  if a_mode not in _VALID_AUDIO_MODES:
    a_mode = "replace"
  f_mode = str(raw.get("fit_mode") or "blur_pad").strip().lower()
  if f_mode not in _VALID_FIT_MODES:
    f_mode = "blur_pad"
  try:
    t_start = max(0.0, float(raw.get("trim_start") or 0.0))
  except (TypeError, ValueError):
    t_start = 0.0
  t_end_raw = raw.get("trim_end")
  t_end: Optional[float] = None
  if t_end_raw is not None and t_end_raw != "":
    try:
      val = float(t_end_raw)
      if val > t_start:
        t_end = val
    except (TypeError, ValueError):
      t_end = None
  return {
      "source_path": src_path,
      "media_type": m_type,
      "trim_start": t_start,
      "trim_end": t_end,
      "audio_mode": a_mode,
      "fit_mode": f_mode,
  }


def _clean_slide_dict(raw: Any, default_layout: str = "cards") -> Dict[str, Any]:
  d = dict(raw) if isinstance(raw, dict) else {}
  bullets_raw = d.get("bullet_points") or []
  if isinstance(bullets_raw, str):
    bullets_raw = [bullets_raw]
  bullets = [str(b).strip() for b in bullets_raw if str(b).strip()][:5]
  title = str(d.get("slide_title") or "Untitled Scene").strip()
  narration = str(d.get("narration") or " ".join(bullets) or title).strip()
  layout = str(d.get("layout") or default_layout).strip().lower()
  if layout not in _VALID_LAYOUTS:
    layout = default_layout if default_layout in _VALID_LAYOUTS else "cards"
  char = str(d.get("character") or "auto").strip().lower()
  if char not in _VALID_CHARS:
    char = "auto"
  mood = str(d.get("mood") or "explaining").strip().lower()
  if mood not in _VALID_MOODS:
    mood = "explaining"
  cam = str(d.get("camera_motion") or "auto").strip().lower()
  if cam not in _VALID_CAMERAS:
    cam = "auto"
  shot = str(d.get("shot_type") or "auto").strip().lower()
  if shot not in _VALID_SHOT_TYPES:
    shot = "auto"
  post_fx_raw = d.get("post_fx") or []
  if isinstance(post_fx_raw, str):
    post_fx_raw = [post_fx_raw]
  post_fx = [str(fx).strip().lower() for fx in post_fx_raw if str(fx).strip()][:8]
  sfx_raw = d.get("sfx_cues") or []
  if isinstance(sfx_raw, str):
    sfx_raw = [sfx_raw]
  sfx_cues = [str(sx).strip().lower() for sx in sfx_raw if str(sx).strip()][:8]
  return {
      "slide_title": title,
      "bullet_points": bullets or [title],
      "pro_tip": str(d.get("pro_tip") or "").strip(),
      "floating_badge": str(d.get("floating_badge") or d.get("badge_text") or "").strip(),
      "narration": narration,
      "visual_query": str(d.get("visual_query") or "").strip(),
      "broll_query": str(d.get("broll_query") or "").strip(),
      "layout": layout,
      "character": char,
      "mood": mood,
      "camera_motion": cam,
      "shot_type": shot,
      "transition_in": str(d.get("transition_in") or "auto").strip().lower(),
      "post_fx": post_fx,
      "sfx_cues": sfx_cues,
      "manim_formula": str(d.get("manim_formula") or "").strip(),
      "media_source": _clean_media_ref(d.get("media_source")),
      "diagram": _clean_diagram_spec(d.get("diagram")),
      "background_theme": str(d.get("background_theme") or "auto").strip().lower(),
      "dialogue_turns": _clean_dialogue_turns(d.get("dialogue_turns")),
  }


if HAS_PYDANTIC:

  class DialogueTurn(BaseModel):
    model_config = ConfigDict(extra="allow")

    speaker: str = "teacher"
    text: str = ""
    mood: MoodType = "explaining"
    voice_override: Optional[str] = None

  class StoryBible(BaseModel):
    model_config = ConfigDict(extra="allow")

    theme: str = ""
    cast: Dict[str, str] = Field(default_factory=dict)
    story_arc_summary: str = ""
    episode_summaries: List[str] = Field(default_factory=list)

  class DiagramSpec(BaseModel):
    model_config = ConfigDict(extra="allow")

    diagram_type: Literal["flowchart", "timeline", "bar_chart", "code_block"]
    title: str = ""
    items: List[Dict[str, Any]] = Field(default_factory=list)
    code: str = ""
    language: str = "python"

  class MediaAssetRef(BaseModel):
    model_config = ConfigDict(extra="allow")

    source_path: str
    media_type: Literal["video", "image", "audio"] = "video"
    trim_start: float = 0.0
    trim_end: Optional[float] = None
    audio_mode: Literal["mute", "mix", "replace"] = "replace"
    fit_mode: Literal["cover", "contain", "blur_pad"] = "blur_pad"

  class SlideSchema(BaseModel):
    model_config = ConfigDict(extra="allow")

    slide_title: str = "Untitled Scene"
    bullet_points: List[str] = Field(default_factory=list)
    pro_tip: str = ""
    floating_badge: str = ""
    narration: str = ""
    visual_query: str = ""
    broll_query: str = ""
    layout: LayoutType = "cards"
    character: CharacterType = "auto"
    mood: MoodType = "explaining"
    camera_motion: CameraMotionType = "auto"
    shot_type: ShotType = "auto"
    transition_in: str = "auto"
    post_fx: List[str] = Field(default_factory=list)
    sfx_cues: List[str] = Field(default_factory=list)
    manim_formula: str = ""
    media_source: Optional[MediaAssetRef] = None
    diagram: Optional[DiagramSpec] = None
    background_theme: str = "auto"
    dialogue_turns: List[DialogueTurn] = Field(default_factory=list)

    @field_validator("layout", mode="before")
    @classmethod
    def _norm_layout(cls, v: Any) -> str:
      val = str(v or "cards").strip().lower()
      return val if val in _VALID_LAYOUTS else "cards"

    @field_validator("character", mode="before")
    @classmethod
    def _norm_char(cls, v: Any) -> str:
      val = str(v or "auto").strip().lower()
      return val if val in _VALID_CHARS else "auto"

    @field_validator("mood", mode="before")
    @classmethod
    def _norm_mood(cls, v: Any) -> str:
      val = str(v or "explaining").strip().lower()
      return val if val in _VALID_MOODS else "explaining"

    @field_validator("camera_motion", mode="before")
    @classmethod
    def _norm_cam(cls, v: Any) -> str:
      val = str(v or "auto").strip().lower()
      return val if val in _VALID_CAMERAS else "auto"

    @field_validator("shot_type", mode="before")
    @classmethod
    def _norm_shot(cls, v: Any) -> str:
      val = str(v or "auto").strip().lower()
      return val if val in _VALID_SHOT_TYPES else "auto"

  class EpisodeSchema(BaseModel):
    model_config = ConfigDict(extra="allow")

    lesson_number: int = 1
    title: str = "Untitled Video"
    estimated_duration_seconds: int = 90
    actual_duration_seconds: Optional[int] = None
    bgm_mood: BgmMoodType = "calm"
    slides: List[SlideSchema] = Field(default_factory=list)

    @field_validator("bgm_mood", mode="before")
    @classmethod
    def _norm_bgm(cls, v: Any) -> str:
      val = str(v or "calm").strip().lower()
      return val if val in _VALID_BGMS else "calm"

  class PlaylistPlanSchema(BaseModel):
    model_config = ConfigDict(extra="allow")

    schema_version: int = 2
    playlist_title: str = "AI Playlist"
    content_mode: str = "كورس احترافي (Course)"
    mode_key: str = "course"
    template_id: str = "auto"
    theme_id: str = "auto"
    karaoke_captions: bool = False
    min_duration_sec: Optional[int] = None
    max_duration_sec: Optional[int] = None
    planner_used: str = "groq"
    source_type: str = "text"
    total_lessons: int = 0
    total_estimated_duration_seconds: int = 0
    story_bible: Optional[StoryBible] = None
    lessons: List[EpisodeSchema] = Field(default_factory=list)

else:

  class DialogueTurn:
    def __init__(self, **kwargs: Any):
      self.__dict__.update(kwargs)

    def model_dump(self) -> Dict[str, Any]:
      return dict(self.__dict__)

  class StoryBible:
    def __init__(self, **kwargs: Any):
      self.__dict__.update(_clean_story_bible(kwargs) or kwargs)

    def model_dump(self) -> Dict[str, Any]:
      return dict(self.__dict__)

  class DiagramSpec:
    def __init__(self, **kwargs: Any):
      cleaned = _clean_diagram_spec(kwargs) or kwargs
      self.__dict__.update(cleaned)

    def model_dump(self) -> Dict[str, Any]:
      return dict(self.__dict__)

  class MediaAssetRef:
    def __init__(self, **kwargs: Any):
      cleaned = _clean_media_ref(kwargs) or kwargs
      self.__dict__.update(cleaned)

    def model_dump(self) -> Dict[str, Any]:
      return dict(self.__dict__)

  class SlideSchema:
    def __init__(self, **kwargs: Any):
      self.__dict__.update(_clean_slide_dict(kwargs))

    def model_dump(self) -> Dict[str, Any]:
      return dict(self.__dict__)

  class EpisodeSchema:
    def __init__(self, **kwargs: Any):
      self.__dict__.update(kwargs)

    def model_dump(self) -> Dict[str, Any]:
      return dict(self.__dict__)

  class PlaylistPlanSchema:
    def __init__(self, **kwargs: Any):
      self.__dict__.update(kwargs)

    def model_dump(self) -> Dict[str, Any]:
      return dict(self.__dict__)


def normalize_lessons_list(
    raw_lessons: List[Dict[str, Any]],
    content_mode: str = "كورس احترافي (Course)",
) -> List[Dict[str, Any]]:
  """Validate and normalize raw Groq lesson dicts via Pydantic with safe defaults."""
  _, mode_cfg = resolve_content_mode(content_mode)
  default_layout = mode_cfg.get("default_layout", "cards")
  default_bgm = mode_cfg.get("bgm_mood", "calm")
  normalized = []
  for idx, raw_ep in enumerate(raw_lessons or [], 1):
    ep_d = dict(raw_ep) if isinstance(raw_ep, dict) else {}
    raw_slides = ep_d.get("slides") or []
    clean_slides = [_clean_slide_dict(s, default_layout=default_layout) for s in raw_slides]
    if not clean_slides:
      clean_slides = [_clean_slide_dict({"slide_title": ep_d.get("title", f"Part {idx}")}, default_layout=default_layout)]
    try:
      est_dur = max(15, int(ep_d.get("estimated_duration_seconds") or 90))
    except (TypeError, ValueError):
      est_dur = 90
    raw_bgm = str(ep_d.get("bgm_mood") or default_bgm).strip().lower()
    bgm_mood = raw_bgm if raw_bgm in _VALID_BGMS else (default_bgm if default_bgm in _VALID_BGMS else "calm")
    ep_payload = {
        "lesson_number": int(ep_d.get("lesson_number") or idx),
        "title": str(ep_d.get("title") or f"Video {idx}").strip(),
        "estimated_duration_seconds": est_dur,
        "actual_duration_seconds": ep_d.get("actual_duration_seconds"),
        "bgm_mood": bgm_mood,
        "slides": clean_slides,
    }
    if HAS_PYDANTIC:
      ep_payload = EpisodeSchema(**ep_payload).model_dump()
    normalized.append(ep_payload)
  return normalized


def normalize_and_validate_plan(raw_plan: Dict[str, Any]) -> Dict[str, Any]:
  """Validate a complete playlist_plan dict via Pydantic v2."""
  plan_d = dict(raw_plan) if isinstance(raw_plan, dict) else {}
  raw_mode = str(plan_d.get("content_mode") or plan_d.get("mode_key") or "كورس احترافي (Course)")
  c_mode, mode_cfg = resolve_content_mode(raw_mode)
  clean_lessons = normalize_lessons_list(plan_d.get("lessons") or [], content_mode=c_mode)
  for idx, ep in enumerate(clean_lessons, 1):
    ep["lesson_number"] = idx
  try:
    schema_ver = max(1, int(plan_d.get("schema_version") or 1))
  except (TypeError, ValueError):
    schema_ver = 1
  raw_min = plan_d.get("min_duration_sec")
  raw_max = plan_d.get("max_duration_sec")
  min_dur: Optional[int] = None
  max_dur: Optional[int] = None
  if raw_min is not None and int(raw_min) > 0:
    min_dur = max(5, int(raw_min))
  if raw_max is not None and int(raw_max) > 0:
    max_dur = max(5, int(raw_max))
  if min_dur is not None and max_dur is not None and min_dur > max_dur:
    min_dur, max_dur = max_dur, min_dur

  payload = {
      "schema_version": schema_ver,
      "playlist_title": str(plan_d.get("playlist_title") or "AI_Playlist"),
      "content_mode": c_mode,
      "mode_key": str(mode_cfg.get("key", "course")),
      "template_id": str(plan_d.get("template_id") or "auto").strip() or "auto",
      "theme_id": str(plan_d.get("theme_id") or "auto").strip() or "auto",
      "karaoke_captions": bool(plan_d.get("karaoke_captions", False)),
      "min_duration_sec": min_dur,
      "max_duration_sec": max_dur,
      "planner_used": str(plan_d.get("planner_used") or "groq"),
      "source_type": str(plan_d.get("source_type") or "text"),
      "total_lessons": len(clean_lessons),
      "total_estimated_duration_seconds": sum(
          int(ep.get("estimated_duration_seconds") or 60) for ep in clean_lessons
      ),
      "story_bible": _clean_story_bible(plan_d.get("story_bible")),
      "lessons": clean_lessons,
  }
  if HAS_PYDANTIC:
    return PlaylistPlanSchema(**payload).model_dump()
  return payload
