"""Pure-Python UI data helpers (1-Click Presets, Output Gallery Scanner, Cache Stats, Theme Swatches)."""

import copy
import html as _html
import io
import json
import os
import re
import tempfile
from typing import Any, Dict, List, Optional, Sequence, Tuple

from PIL import Image, ImageDraw

from assets.repo import StudioRepository
from config import IMAGE_CACHE_DIR, SEGMENT_CACHE_DIR, TTS_CACHE_DIR
from engine.cache import compute_segment_fingerprint, get_cached_segment
from planning.duration import estimate_episode_seconds
from schemas.plan import normalize_and_validate_plan, resolve_content_mode
from schemas.timeline import SubtitleCue
from video.subtitles import parse_srt_to_cues, reburn_subtitles_from_cues, write_srt_from_cues
from visuals.layouts import draw_content_slide, get_fonts, render_floating_badge_rgba, render_watermark_rgba
from visuals.text_bidi import is_arabic

SOCIAL_CREATOR_PRESETS: Dict[str, Dict[str, Any]] = {
    "reels_tiktok": {
        "label": "📱 تيك توك / ريلز (9:16)",
        "hint": "عمودي 30fps + ترجمة كاريوكي + مدة سريعة",
        "values": {
            "ui_content_mode": "فيديوهات قصيرة (Shorts / Reels 9:16)",
            "ui_aspect_choice": "عمودي ريلز Full HD (9:16 - 1080x1920)",
            "ui_video_quality": "سوشيال ريلز / تيك توك (30fps سريع)",
            "ui_burn_captions": True,
            "ui_karaoke_captions": True,
            "ui_generate_srt": True,
            "ui_enable_sfx": True,
            "ui_use_intro_outro": False,
            "ui_min_duration": 20,
            "ui_max_duration": 55,
        },
    },
    "youtube_course": {
        "label": "🎓 كورس يوتيوب (16:9)",
        "hint": "Full HD + ترجمة SRT + شرائح منظمة",
        "values": {
            "ui_content_mode": "كورس احترافي (Course)",
            "ui_aspect_choice": "أفقي Full HD (16:9 - 1920x1080)",
            "ui_video_quality": "متوازن (جودة عالية + سرعة ممتازة)",
            "ui_burn_captions": False,
            "ui_karaoke_captions": False,
            "ui_generate_srt": True,
            "ui_enable_sfx": True,
            "ui_use_intro_outro": True,
            "ui_min_duration": 0,
            "ui_max_duration": 0,
        },
    },
    "cartoon_story": {
        "label": "🧒 قصة كرتونية وحوار",
        "hint": "حوار شخصيات + مؤثرات صوتية + 30fps Animation",
        "values": {
            "ui_content_mode": "قصة / كرتون (Cartoon Story)",
            "ui_aspect_choice": "أفقي يوتيوب / سينما (16:9 - 1280x720)",
            "ui_video_quality": "كرتون فائق الوضوح (30fps Animation)",
            "ui_burn_captions": True,
            "ui_karaoke_captions": True,
            "ui_generate_srt": False,
            "ui_enable_sfx": True,
            "ui_use_intro_outro": True,
            "ui_min_duration": 0,
            "ui_max_duration": 0,
        },
    },
    "cinematic_doc": {
        "label": "🎬 وثائقي سينمائي",
        "hint": "B-Roll + 30fps Film + LUT سينمائي",
        "values": {
            "ui_content_mode": "فيلم قصصي / وثائقي سينمائي (Cinema Film)",
            "ui_aspect_choice": "أفقي يوتيوب / سينما (16:9 - 1280x720)",
            "ui_video_quality": "سينمائي / ريلز فائق النعومة (30fps Film)",
            "ui_burn_captions": False,
            "ui_karaoke_captions": False,
            "ui_generate_srt": True,
            "ui_enable_sfx": True,
            "ui_use_intro_outro": True,
            "ui_min_duration": 0,
            "ui_max_duration": 0,
        },
    },
}


def sync_shorts_creative_defaults(state: Dict[str, Any], content_mode: str) -> bool:
  """Auto-enable TikTok/Reels hook-first pacing and karaoke captions when switching into Shorts mode."""
  prev_mode = state.get("_last_content_mode")
  state["_last_content_mode"] = content_mode
  if prev_mode == content_mode:
    return False
  _, mode_cfg = resolve_content_mode(content_mode)
  if mode_cfg.get("key") == "shorts":
    state["ui_use_intro_outro"] = False
    state["ui_burn_captions"] = True
    state["ui_karaoke_captions"] = True
    state["ui_enable_sfx"] = True
    return True
  return False


def apply_creator_preset_to_state(state: Dict[str, Any], preset_id: str) -> bool:
  """Populate session state dict with widget values for a named 1-click preset."""
  spec = SOCIAL_CREATOR_PRESETS.get(str(preset_id or "").strip())
  if not spec:
    return False
  for k, v in spec["values"].items():
    state[k] = v
  return True


def _extract_lesson_num(fname: str) -> Optional[int]:
  m = re.search(r"lesson[_\s-]?(\d+)", fname, flags=re.IGNORECASE)
  return int(m.group(1)) if m else None


def scan_project_episodes(project_dir: str) -> Dict[str, Any]:
  """Discover rendered MP4s, thumbnails, SRTs, publish_meta JSONs, and attribution.txt."""
  if not project_dir or not os.path.isdir(project_dir):
    return {"episodes": [], "attribution_path": "", "attribution_text": ""}

  files = sorted(os.listdir(project_dir))
  episodes: List[Dict[str, Any]] = []
  for idx, fname in enumerate(files, 1):
    if not fname.lower().endswith(".mp4"):
      continue
    mp4_p = os.path.join(project_dir, fname)
    stem = os.path.splitext(fname)[0]
    l_num = _extract_lesson_num(fname) or idx

    srt_cand = os.path.join(project_dir, f"{stem}.srt")
    thumb_cand = os.path.join(project_dir, f"thumb_l{l_num:02d}.jpg")
    meta_cand = os.path.join(project_dir, f"publish_meta_l{l_num:02d}.json")

    meta_data = None
    if os.path.isfile(meta_cand):
      try:
        with open(meta_cand, "r", encoding="utf-8") as mf:
          meta_data = json.load(mf)
      except Exception:
        meta_data = None

    episodes.append({
        "lesson_number": l_num,
        "filename": fname,
        "mp4_path": mp4_p,
        "size_mb": round(os.path.getsize(mp4_p) / (1024 * 1024), 2),
        "srt_path": srt_cand if os.path.isfile(srt_cand) else "",
        "thumb_path": thumb_cand if os.path.isfile(thumb_cand) else "",
        "meta_path": meta_cand if os.path.isfile(meta_cand) else "",
        "publish_meta": meta_data,
    })

  episodes.sort(key=lambda e: e["lesson_number"])
  attr_p = os.path.join(project_dir, "attribution.txt")
  attr_txt = ""
  if os.path.isfile(attr_p):
    try:
      with open(attr_p, "r", encoding="utf-8") as af:
        attr_txt = af.read().strip()
    except Exception:
      attr_txt = ""

  return {
      "episodes": episodes,
      "attribution_path": attr_p if attr_txt else "",
      "attribution_text": attr_txt,
  }


def compute_cache_stats(cache_dirs: Optional[Dict[str, str]] = None) -> Dict[str, Any]:
  """Compute file counts and MB sizes across studio disk cache folders."""
  dirs = cache_dirs or {
      "image_cache": IMAGE_CACHE_DIR,
      "tts_cache": TTS_CACHE_DIR,
      "segment_cache": SEGMENT_CACHE_DIR,
  }
  breakdown: Dict[str, Dict[str, Any]] = {}
  total_bytes = 0
  total_files = 0
  for key, folder in dirs.items():
    b_cnt = 0
    f_cnt = 0
    if folder and os.path.isdir(folder):
      for root, _, names in os.walk(folder):
        for fn in names:
          fp = os.path.join(root, fn)
          try:
            b_cnt += os.path.getsize(fp)
            f_cnt += 1
          except OSError:
            pass
    total_bytes += b_cnt
    total_files += f_cnt
    breakdown[key] = {
        "path": folder,
        "files": f_cnt,
        "size_mb": round(b_cnt / (1024 * 1024), 2),
    }
  return {
      "total_files": total_files,
      "total_mb": round(total_bytes / (1024 * 1024), 2),
      "buckets": breakdown,
  }


def clear_disk_caches(cache_dirs: Optional[Dict[str, str]] = None) -> Dict[str, int]:
  """Safely remove cached temporary media files inside configured cache directories."""
  dirs = cache_dirs or {
      "image_cache": IMAGE_CACHE_DIR,
      "tts_cache": TTS_CACHE_DIR,
      "segment_cache": SEGMENT_CACHE_DIR,
  }
  removed_files = 0
  freed_bytes = 0
  for folder in dirs.values():
    if not folder or not os.path.isdir(folder):
      continue
    for root, _, names in os.walk(folder):
      for fn in names:
        fp = os.path.join(root, fn)
        try:
          sz = os.path.getsize(fp)
          os.remove(fp)
          removed_files += 1
          freed_bytes += sz
        except OSError:
          pass
  return {"removed_files": removed_files, "freed_mb": round(freed_bytes / (1024 * 1024), 2)}


def build_theme_swatch_html(theme_spec: Any) -> str:
  """Render a compact HTML color-swatch badge for a ThemeSpec."""
  bg_top = getattr(theme_spec, "bg_top", (11, 18, 36))
  bg_bot = getattr(theme_spec, "bg_bot", (19, 32, 62))
  accent = getattr(theme_spec, "accent", (56, 189, 248))
  name = _html.escape(str(getattr(theme_spec, "name_ar", None) or getattr(theme_spec, "theme_id", "Theme")))
  tid = _html.escape(str(getattr(theme_spec, "theme_id", "")))
  return (
      f"<div style='padding:8px 10px;border-radius:10px;border:1px solid rgba(128,128,128,0.25);"
      f"margin-bottom:6px;display:flex;align-items:center;justify-content:space-between;'>"
      f"<span style='font-size:0.86rem;font-weight:600;'>{name} <small style='opacity:0.65;'>({tid})</small></span>"
      f"<span style='display:inline-flex;gap:4px;'>"
      f"<span style='width:14px;height:14px;border-radius:50%;background:rgb{bg_top};display:inline-block;'></span>"
      f"<span style='width:14px;height:14px;border-radius:50%;background:rgb{bg_bot};display:inline-block;'></span>"
      f"<span style='width:14px;height:14px;border-radius:50%;background:rgb{accent};display:inline-block;'></span>"
      f"</span></div>"
  )


def recalculate_episode_duration(
    episode: Dict[str, Any],
    tts_rate: str = "+0%",
    use_intro_outro: bool = True,
) -> int:
  """Recalculate estimated episode duration cleanly from edited slide narrations."""
  slides = list(episode.get("slides") or [])
  est = max(15, int(round(estimate_episode_seconds(slides, use_intro_outro=use_intro_outro, tts_rate=tts_rate))))
  episode["estimated_duration_seconds"] = est
  return est


def _clone_valid_plan(plan_dict: Dict[str, Any]) -> Dict[str, Any]:
  return copy.deepcopy(plan_dict if isinstance(plan_dict, dict) else {})


def add_storyboard_slide(
    plan_dict: Dict[str, Any],
    ep_idx: int,
    after_idx: Optional[int] = None,
    is_ar: bool = True,
    tts_rate: str = "+0%",
) -> Dict[str, Any]:
  """Insert a new editable slide into the selected episode and revalidate the plan."""
  updated = _clone_valid_plan(plan_dict)
  lessons = updated.get("lessons") or []
  if not (0 <= ep_idx < len(lessons)):
    return normalize_and_validate_plan(updated)
  ep = lessons[ep_idx]
  slides = list(ep.get("slides") or [])
  new_num = len(slides) + 1
  template = {
      "slide_title": f"مشهد جديد {new_num}" if is_ar else f"New Slide {new_num}",
      "bullet_points": ["نقطة أساسية جديدة"] if is_ar else ["Key point"],
      "pro_tip": "",
      "narration": "شرح مختصر لهذه الفكرة." if is_ar else "Concise explanation of this point.",
      "visual_query": "modern studio abstract technology",
      "layout": "cards",
      "camera_motion": "auto",
  }
  insert_at = len(slides) if after_idx is None else max(0, min(len(slides), int(after_idx) + 1))
  slides.insert(insert_at, template)
  ep["slides"] = slides
  recalculate_episode_duration(ep, tts_rate=tts_rate)
  return normalize_and_validate_plan(updated)


def delete_storyboard_slide(
    plan_dict: Dict[str, Any],
    ep_idx: int,
    slide_idx: int,
    tts_rate: str = "+0%",
) -> Dict[str, Any]:
  """Remove a slide from the selected episode while keeping at least one slide."""
  updated = _clone_valid_plan(plan_dict)
  lessons = updated.get("lessons") or []
  if not (0 <= ep_idx < len(lessons)):
    return normalize_and_validate_plan(updated)
  ep = lessons[ep_idx]
  slides = list(ep.get("slides") or [])
  if len(slides) <= 1 or not (0 <= slide_idx < len(slides)):
    return normalize_and_validate_plan(updated)
  slides.pop(slide_idx)
  ep["slides"] = slides
  recalculate_episode_duration(ep, tts_rate=tts_rate)
  return normalize_and_validate_plan(updated)


def move_storyboard_slide(
    plan_dict: Dict[str, Any],
    ep_idx: int,
    slide_idx: int,
    delta: int,
) -> Dict[str, Any]:
  """Swap a storyboard slide up (-1) or down (+1) safely within episode bounds."""
  updated = _clone_valid_plan(plan_dict)
  lessons = updated.get("lessons") or []
  if not (0 <= ep_idx < len(lessons)):
    return normalize_and_validate_plan(updated)
  slides = list(lessons[ep_idx].get("slides") or [])
  target = slide_idx + int(delta)
  if 0 <= slide_idx < len(slides) and 0 <= target < len(slides):
    slides[slide_idx], slides[target] = slides[target], slides[slide_idx]
    lessons[ep_idx]["slides"] = slides
  return normalize_and_validate_plan(updated)


def clear_slide_media(slide_dict: Dict[str, Any]) -> None:
  """Detach custom uploaded/Asset-Hub media_source from a slide dictionary."""
  if isinstance(slide_dict, dict):
    slide_dict.pop("media_source", None)


def filter_plan_selected_episodes(
    plan_dict: Dict[str, Any],
    selected_indices: Optional[Sequence[int]],
) -> Dict[str, Any]:
  """Return a validated plan containing only the user-selected episode indices."""
  updated = _clone_valid_plan(plan_dict)
  lessons = list(updated.get("lessons") or [])
  if selected_indices is None:
    return normalize_and_validate_plan(updated)
  chosen = [lessons[i] for i in selected_indices if 0 <= int(i) < len(lessons)]
  if chosen:
    updated["lessons"] = chosen
  return normalize_and_validate_plan(updated)


def _apply_safe_zone_overlay(im: Image.Image) -> Image.Image:
  """Overlay semi-transparent TikTok / Reels / Shorts HUD safe-zone guides onto a preview frame."""
  W, H = im.size
  base = im.convert("RGBA")
  overlay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
  draw = ImageDraw.Draw(overlay)
  _, _, lbl_font = get_fonts(24, 18, max(12, min(16, W // 48)))

  is_vert = H > W
  top_h = max(32, int(H * (0.09 if is_vert else 0.06)))
  bot_h = max(48, int(H * (0.20 if is_vert else 0.12)))
  draw.rectangle([(0, 0), (W, top_h)], fill=(239, 68, 68, 52), outline=(248, 113, 113, 180), width=2)
  draw.text((12, 8), "TOP HUD / STATUS BAR", font=lbl_font, fill=(254, 226, 226, 230))
  draw.rectangle([(0, H - bot_h), (W, H)], fill=(245, 158, 11, 46), outline=(251, 191, 36, 190), width=2)
  draw.text((12, H - bot_h + 6), "CAPTIONS / PLATFORM FOOTER", font=lbl_font, fill=(254, 243, 199, 235))

  if is_vert:
    rw = max(56, int(W * 0.14))
    rt = int(H * 0.42)
    rb = H - bot_h - 8
    if rb > rt + 20:
      draw.rectangle([(W - rw, rt), (W - 4, rb)], fill=(239, 68, 68, 48), outline=(248, 113, 113, 185), width=2)
      draw.text((W - rw + 6, rt + 8), "UI", font=lbl_font, fill=(254, 226, 226, 235))
  else:
    margin = max(24, int(W * 0.03))
    draw.rectangle([(margin, top_h + 6), (W - margin, H - bot_h - 6)], outline=(52, 211, 153, 160), width=2)
  return Image.alpha_composite(base, overlay)


def render_instant_slide_preview_png(
    slide_dict: Dict[str, Any],
    lesson_title: str,
    slide_idx: int = 1,
    total_slides: int = 1,
    lesson_num: int = 1,
    canvas_size: Tuple[int, int] = (1280, 720),
    content_mode: str = "كورس احترافي (Course)",
    theme_id: str = "auto",
    enable_characters: bool = True,
    show_safe_zone: bool = False,
    ar: Optional[bool] = None,
    watermark_text: str = "",
) -> bytes:
  """Render an instant in-memory PNG slide preview (< 0.3s, zero FFmpeg/TTS) with optional badge & safe-zone."""
  c_mode, mode_cfg = resolve_content_mode(content_mode)
  mode_key = mode_cfg["key"]
  is_ar = bool(ar) if ar is not None else any(
      "\u0600" <= ch <= "\u06FF"
      for ch in f"{lesson_title} {slide_dict.get('slide_title', '')} {slide_dict.get('narration', '')}"
  )
  repo = StudioRepository()
  tmpl_spec = repo.get_template("auto", mode_key=mode_key)
  resolved_theme_id = (
      theme_id
      if (theme_id and theme_id != "auto")
      else (tmpl_spec.theme_id if tmpl_spec else "midnight_studio")
  )
  theme_spec = repo.get_theme(resolved_theme_id)
  bg_theme = slide_dict.get("background_theme", "auto")
  if bg_theme == "auto" and theme_spec is not None:
    bg_theme = theme_spec.bg_theme

  ms = slide_dict.get("media_source") if isinstance(slide_dict.get("media_source"), dict) else {}
  illus_p = ms.get("source_path") if (ms.get("media_type") == "image" and ms.get("source_path") and os.path.isfile(str(ms.get("source_path")))) else None

  with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tf:
    tmp_png = tf.name
  try:
    draw_content_slide(
        lesson_title or "Preview",
        str(slide_dict.get("slide_title") or ""),
        list(slide_dict.get("bullet_points") or []),
        illus_p,
        tmp_png,
        max(1, int(slide_idx)),
        max(1, int(total_slides)),
        pro_tip=str(slide_dict.get("pro_tip") or ""),
        lesson_num=max(1, int(lesson_num)),
        canvas_size=tuple(canvas_size),
        content_mode=c_mode,
        is_ar=is_ar,
        layout=str(slide_dict.get("layout") or "cards"),
        character=(str(slide_dict.get("character") or "auto") if enable_characters else "none"),
        mood=str(slide_dict.get("mood") or "explaining"),
        diagram=slide_dict.get("diagram"),
        background_theme=bg_theme,
    )
    with Image.open(tmp_png) as raw_im:
      im = raw_im.convert("RGBA")

    badge = str(slide_dict.get("floating_badge") or slide_dict.get("badge_text") or "").strip()
    if not badge and mode_key in ("shorts", "tips") and int(slide_idx) == 1:
      badge = "🔥 تابع للنهاية" if is_ar else "🔥 WATCH THIS"
    elif not badge and int(slide_idx) > 1 and str(slide_dict.get("pro_tip") or "").strip():
      badge = "💡 نصيحة مهمة" if is_ar else "💡 KEY TAKEAWAY"
    if badge and theme_spec is not None and im.width >= 480:
      W, H = im.size
      is_vert = H > W
      bw = min(280 if is_vert else 300, max(160, int(W * (0.42 if is_vert else 0.24))))
      bh = 40 if is_vert else 48
      badge_im = render_floating_badge_rgba(
          badge[:30],
          accent_rgb=theme_spec.accent,
          bg_rgb=theme_spec.tip_bg,
          text_rgb=theme_spec.tip_text,
          rtl=is_ar,
          width=bw,
          height=bh,
      )
      if is_vert:
        cx, cy = W // 2, H - max(24, bh // 2 + 4)
      else:
        cx, cy = max(24, int(W * 0.03)) + bw // 2, H - 82
      im.alpha_composite(badge_im, dest=(max(0, cx - bw // 2), max(0, cy - bh // 2)))

    if show_safe_zone:
      im = _apply_safe_zone_overlay(im)

    wm_clean = str(watermark_text or "").strip()[:28]
    if wm_clean and im.width >= 480:
      W, H = im.size
      is_vert = H > W
      accent_rgb = theme_spec.accent if theme_spec is not None else (56, 189, 248)
      ww = min(220, max(110, int(W * (0.28 if is_vert else 0.17))))
      wh = 30 if is_vert else 34
      wm_im = render_watermark_rgba(wm_clean, accent_rgb=accent_rgb, width=ww, height=wh)
      wm_cx = (max(18, int(W * 0.02)) + ww // 2) if (is_vert or not is_ar) else (W - max(18, int(W * 0.02)) - ww // 2)
      wm_cy = max(24, int(H * (0.04 if not is_vert else 0.085)))
      im.alpha_composite(wm_im, dest=(max(0, wm_cx - ww // 2), max(0, wm_cy - wh // 2)))

    buf = io.BytesIO()
    im.convert("RGB").save(buf, format="PNG")
    return buf.getvalue()
  finally:
    if os.path.exists(tmp_png):
      os.remove(tmp_png)


def compute_plan_cache_hits(
    plan_dict: Dict[str, Any],
    selected_indices: Optional[Sequence[int]] = None,
    tts_cfg: Optional[Dict[str, Any]] = None,
    render_cfg: Optional[Dict[str, Any]] = None,
    store=None,
    cache_dir: Optional[str] = None,
) -> Dict[str, Any]:
  """Inspect segment_cache for already-rendered slides in selected episodes."""
  lessons = list((plan_dict or {}).get("lessons") or [])
  indices = list(range(len(lessons))) if selected_indices is None else [int(i) for i in selected_indices if 0 <= int(i) < len(lessons)]
  t_cfg = dict(tts_cfg or {})
  r_cfg = dict(render_cfg or {})
  total = 0
  hits = 0
  for idx in indices:
    for slide in lessons[idx].get("slides") or []:
      total += 1
      fp = compute_segment_fingerprint(slide, t_cfg, r_cfg)
      if get_cached_segment(fp, store=store, cache_dir=cache_dir):
        hits += 1
  return {
      "total_slides": total,
      "cached_slides": hits,
      "fresh_slides": max(0, total - hits),
      "cache_pct": round((100.0 * hits / total), 1) if total > 0 else 0.0,
  }


def _match_option_label(options: Sequence[str], suffix_id: str) -> Optional[str]:
  if not suffix_id:
    return None
  tag = f"({suffix_id})"
  for lbl in options:
    if tag in str(lbl):
      return lbl
  return None


def apply_brand_kit_to_state(
    state: Dict[str, Any],
    kit: Dict[str, Any],
    tmpl_labels: Optional[Sequence[str]] = None,
    theme_labels: Optional[Sequence[str]] = None,
) -> bool:
  """Apply a saved Brand Kit dictionary onto Streamlit session_state safely."""
  if not isinstance(kit, dict) or not kit:
    return False
  direct_map = {
      "content_mode": "ui_content_mode",
      "aspect_choice": "ui_aspect_choice",
      "video_quality": "ui_video_quality",
      "voice_label": "ui_voice_sel",
      "tts_rate": "ui_tts_rate",
      "watermark_text": "ui_watermark_text",
  }
  for src_k, dst_k in direct_map.items():
    val = kit.get(src_k)
    if val not in (None, ""):
      state[dst_k] = val
    elif src_k == "watermark_text":
      state[dst_k] = ""

  for bool_k, dst_k in (
      ("burn_captions", "ui_burn_captions"),
      ("karaoke_captions", "ui_karaoke_captions"),
      ("enable_sfx", "ui_enable_sfx"),
  ):
    if bool_k in kit and kit[bool_k] is not None:
      state[dst_k] = bool(kit[bool_k])

  if tmpl_labels:
    matched_t = _match_option_label(tmpl_labels, str(kit.get("template_id") or ""))
    if matched_t:
      state["ui_template_sel"] = matched_t
  if theme_labels:
    matched_th = _match_option_label(theme_labels, str(kit.get("theme_id") or ""))
    if matched_th:
      state["ui_theme_sel"] = matched_th
  return True


def load_episode_subtitle_rows(ep: Dict[str, Any]) -> List[Dict[str, Any]]:
  """Load editable subtitle cue rows from episode .srt or timeline_lXX.json fallback."""
  srt_p = str(ep.get("srt_path") or "").strip()
  if srt_p and os.path.isfile(srt_p):
    cues = parse_srt_to_cues(srt_p)
    return [
        {"index": c.index, "start_sec": round(c.start_sec, 2), "end_sec": round(c.end_sec, 2), "text": c.text}
        for c in cues
    ]
  mp4_p = str(ep.get("mp4_path") or "").strip()
  l_num = int(ep.get("lesson_number") or 1)
  if mp4_p:
    tl_p = os.path.join(os.path.dirname(mp4_p), f"timeline_l{l_num:02d}.json")
    if os.path.isfile(tl_p):
      try:
        with open(tl_p, "r", encoding="utf-8") as fh:
          tl = json.load(fh)
        rows = []
        for idx, sub in enumerate(tl.get("subtitles") or [], 1):
          rows.append({
              "index": idx,
              "start_sec": round(float(sub.get("start_sec") or 0.0), 2),
              "end_sec": round(float(sub.get("end_sec") or 0.5), 2),
              "text": str(sub.get("text") or "").strip(),
          })
        return rows
      except Exception:
        pass
  return []


def save_and_reburn_episode_subtitles(
    ep: Dict[str, Any],
    rows: Sequence[Dict[str, Any]],
    reburn: bool = False,
    karaoke: bool = False,
) -> Dict[str, Any]:
  """Persist edited subtitle rows to .srt and optionally re-burn captions onto the MP4."""
  cues: List[SubtitleCue] = []
  for row in rows or []:
    txt = str((row or {}).get("text") or "").strip()
    if not txt:
      continue
    try:
      t0 = max(0.0, float(row.get("start_sec") or 0.0))
    except (TypeError, ValueError):
      t0 = 0.0
    try:
      t1 = max(t0 + 0.2, float(row.get("end_sec") or (t0 + 1.0)))
    except (TypeError, ValueError):
      t1 = t0 + 1.0
    cues.append(SubtitleCue(index=len(cues) + 1, start_sec=t0, end_sec=t1, text=txt, is_rtl=is_arabic(txt)))

  srt_p = str(ep.get("srt_path") or "").strip()
  mp4_p = str(ep.get("mp4_path") or "").strip()
  if not srt_p and mp4_p:
    srt_p = f"{os.path.splitext(mp4_p)[0]}.srt"
  if srt_p and cues:
    write_srt_from_cues(cues, srt_p)
  if reburn and mp4_p and cues:
    reburn_subtitles_from_cues(mp4_p, cues, karaoke=karaoke)
  return {"srt_path": srt_p, "cue_count": len(cues), "reburned": bool(reburn and mp4_p and cues)}


def format_social_publish_package(ep: Dict[str, Any], attribution_text: str = "") -> Dict[str, str]:
  """Format publish_meta JSON into copy-ready YouTube and TikTok/Reels publish snippets."""
  pub = dict(ep.get("publish_meta") or {})
  title = str(pub.get("title") or ep.get("filename") or "Video").strip()
  desc = str(pub.get("description") or "").strip()
  hashtags = [str(t).strip() for t in (pub.get("hashtags") or []) if str(t).strip()]
  tags_line = " ".join(hashtags[:8])
  chapters = pub.get("chapters") or []
  chapters_txt = "\n".join(
      f"{c.get('timestamp', '00:00')} - {c.get('title', '')}".strip()
      for c in chapters
      if isinstance(c, dict)
  )
  yt_parts = [title]
  if desc:
    yt_parts.append(desc)
  if attribution_text.strip():
    yt_parts.append("Credits / Attributions:\n" + attribution_text.strip())
  if tags_line and tags_line not in desc:
    yt_parts.append(tags_line)
  yt_body = "\n\n".join(p for p in yt_parts if p).strip()

  first_line = (desc.splitlines()[0].strip() if desc else "") or title
  shorts_caption = f"{first_line}\n\n{tags_line}".strip()
  return {
      "title": title,
      "youtube_body": yt_body,
      "short_caption": shorts_caption,
      "chapters": chapters_txt,
      "hashtags": tags_line,
  }


def build_studio_stepper_html(
    has_valid_input: bool,
    has_plan: bool,
    has_outputs: bool,
    ui_lang: str = "ar",
) -> str:
  """Build compact 4-stage visual progress stepper HTML for the Studio workspace."""
  is_en = str(ui_lang or "ar").strip().lower().startswith("en")
  labels = (
      ("1. Source & Idea", "2. Storyboard & Preview", "3. Render Queue", "4. Subtitles & Publish")
      if is_en
      else ("1. المصدر والفكرة", "2. محرر المشاهد والمعاينة", "3. الإنتاج والتصدير", "4. الترجمة والنشر")
  )
  states = [
      "done" if has_valid_input else "active",
      "done" if has_plan else ("active" if has_valid_input else "todo"),
      "done" if has_outputs else ("active" if has_plan else "todo"),
      "active" if has_outputs else "todo",
  ]
  pills = []
  for lbl, st_state in zip(labels, states):
    if st_state == "done":
      ico, col, bg = "✅", "#86efac", "rgba(34,197,94,0.14)"
    elif st_state == "active":
      ico, col, bg = "🔵", "#7dd3fc", "rgba(56,189,248,0.16)"
    else:
      ico, col, bg = "⏳", "#94a3b8", "rgba(148,163,184,0.08)"
    pills.append(
        f"<span style='flex:1;min-width:140px;padding:7px 10px;border-radius:10px;background:{bg};"
        f"color:{col};border:1px solid rgba(148,163,184,0.22);font-size:0.84rem;font-weight:600;text-align:center;'>"
        f"{ico} {lbl}</span>"
    )
  return f"<div style='display:flex;flex-wrap:wrap;gap:8px;margin:0.25rem 0 0.75rem 0;'>{''.join(pills)}</div>"


_PIPELINE_PHASE_ORDER: Tuple[Tuple[str, str, str], ...] = (
    ("ingest_ocr", "OCR / تحليل المصدر", "Ingest & OCR"),
    ("script_plan", "كتابة السيناريو", "AI Director"),
    ("tts_assets", "الصوت والأصول", "TTS & Assets"),
    ("draw_slides", "تصميم المشاهد", "Visuals & Motion"),
    ("cache_check", "الكاش الذكي", "Smart Cache"),
    ("ffmpeg_render", "مونتاج FFmpeg", "FFmpeg & Captions"),
    ("packaging", "التغليف النهائي", "Package ZIP"),
)


def _fmt_mmss(seconds: Optional[float]) -> str:
  if seconds is None or seconds < 0:
    return "--:--"
  sec = int(round(seconds))
  m, s = divmod(sec, 60)
  h, m = divmod(m, 60)
  return f"{h:d}:{m:02d}:{s:02d}" if h > 0 else f"{m:02d}:{s:02d}"


def build_live_telemetry_view_model(
    telemetry: Optional[Dict[str, Any]],
    progress: float = 0.0,
    status: str = "running",
    created_at: Optional[float] = None,
    now: Optional[float] = None,
    ui_lang: str = "ar",
) -> Dict[str, Any]:
  """Transform stored/live telemetry JSON into KPI metrics, phase steps, and per-episode status rows."""
  import time as _time

  tele = telemetry if isinstance(telemetry, dict) else {}
  stats = tele.get("stats") if isinstance(tele.get("stats"), dict) else {}
  episodes_raw = tele.get("episodes") if isinstance(tele.get("episodes"), dict) else {}
  recent = list(tele.get("recent_events") or [])
  cur_ts = float(now if now is not None else _time.time())
  start_ts = float(tele.get("started_at") or created_at or cur_ts)
  elapsed = max(0.0, cur_ts - start_ts)
  prog = max(0.0, min(1.0, float(progress if progress is not None else tele.get("progress") or 0.0)))

  eta_sec: Optional[float] = None
  if status == "completed" or prog >= 0.999:
    eta_sec = 0.0
  elif prog >= 0.04 and elapsed >= 1.5:
    eta_sec = max(0.0, elapsed * ((1.0 - prog) / prog))

  phase_keys = [p[0] for p in _PIPELINE_PHASE_ORDER]
  raw_phase = str(tele.get("phase") or "prepare")
  if status == "completed":
    active_idx = len(phase_keys)
  elif raw_phase in phase_keys:
    active_idx = phase_keys.index(raw_phase)
  elif prog >= 0.95:
    active_idx = phase_keys.index("packaging")
  elif prog >= 0.35:
    active_idx = phase_keys.index("ffmpeg_render")
  elif prog >= 0.12:
    active_idx = phase_keys.index("tts_assets")
  else:
    active_idx = 0

  is_en = str(ui_lang or "ar").strip().lower().startswith("en")
  phases = []
  for idx_p, (p_key, p_ar, p_en) in enumerate(_PIPELINE_PHASE_ORDER):
    state = "done" if idx_p < active_idx else ("active" if idx_p == active_idx and status in ("running", "queued") else "todo")
    if status == "completed":
      state = "done"
    phases.append({"key": p_key, "label": p_en if is_en else p_ar, "state": state})

  ep_rows = sorted(
      [dict(v) for v in episodes_raw.values() if isinstance(v, dict)],
      key=lambda e: int(e.get("lesson_number") or 0),
  )
  total_lessons = int(stats.get("total_lessons") or len(ep_rows) or 0)
  completed_lessons = int(
      stats.get("completed_lessons")
      or sum(1 for e in ep_rows if e.get("status") in ("done", "cached"))
  )
  total_slides = int(stats.get("total_slides") or sum(int(e.get("total_slides") or 0) for e in ep_rows))
  cache_hits = int(stats.get("cache_hits") or sum(int(e.get("cache_hits") or 0) for e in ep_rows))

  return {
      "progress_pct": int(round(prog * 100)),
      "elapsed_str": _fmt_mmss(elapsed),
      "eta_str": _fmt_mmss(eta_sec),
      "active_phase_label": phases[min(active_idx, len(phases) - 1)]["label"],
      "phases": phases,
      "episodes": ep_rows,
      "total_lessons": total_lessons,
      "completed_lessons": completed_lessons,
      "total_slides": total_slides,
      "cache_hits": cache_hits,
      "tts_engine": str(stats.get("tts_engine") or ""),
      "voice": str(stats.get("voice") or ""),
      "canvas": str(stats.get("canvas") or ""),
      "recent_events": recent[-12:][::-1],
  }


def build_pipeline_phases_html(phases: Sequence[Dict[str, str]]) -> str:
  """Render compact horizontal HTML badges for the 7 production pipeline phases."""
  chips = []
  for p in phases:
    st_s = p.get("state", "todo")
    if st_s == "done":
      ico, bg, fg = "✅", "rgba(34,197,94,0.14)", "#86efac"
    elif st_s == "active":
      ico, bg, fg = "⚡", "rgba(56,189,248,0.18)", "#7dd3fc"
    else:
      ico, bg, fg = "•", "rgba(148,163,184,0.08)", "#94a3b8"
    chips.append(
        f"<span style='flex:1;min-width:110px;padding:6px 8px;border-radius:9px;background:{bg};"
        f"color:{fg};border:1px solid rgba(148,163,184,0.2);font-size:0.78rem;font-weight:600;text-align:center;'>"
        f"{ico} {_html.escape(str(p.get('label', '')))}</span>"
    )
  return f"<div style='display:flex;flex-wrap:wrap;gap:6px;margin:0.35rem 0 0.65rem 0;'>{''.join(chips)}</div>"
