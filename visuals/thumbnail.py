"""Deterministic episode Thumbnail & social publish metadata (SEO + chapters) generator."""

import os
import re
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image, ImageDraw

from visuals.actors_rig import paste_character
from visuals.backgrounds import render_themed_background
from visuals.text_bidi import draw_text_aligned, get_fonts, is_arabic, wrap_text_by_width


def _fmt_mmss(seconds: float) -> str:
  total_s = max(0, int(round(float(seconds))))
  return f"{total_s // 60:02d}:{total_s % 60:02d}"


def generate_episode_thumbnail(
    title: str,
    out_path: str,
    subtitle: str = "",
    badge_text: str = "",
    character: str = "teacher",
    theme_spec: Optional[Any] = None,
    canvas_size: Tuple[int, int] = (1280, 720),
    is_ar: Optional[bool] = None,
) -> str:
  """Render a crisp 16:9 or 9:16 social thumbnail JPG with bold title, badge, and host avatar."""
  W, H = int(canvas_size[0]), int(canvas_size[1])
  is_vert = H > W
  rtl = is_arabic(title) if is_ar is None else bool(is_ar)

  bg_top = getattr(theme_spec, "bg_top", (11, 18, 36))
  bg_bot = getattr(theme_spec, "bg_bot", (24, 42, 84))
  accent = getattr(theme_spec, "accent", (56, 189, 248))
  soft = getattr(theme_spec, "accent_soft", (14, 48, 78))
  bg_theme = getattr(theme_spec, "bg_theme", "studio")

  base = render_themed_background(W, H, bg_top, bg_bot, accent, theme_name=bg_theme).copy()
  draw = ImageDraw.Draw(base)

  # High-contrast accent bar
  bar_w = max(10, int(W * 0.012))
  if rtl:
    draw.rectangle([(W - bar_w, 0), (W, H)], fill=accent)
  else:
    draw.rectangle([(0, 0), (bar_w, H)], fill=accent)

  char_id = character if (character and character not in ("none", "auto")) else "teacher"
  has_char = character != "none"
  char_sz = int(min(W, H) * (0.44 if is_vert else 0.56))

  if has_char:
    cx = int(W * 0.50) if is_vert else (int(W * 0.22) if rtl else int(W * 0.78))
    cy = int(H * 0.74) if is_vert else int(H * 0.56)
    paste_character(base, cx, cy, char_sz, char_id, "happy", accent, soft, flip=(not rtl and not is_vert), pose=1)
    draw = ImageDraw.Draw(base)

  t_size = max(36, int(min(W, H) * (0.072 if is_vert else 0.088)))
  b_size = max(24, int(t_size * 0.50))
  m_size = max(20, int(t_size * 0.42))
  f_title, f_body, f_meta = get_fonts(t_size, b_size, m_size)

  margin_x = max(44, int(W * 0.055))
  text_max_w = int(W * (0.88 if is_vert else (0.58 if has_char else 0.86)))
  anchor_x = (W - margin_x) if rtl else margin_x
  align = "right" if rtl else "left"

  cur_y = int(H * (0.09 if is_vert else 0.14))
  if badge_text.strip():
    pill_w = min(text_max_w, max(180, int(len(badge_text) * m_size * 0.65) + 48))
    px0 = (anchor_x - pill_w) if rtl else anchor_x
    draw.rounded_rectangle([(px0, cur_y), (px0 + pill_w, cur_y + m_size + 22)], radius=18, fill=accent)
    draw_text_aligned(
        draw,
        px0 + pill_w // 2,
        cur_y + 9,
        badge_text.strip(),
        f_meta,
        (10, 14, 24),
        align="center",
        rtl=rtl,
    )
    cur_y += m_size + 44

  lines = wrap_text_by_width(draw, title.strip() or "Studio Episode", f_title, text_max_w, rtl=rtl)[:4]
  for ln in lines:
    # Subtle drop shadow for feed legibility
    draw_text_aligned(draw, anchor_x + 3, cur_y + 4, ln, f_title, (5, 8, 16), align=align, rtl=rtl)
    h_ln = draw_text_aligned(draw, anchor_x, cur_y, ln, f_title, (248, 250, 252), align=align, rtl=rtl)
    cur_y += int(h_ln * 1.28) + 8

  if subtitle.strip():
    cur_y += 12
    sub_lines = wrap_text_by_width(draw, subtitle.strip(), f_body, text_max_w, rtl=rtl)[:2]
    for sl in sub_lines:
      sh = draw_text_aligned(draw, anchor_x, cur_y, sl, f_body, (186, 230, 253), align=align, rtl=rtl)
      cur_y += int(sh * 1.25) + 4

  os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
  base.save(out_path, format="JPEG", quality=92, optimize=True)
  return out_path


def build_publish_metadata(
    course_title: str,
    lesson: Dict[str, Any],
    timeline_dict: Optional[Dict[str, Any]] = None,
    is_ar: Optional[bool] = None,
) -> Dict[str, Any]:
  """Build SEO title, description, auto-chapters from timeline, and hashtags."""
  l_title = str(lesson.get("title") or course_title or "Episode").strip()
  rtl = is_arabic(l_title) if is_ar is None else bool(is_ar)
  slides = lesson.get("slides") or []

  chapters: List[Dict[str, Any]] = []
  clips = [c for c in ((timeline_dict or {}).get("video_clips") or []) if c.get("kind") != "outro"]
  slide_idx = 0
  for clip in clips:
    kind = str(clip.get("kind") or "slide")
    t_sec = float(clip.get("start_sec") or 0.0)
    if kind == "intro":
      lbl = "المقدمة" if rtl else "Intro"
    else:
      lbl = (
          str(slides[slide_idx].get("slide_title") or f"Slide {slide_idx + 1}")
          if slide_idx < len(slides)
          else f"Section {slide_idx + 1}"
      )
      slide_idx += 1
    chapters.append({"timestamp": _fmt_mmss(t_sec), "start_sec": round(t_sec, 2), "title": lbl})

  if not chapters and slides:
    chapters.append({"timestamp": "00:00", "start_sec": 0.0, "title": str(slides[0].get("slide_title") or l_title)})

  chapter_lines = [f"{c['timestamp']} - {c['title']}" for c in chapters]
  words = re.findall(r"[\w\u0600-\u06FF]{3,}", f"{course_title} {l_title}")
  seen_tags = set()
  hashtags: List[str] = []
  for w in words:
    tag = f"#{w}"
    if tag.lower() not in seen_tags:
      seen_tags.add(tag.lower())
      hashtags.append(tag)
    if len(hashtags) >= 6:
      break
  if not hashtags:
    hashtags = ["#AI", "#Video", "#Learning"]

  desc_header = f"{course_title} — {l_title}".strip(" —")
  chap_title = "الفصول:" if rtl else "Chapters:"
  description = "\n".join([desc_header, "", chap_title, *chapter_lines, "", " ".join(hashtags)])

  return {
      "title": l_title,
      "course_title": course_title,
      "description": description,
      "chapters": chapters,
      "hashtags": hashtags,
  }
