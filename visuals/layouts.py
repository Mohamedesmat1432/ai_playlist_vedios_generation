"""Multi-layout slide compositor supporting Course, Cartoon, Cinema, Tips, and Shorts."""

from functools import lru_cache
import json
import os
from typing import Optional

from PIL import Image, ImageDraw

from schemas.plan import CONTENT_MODES
from visuals.actors_rig import (
    CHAR_LABELS_AR,
    CHAR_LABELS_EN,
    CHARACTER_PROFILES,
    CUSTOM_AVATAR_PREFIX,
    paste_character,
)
from visuals.backgrounds import render_themed_background, resolve_background_theme
from visuals.diagrams import render_diagram_image
from visuals.image_fetcher import prepare_cinema_backdrop, prepare_framed_image
from visuals.text_bidi import (
    draw_centered_text,
    draw_text_aligned,
    get_fonts,
    is_arabic,
    measure_text,
    wrap_text_by_width,
)

SLIDE_PALETTES = [
    {
        "bg_top": (11, 18, 36),
        "bg_bot": (19, 32, 62),
        "card_bg": (16, 27, 52),
        "card_border": (35, 52, 86),
        "accent": (56, 189, 248),
        "accent_soft": (14, 48, 78),
        "tip_bg": (12, 38, 60),
        "tip_text": (186, 230, 253),
    },
    {
        "bg_top": (10, 24, 30),
        "bg_bot": (16, 40, 48),
        "card_bg": (14, 32, 40),
        "card_border": (28, 64, 72),
        "accent": (52, 211, 153),
        "accent_soft": (14, 58, 48),
        "tip_bg": (12, 46, 42),
        "tip_text": (167, 243, 208),
    },
    {
        "bg_top": (18, 16, 38),
        "bg_bot": (30, 24, 62),
        "card_bg": (24, 20, 50),
        "card_border": (52, 44, 96),
        "accent": (167, 139, 250),
        "accent_soft": (44, 32, 84),
        "tip_bg": (34, 24, 68),
        "tip_text": (221, 214, 254),
    },
    {
        "bg_top": (24, 18, 14),
        "bg_bot": (38, 28, 22),
        "card_bg": (32, 24, 18),
        "card_border": (74, 54, 36),
        "accent": (251, 191, 36),
        "accent_soft": (68, 48, 18),
        "tip_bg": (50, 36, 16),
        "tip_text": (253, 230, 138),
    },
    {
        "bg_top": (26, 14, 26),
        "bg_bot": (42, 20, 42),
        "card_bg": (34, 18, 36),
        "card_border": (76, 38, 70),
        "accent": (251, 113, 133),
        "accent_soft": (72, 26, 44),
        "tip_bg": (54, 20, 36),
        "tip_text": (254, 205, 211),
    },
]


@lru_cache(maxsize=16)
def _create_gradient_bg_base(W, H, top_rgb, bot_rgb, accent_rgb, is_cartoon=False):
  """Build and cache gradient canvas with subtle studio grid or playful cartoon shapes."""
  grad = Image.new("RGB", (1, H))
  grad.putdata([
      (
          int(top_rgb[0] + (bot_rgb[0] - top_rgb[0]) * y / max(H - 1, 1)),
          int(top_rgb[1] + (bot_rgb[1] - top_rgb[1]) * y / max(H - 1, 1)),
          int(top_rgb[2] + (bot_rgb[2] - top_rgb[2]) * y / max(H - 1, 1)),
      )
      for y in range(H)
  ])
  resample_bilinear = getattr(Image, "Resampling", Image).BILINEAR
  img = grad.resize((W, H), resample_bilinear)
  draw = ImageDraw.Draw(img)
  glow_c = (
      (top_rgb[0] + accent_rgb[0]) // 5,
      (top_rgb[1] + accent_rgb[1]) // 5,
      (top_rgb[2] + accent_rgb[2]) // 5,
  )
  dot_c = (
      (top_rgb[0] + accent_rgb[0]) // 7 + 8,
      (top_rgb[1] + accent_rgb[1]) // 7 + 8,
      (top_rgb[2] + accent_rgb[2]) // 7 + 8,
  )
  if is_cartoon:
    for sx, sy, sr in ((90, 95, 18), (W - 110, 140, 24), (W // 2, 70, 12), (140, H - 110, 22), (W - 95, H - 120, 16)):
      draw.ellipse([(sx - sr, sy - sr), (sx + sr, sy + sr)], outline=glow_c, width=2)
    draw.ellipse([(W - 260, -140), (W + 140, 260)], outline=glow_c, width=3)
    draw.ellipse([(-140, H - 260), (220, H + 100)], outline=glow_c, width=3)
  else:
    for gx in range(48, W - 24, 56):
      for gy in range(60, H - 56, 56):
        draw.ellipse([(gx - 1, gy - 1), (gx + 1, gy + 1)], fill=dot_c)
    draw.ellipse([(W - 220, -120), (W + 120, 220)], outline=glow_c, width=2)
    draw.ellipse([(-140, H - 220), (180, H + 100)], outline=glow_c, width=2)
  return img


def _create_gradient_slide(W, H, top_rgb, bot_rgb, accent_rgb, is_cartoon=False, theme_name=None):
  resolved_theme = theme_name or ("storybook" if is_cartoon else "studio")
  img = render_themed_background(W, H, top_rgb, bot_rgb, accent_rgb, theme_name=resolved_theme).copy()
  return img, ImageDraw.Draw(img)


def draw_cartoon_mascot(draw, cx, cy, r, accent_rgb, soft_rgb, mood=0, img=None, char_type="hero", pose=0):
  moods = ("happy", "explaining", "excited", "thinking", "pointing")
  mood_name = mood if isinstance(mood, str) else moods[int(mood) % len(moods)]
  if img is not None:
    paste_character(img, cx, cy, max(48, int(r * 2.2)), char_type, mood_name, accent_rgb, soft_rgb, pose=pose)
    return
  draw.ellipse([(cx - r - 4, cy - r - 4), (cx + r + 4, cy + r + 4)], fill=soft_rgb, outline=accent_rgb, width=3)
  face_r = int(r * 0.72)
  draw.ellipse([(cx - face_r, cy - face_r), (cx + face_r, cy + face_r)], fill=accent_rgb)


def resolve_slide_character(character, mode_key, slide_idx):
  if character == "none":
    return "none"
  if isinstance(character, str) and character.startswith(CUSTOM_AVATAR_PREFIX):
    custom_p = character[len(CUSTOM_AVATAR_PREFIX) :]
    if custom_p and os.path.isfile(custom_p):
      return character
  if character in CHARACTER_PROFILES:
    return character
  defaults = {
      "cartoon": "hero",
      "cinema": "none",
      "educational": "teacher",
      "course": "teacher" if slide_idx % 2 == 1 else "robot",
      "tips": "robot",
      "shorts": "hero",
  }
  return defaults.get(mode_key, "teacher")


def _resolve_active_mood(base_mood, visible_bullets, show_tip, has_tip):
  if show_tip and has_tip:
    return "happy"
  if visible_bullets == 1:
    return "pointing"
  if visible_bullets == 2:
    return base_mood if base_mood in ("thinking", "explaining", "excited") else "explaining"
  return base_mood or "explaining"


def draw_intro_outro_slide(
    course_title,
    lesson_title,
    lesson_num,
    total_lessons,
    out_img,
    mode="intro",
    is_ar=None,
    canvas_size=(1280, 720),
    content_mode="كورس احترافي (Course)",
    enable_characters=True,
    stage="full",
    character_override=None,
):
  W, H = canvas_size
  is_vertical = H > W
  mode_cfg = CONTENT_MODES.get(content_mode, CONTENT_MODES["كورس احترافي (Course)"])
  mode_key = mode_cfg["key"]
  is_cartoon = mode_key == "cartoon"
  is_cinema = mode_key == "cinema"
  pal = SLIDE_PALETTES[(max(1, lesson_num) - 1) % len(SLIDE_PALETTES)]
  img, draw = _create_gradient_slide(
      W, H, pal["bg_top"], pal["bg_bot"], pal["accent"], is_cartoon=is_cartoon
  )

  if is_cinema and not is_vertical:
    bar_h = 68
    draw.rectangle([(0, 0), (W, bar_h)], fill=(4, 6, 12))
    draw.rectangle([(0, H - bar_h), (W, H)], fill=(4, 6, 12))
    draw.line([(0, bar_h), (W, bar_h)], fill=pal["accent"], width=1)
    draw.line([(0, H - bar_h), (W, H - bar_h)], fill=pal["accent"], width=1)
  else:
    pad = 28 if is_vertical else 34
    draw.rounded_rectangle([(pad, pad), (W - pad, H - pad)], radius=24, outline=pal["accent"], width=3)
    draw.rounded_rectangle([(pad + 14, pad + 14), (W - pad - 14, H - pad - 14)], radius=18, outline=pal["card_border"], width=1)

  t_font, b_font, m_font = get_fonts(
      title_size=42 if is_vertical else 44,
      body_size=28 if is_vertical else 30,
      meta_size=22,
  )
  ar = is_arabic(lesson_title) if is_ar is None else is_ar
  clean_course_title = course_title.replace("_", " ").strip()
  title_lines = wrap_text_by_width(
      draw, lesson_title, t_font, W - (110 if is_vertical else 200), rtl=ar
  )[: (3 if is_vertical else 2)]

  intro_char = (
      resolve_slide_character(character_override or "auto", mode_key, lesson_num)
      if enable_characters
      else "none"
  )
  show_actor = intro_char != "none"
  if show_actor:
    paste_character(
        img,
        W // 2,
        int(H * (0.20 if is_vertical else 0.18)),
        118 if is_vertical else 128,
        intro_char,
        "excited" if stage == "enter" else "happy",
        pal["accent"],
        pal["accent_soft"],
        pose=2 if stage == "enter" else 1,
    )

  if mode == "intro":
    mode_lbl = mode_cfg["badge_ar"] if ar else mode_cfg["badge_en"]
    badge = (
        f"{mode_lbl}  •  {lesson_num} من {total_lessons}"
        if ar
        else f"{mode_lbl}  •  {lesson_num} of {total_lessons}"
    )
    badge_y = int(H * (0.31 if is_vertical else (0.32 if show_actor else 0.22)))
    _, _, bw, bh, _, by0 = measure_text(draw, badge, m_font, rtl=ar)
    pill_h = bh + 18
    draw.rounded_rectangle(
        [(W // 2 - bw // 2 - 28, badge_y), (W // 2 + bw // 2 + 28, badge_y + pill_h)],
        radius=18,
        fill=pal["accent_soft"],
        outline=pal["accent"],
        width=2,
    )
    draw_text_aligned(
        draw,
        W / 2,
        badge_y + (pill_h - bh) / 2 - by0,
        badge,
        m_font,
        pal["tip_text"],
        align="center",
        rtl=ar,
    )
    if stage != "enter":
      course_y = badge_y + pill_h + 26
      course_lines = wrap_text_by_width(draw, clean_course_title, b_font, W - 120, rtl=is_arabic(clean_course_title))[:2]
      for cl in course_lines:
        draw_centered_text(draw, cl, course_y, b_font, (186, 198, 214), W)
        course_y += 42
      line_y = course_y + 12
      draw.line([(W // 2 - 130, line_y), (W // 2 + 130, line_y)], fill=pal["accent"], width=3)
      ty = line_y + 26
      for line in title_lines:
        draw_centered_text(draw, line, ty, t_font, pal["accent"], W, rtl=ar)
        ty += 58
  else:
    end_title = "نهاية الفيديو — أحسنت المتابعة!" if ar else "Video Complete — Great Job!"
    next_msg = "انتقل إلى الفيديو التالي لاستكمال السلسلة" if ar else "Proceed to the next video to continue the playlist"
    base_y = int(H * (0.36 if is_vertical else (0.35 if show_actor else 0.34)))
    for el in wrap_text_by_width(draw, end_title, t_font, W - 120, rtl=ar)[:2]:
      draw_centered_text(draw, el, base_y, t_font, pal["accent"], W, rtl=ar)
      base_y += 58
    if stage != "enter":
      draw.line([(W // 2 - 140, base_y + 12), (W // 2 + 140, base_y + 12)], fill=pal["accent"], width=3)
      msg_y = base_y + 38
      for ml in wrap_text_by_width(draw, next_msg, b_font, W - 120, rtl=ar)[:2]:
        draw_centered_text(draw, ml, msg_y, b_font, (226, 232, 240), W, rtl=ar)
        msg_y += 44
      draw_centered_text(draw, clean_course_title, msg_y + 32, m_font, (148, 163, 184), W)

  img.save(out_img)


def _fit_bullets_font_and_step(draw, bullets, max_text_w, avail_h, ar, is_vertical, default_font, default_step):
  """Shrink body font dynamically when bullets would otherwise overflow the card."""
  base_sz = 25 if is_vertical else 24
  for delta, step_delta in ((0, 0), (-3, -4), (-5, -7)):
    if delta == 0:
      fnt, step = default_font, default_step
    else:
      _, fnt, _ = get_fonts(title_size=34, body_size=max(16, base_sz + delta), meta_size=18)
      step = max(24, default_step + step_delta)
    est_h = 24
    for b in bullets:
      lines = wrap_text_by_width(draw, b, fnt, max_text_w, rtl=is_arabic(b) or ar)
      est_h += max(42, len(lines) * step + 12) + 14
    if est_h <= avail_h:
      return fnt, step
  return fnt, step


def _render_cards_or_steps(
    draw,
    bullets,
    shown_count,
    visible_bullets,
    show_tip,
    has_tip,
    card_box,
    pal,
    b_font,
    m_font,
    ar,
    is_vertical,
    as_steps=False,
):
  card_left, card_top, card_right, card_bottom = card_box
  y = card_top + (24 if is_vertical else 20)
  line_step = 38 if is_vertical else 34
  max_text_w = (card_right - card_left) - (94 if is_vertical else 112)
  b_font, line_step = _fit_bullets_font_and_step(
      draw, bullets[:shown_count], max_text_w, card_bottom - card_top - 10, ar, is_vertical, b_font, line_step
  )
  badge_centers = []

  for b_idx, bullet in enumerate(bullets[:shown_count]):
    if y > card_bottom - 48:
      break
    is_active = (visible_bullets is not None) and (b_idx == shown_count - 1) and (not show_tip or not has_tip)
    line_ar = is_arabic(bullet) or ar
    lines = wrap_text_by_width(draw, bullet, b_font, max_text_w, rtl=line_ar)
    row_h = max(54, len(lines) * line_step + 18)
    if y + row_h > card_bottom - 6:
      break

    row_fill = pal["accent_soft"] if is_active else pal["card_bg"]
    row_outline = pal["accent"] if is_active else pal["card_border"]
    draw.rounded_rectangle(
        [(card_left + 10, y - 2), (card_right - 10, y + row_h - 2)],
        radius=14,
        fill=(6, 10, 20),
    )
    draw.rounded_rectangle(
        [(card_left + 6, y - 6), (card_right - 14, y + row_h - 6)],
        radius=14,
        fill=row_fill,
        outline=row_outline,
        width=2 if is_active else 1,
    )
    if is_active:
      bar_x = (card_right - 20) if line_ar else (card_left + 10)
      draw.rounded_rectangle(
          [(bar_x, y + 4), (bar_x + 4, y + row_h - 16)],
          radius=2,
          fill=pal["accent"],
      )

    num_str = str(b_idx + 1)
    num_x = (card_right - 56) if line_ar else (card_left + 22)
    badge_centers.append((num_x + 14, y + 5, y + 33))
    draw.rounded_rectangle(
        [(num_x, y + 5), (num_x + 28, y + 33)],
        radius=14 if as_steps else 8,
        fill=pal["accent"] if is_active else pal["accent_soft"],
        outline=pal["accent"],
        width=1,
    )
    _, _, _, nh, _, ny0 = measure_text(draw, num_str, m_font, rtl=False)
    draw_text_aligned(
        draw,
        num_x + 14,
        (y + 5) + (28 - nh) / 2 - ny0,
        num_str,
        m_font,
        (10, 15, 28) if is_active else pal["tip_text"],
        align="center",
        rtl=False,
    )

    txt_color = (255, 255, 255) if is_active else (226, 232, 240)
    ty_row = y + 4
    for line in lines:
      draw_text_aligned(
          draw,
          card_right - 72 if line_ar else card_left + 66,
          ty_row,
          line,
          b_font,
          txt_color,
          align="right" if line_ar else "left",
          rtl=line_ar,
      )
      ty_row += line_step
    y += row_h + (16 if is_vertical else 12)

  if as_steps and len(badge_centers) >= 2:
    for (cx1, _, yb1), (cx2, yt2, _) in zip(badge_centers, badge_centers[1:]):
      if abs(cx1 - cx2) < 8 and yt2 > yb1 + 4:
        draw.line([(cx1, yb1 + 2), (cx2, yt2 - 3)], fill=pal["accent"], width=2)
        draw.polygon([(cx2, yt2 - 1), (cx2 - 5, yt2 - 8), (cx2 + 5, yt2 - 8)], fill=pal["accent"])


def _render_comparison_layout(
    draw, bullets, shown_count, visible_bullets, show_tip, has_tip, card_box, pal, b_font, m_font, ar, is_vertical
):
  card_left, card_top, card_right, card_bottom = card_box
  items = bullets[:shown_count]
  pad, gap = 18, 16
  alt_accent = (251, 191, 36) if pal["accent"] != (251, 191, 36) else (56, 189, 248)

  if is_vertical:
    col_w = (card_right - card_left) - pad * 2
    row_slot_h = max(92, ((card_bottom - card_top) - pad * 2 - gap * max(0, len(items) - 1)) // max(1, len(items)))
    for b_idx, bullet in enumerate(items):
      is_active = (visible_bullets is not None) and (b_idx == shown_count - 1) and (not show_tip or not has_tip)
      col_c = pal["accent"] if b_idx % 2 == 0 else alt_accent
      bx1, bx2 = card_left + pad, card_left + pad + col_w
      by1 = card_top + pad + b_idx * (row_slot_h + gap)
      by2 = min(card_bottom - 10, by1 + row_slot_h)
      if by2 - by1 < 54:
        break
      draw.rounded_rectangle([(bx1, by1), (bx2, by2)], radius=14, fill=pal["accent_soft"] if is_active else pal["bg_top"], outline=col_c, width=2 if is_active else 1)
      line_ar = is_arabic(bullet) or ar
      lines = wrap_text_by_width(draw, bullet, b_font, col_w - 32, rtl=line_ar)[:3]
      ty = by1 + 14
      for line in lines:
        draw_text_aligned(draw, bx2 - 16 if line_ar else bx1 + 16, ty, line, b_font, (255, 255, 255) if is_active else (226, 232, 240), align="right" if line_ar else "left", rtl=line_ar)
        ty += 34
    return

  mid = (len(bullets) + 1) // 2
  groups = [bullets[:mid], bullets[mid:]]
  col_w = ((card_right - card_left) - pad * 2 - gap) // 2
  col_y1, col_y2 = card_top + pad, card_bottom - pad

  for c_idx, grp in enumerate(groups):
    col_c = pal["accent"] if c_idx == 0 else alt_accent
    cx1 = card_left + pad + c_idx * (col_w + gap)
    cx2 = cx1 + col_w
    draw.rounded_rectangle([(cx1, col_y1), (cx2, col_y2)], radius=14, fill=pal["bg_top"], outline=col_c, width=2)
    hdr_lbl = f"المحور {c_idx + 1}" if ar else f"Point {c_idx + 1}"
    draw.rounded_rectangle([(cx1 + 14, col_y1 + 12), (cx2 - 14, col_y1 + 44)], radius=10, fill=pal["accent_soft"])
    draw_text_aligned(draw, (cx1 + cx2) / 2, col_y1 + 17, hdr_lbl, m_font, col_c, align="center", rtl=ar)
    y = col_y1 + 58
    for item_offset, bullet in enumerate(grp):
      global_idx = item_offset if c_idx == 0 else (mid + item_offset)
      if global_idx >= shown_count or y > col_y2 - 36:
        continue
      is_active = (visible_bullets is not None) and (global_idx == shown_count - 1) and (not show_tip or not has_tip)
      line_ar = is_arabic(bullet) or ar
      lines = wrap_text_by_width(draw, bullet, b_font, col_w - 34, rtl=line_ar)
      for line in lines:
        if y > col_y2 - 28:
          break
        draw_text_aligned(draw, cx2 - 16 if line_ar else cx1 + 16, y, line, b_font, (255, 255, 255) if is_active else (226, 232, 240), align="right" if line_ar else "left", rtl=line_ar)
        y += 32
      y += 14


def _render_dialogue_layout(
    img, draw, bullets, shown_count, visible_bullets, show_tip, has_tip, card_box, pal, b_font, ar, is_vertical, main_char, mood,
    skip_actor_overlay=False,
):
  card_left, card_top, card_right, card_bottom = card_box
  partner_char = "student" if main_char != "student" else "robot"
  avatar_size = 64 if is_vertical else 72
  y = card_top + 18
  line_step = 34 if is_vertical else 32
  alt_accent = (251, 191, 36) if pal["accent"] != (251, 191, 36) else (52, 211, 153)
  dialogue_actors = []

  for b_idx, bullet in enumerate(bullets[:shown_count]):
    if y > card_bottom - 68:
      break
    is_active = (visible_bullets is not None) and (b_idx == shown_count - 1) and (not show_tip or not has_tip)
    speaker_right = (b_idx % 2 == 0) if ar else (b_idx % 2 == 1)
    sp_char = main_char if b_idx % 2 == 0 else partner_char
    sp_accent = pal["accent"] if b_idx % 2 == 0 else alt_accent
    sp_mood = mood if is_active else ("happy" if b_idx % 2 == 0 else "explaining")

    avail_w = (card_right - card_left) - avatar_size - 72
    line_ar = is_arabic(bullet) or ar
    lines = wrap_text_by_width(draw, bullet, b_font, avail_w - 32, rtl=line_ar)
    bub_h = max(avatar_size + 6, len(lines) * line_step + 24)
    if y + bub_h > card_bottom - 8:
      break

    if speaker_right:
      av_cx = card_right - 18 - avatar_size // 2
      bx2 = av_cx - avatar_size // 2 - 18
      bx1 = card_left + 22
      tail_pts = [(bx2 - 1, y + 26), (bx2 + 13, y + 32), (bx2 - 1, y + 40)]
    else:
      av_cx = card_left + 18 + avatar_size // 2
      bx1 = av_cx + avatar_size // 2 + 18
      bx2 = card_right - 22
      tail_pts = [(bx1 + 1, y + 26), (bx1 - 13, y + 32), (bx1 + 1, y + 40)]

    sp_size = int(avatar_size * (1.14 if is_active else 1.0))
    sp_pose = 1 if is_active else 0
    actor_spec = (
        av_cx,
        y + avatar_size // 2 + 2,
        sp_size,
        sp_char if sp_char != "none" else "hero",
        sp_mood,
        sp_accent,
        pal["accent_soft"],
        speaker_right,
        sp_pose,
    )
    dialogue_actors.append(actor_spec)
    if not skip_actor_overlay:
      paste_character(img, *actor_spec)
    bub_fill = pal["accent_soft"] if is_active else pal["bg_top"]
    draw.rounded_rectangle([(bx1, y), (bx2, y + bub_h)], radius=16, fill=bub_fill, outline=sp_accent, width=2 if is_active else 1)
    draw.polygon(tail_pts, fill=bub_fill, outline=sp_accent)

    ty = y + 12
    for line in lines:
      draw_text_aligned(draw, bx2 - 16 if line_ar else bx1 + 16, ty, line, b_font, (255, 255, 255) if is_active else (226, 232, 240), align="right" if line_ar else "left", rtl=line_ar)
      ty += line_step
    y += bub_h + 14

  return dialogue_actors


def _draw_cinema_slide(
    lesson_title,
    slide_title,
    bullets,
    illus_path,
    out_img,
    slide_idx,
    total_slides,
    ar,
    pro_tip,
    lesson_num,
    visible_bullets,
    show_tip,
    W,
    H,
    pal,
    mode_cfg,
    character="none",
    mood="explaining",
    skip_actor_overlay=False,
):
  """Render widescreen atmospheric cinema scene with letterbox bars & dramatic narration card."""
  is_vertical = H > W
  if illus_path and os.path.exists(illus_path):
    try:
      img = prepare_cinema_backdrop(illus_path, W, H).copy()
      draw = ImageDraw.Draw(img)
    except Exception:
      img, draw = _create_gradient_slide(W, H, pal["bg_top"], pal["bg_bot"], pal["accent"], is_cartoon=False)
  else:
    img, draw = _create_gradient_slide(W, H, pal["bg_top"], pal["bg_bot"], pal["accent"], is_cartoon=False)

  t_font, b_font, m_font = get_fonts(
      title_size=34 if is_vertical else 38,
      body_size=26 if is_vertical else 26,
      meta_size=18,
  )
  bar_h = 44 if not is_vertical else 36
  draw.rectangle([(0, 0), (W, bar_h)], fill=(5, 7, 14))
  draw.rectangle([(0, H - bar_h), (W, H)], fill=(5, 7, 14))
  draw.rectangle([(0, 0), (int(W * (slide_idx / max(1, total_slides))), 4)], fill=pal["accent"])

  margin_x = 40 if is_vertical else 68
  scene_lbl = f"{mode_cfg['badge_ar'] if ar else mode_cfg['badge_en']} {lesson_num or ''} • {slide_idx}/{total_slides}".strip()
  draw_text_aligned(draw, margin_x if not ar else W - margin_x, 12 if not is_vertical else 8, scene_lbl, m_font, pal["tip_text"], align="right" if ar else "left", rtl=ar)
  draw_text_aligned(draw, W - margin_x if not ar else margin_x, H - bar_h + 10, lesson_title, m_font, (148, 163, 184), align="left" if ar else "right", rtl=ar)

  # Compact translucent frosted glass panel in lower third so full-bleed imagery breathes
  shown_count = len(bullets) if visible_bullets is None else min(len(bullets), visible_bullets)
  active_text = " ".join(bullets[max(0, shown_count - 1):shown_count]) if bullets else slide_title
  panel_h = 220 if is_vertical else 174
  panel_top = H - bar_h - panel_h - 14
  panel_bot = H - bar_h - 14
  glass = Image.new("RGBA", (W, H), (0, 0, 0, 0))
  gd = ImageDraw.Draw(glass)
  gd.rounded_rectangle(
      [(margin_x, panel_top), (W - margin_x, panel_bot)],
      radius=18,
      fill=(8, 13, 26, 200),
      outline=pal["accent"] + (210,),
      width=2,
  )
  img = Image.alpha_composite(img.convert("RGBA"), glass).convert("RGB")
  draw = ImageDraw.Draw(img)

  title_lines = wrap_text_by_width(draw, slide_title, t_font, W - margin_x * 2 - 48, rtl=ar)[:1]
  y = panel_top + 14
  for tl in title_lines:
    draw_text_aligned(draw, W - margin_x - 24 if ar else margin_x + 24, y, tl, t_font, pal["accent"], align="right" if ar else "left", rtl=ar)
    y += 46

  text_lines = wrap_text_by_width(draw, active_text, b_font, W - margin_x * 2 - 48, rtl=ar)[:2]
  for ln in text_lines:
    draw_text_aligned(draw, W - margin_x - 24 if ar else margin_x + 24, y, ln, b_font, (248, 250, 252), align="right" if ar else "left", rtl=ar)
    y += 36

  if pro_tip and show_tip:
    draw_text_aligned(draw, W / 2, panel_bot - 32, pro_tip.strip(), m_font, pal["tip_text"], align="center", rtl=is_arabic(pro_tip) or ar)

  actor_meta = None
  if character and character != "none":
    av_sz = 96 if is_vertical else 112
    av_x = (margin_x + av_sz // 2) if ar else (W - margin_x - av_sz // 2)
    av_y = bar_h + av_sz // 2 + 16
    pose = (visible_bullets or 1) % 3
    actor_meta = (
        av_x, av_y, av_sz, character, mood or "explaining", pal["accent"], pal["accent_soft"], False, pose
    )
    if not skip_actor_overlay:
      paste_character(img, *actor_meta)

  img.save(out_img)
  return actor_meta


def _vertical_safe_bottom_pad(H: int, is_vertical: bool) -> int:
  """Reserve clean bottom margin for karaoke captions and TikTok/Reels platform HUD on tall vertical frames."""
  if is_vertical and H >= 900:
    return int(H * 0.21)
  return max(54, min(72, int(H * 0.14)))


@lru_cache(maxsize=16)
def _build_slide_chrome_cached(
    lesson_title,
    slide_title,
    illus_path,
    illus_mtime,
    slide_idx,
    total_slides,
    ar,
    has_tip,
    lesson_num,
    p_idx,
    canvas_size,
    content_mode,
    norm_layout,
    character,
    diagram_json,
    bg_theme,
):
  """Build and cache static slide chrome shared across all bullet-reveal frames."""
  W, H = canvas_size
  is_vertical = H > W
  mode_cfg = CONTENT_MODES.get(content_mode, CONTENT_MODES["كورس احترافي (Course)"])
  mode_key = mode_cfg["key"]
  is_cartoon = mode_key == "cartoon"
  pal = SLIDE_PALETTES[p_idx % len(SLIDE_PALETTES)]
  diagram = json.loads(diagram_json) if diagram_json else None

  img, draw = _create_gradient_slide(
      W, H, pal["bg_top"], pal["bg_bot"], pal["accent"], is_cartoon=is_cartoon, theme_name=bg_theme
  )
  draw.rectangle([(0, 0), (W, 8)], fill=(30, 41, 59))
  draw.rectangle([(0, 0), (int(W * (slide_idx / max(total_slides, 1))), 8)], fill=pal["accent"])
  draw.rectangle([(0, H - 54), (W, H)], fill=(10, 16, 30))

  t_font, b_font, m_font = get_fonts(
      title_size=34 if is_vertical else 35,
      body_size=25 if is_vertical else 24,
      meta_size=18,
  )
  has_img = bool(illus_path and os.path.exists(illus_path))
  has_diagram = isinstance(diagram, dict) and bool(diagram.get("diagram_type"))
  has_visual_panel = has_img or has_diagram
  resolved_char = resolve_slide_character(character, mode_key, slide_idx)
  is_custom_avatar = isinstance(resolved_char, str) and resolved_char.startswith(CUSTOM_AVATAR_PREFIX)

  mode_lbl = mode_cfg["badge_ar"] if ar else mode_cfg["badge_en"]
  badge_txt = (
      f"{mode_lbl} {lesson_num}  •  {slide_idx}/{total_slides}"
      if lesson_num
      else f"{mode_lbl}  •  {slide_idx}/{total_slides}"
  )
  _, _, bw, bh, _, by0 = measure_text(draw, badge_txt, m_font, rtl=ar)
  pill_h = bh + 18
  is_tall_social = is_vertical and H >= 900
  margin_x = 38 if is_vertical else 60
  card_right_edge = (W - max(margin_x, int(W * 0.13))) if is_tall_social else (W - margin_x)
  if is_vertical:
    bx1 = (W - bw - 28) / 2
    bx2 = bx1 + bw + 28
    badge_y = max(26, int(H * 0.068)) if is_tall_social else 26
  else:
    bx1 = margin_x if ar else W - margin_x - bw - 28
    bx2 = bx1 + bw + 28
    badge_y = 24

  draw.rounded_rectangle([(bx1, badge_y), (bx2, badge_y + pill_h)], radius=14, fill=pal["accent_soft"], outline=pal["accent"], width=1)
  draw_text_aligned(draw, (bx1 + bx2) / 2, badge_y + (pill_h - bh) / 2 - by0, badge_txt, m_font, pal["tip_text"], align="center", rtl=ar)

  title_ink_bot = 0
  if is_vertical:
    ty = badge_y + pill_h + 20
    title_lines = wrap_text_by_width(draw, slide_title, t_font, W - margin_x * 2, rtl=ar)[:3]
    for t_line in title_lines:
      _, _, _, th_l, _, ty0_l = measure_text(draw, t_line, t_font, rtl=ar)
      draw_text_aligned(draw, W / 2, ty, t_line, t_font, pal["accent"], align="center", rtl=ar)
      title_ink_bot = max(title_ink_bot, int(ty + ty0_l + th_l))
      ty += max(46, int(th_l + 16))
  else:
    title_max_w = W - (margin_x * 2 + bw + 44)
    title_lines = wrap_text_by_width(draw, slide_title, t_font, title_max_w, rtl=ar)[:2]
    ty = 26
    for t_line in title_lines:
      _, _, _, th_l, _, ty0_l = measure_text(draw, t_line, t_font, rtl=ar)
      draw_text_aligned(draw, W - margin_x if ar else margin_x, ty, t_line, t_font, pal["accent"], align="right" if ar else "left", rtl=ar)
      title_ink_bot = max(title_ink_bot, int(ty + ty0_l + th_l))
      ty += max(48, int(th_l + 16))

  div_y = max(ty + 8, title_ink_bot + 14)
  if is_vertical:
    draw.line([(W // 2 - 110, div_y), (W // 2 + 110, div_y)], fill=pal["accent"], width=2)
  else:
    dx1 = W - margin_x - 220 if ar else margin_x
    draw.line([(dx1, div_y), (dx1 + 220, div_y)], fill=pal["accent"], width=2)

  tip_block_h = min(116 if is_vertical else 84, max(40, int(H * 0.18))) if has_tip else 0
  base_top = min(max(div_y + 18, 134 if not is_vertical else div_y + 18), max(48, H - tip_block_h - 108))
  safe_bottom_pad = _vertical_safe_bottom_pad(H, is_vertical)
  card_bottom = max(base_top + 44, H - safe_bottom_pad - tip_block_h - (16 if has_tip else 0))

  show_char_stage = (
      (resolved_char != "none")
      and (not has_visual_panel)
      and (norm_layout not in ("comparison", "dialogue"))
  )

  actor_slot = None
  if is_vertical:
    card_top = base_top
    if has_visual_panel:
      img_w, img_h = card_right_edge - margin_x, 250
      try:
        if has_img:
          framed = prepare_framed_image(illus_path, img_w, img_h, pal["accent"])
          img.paste(framed, (margin_x - 8, card_top - 8), framed)
        else:
          diag_im = render_diagram_image(diagram, img_w, img_h, pal, rtl=ar)
          img.paste(diag_im, (margin_x, card_top), diag_im)
        if resolved_char != "none":
          actor_slot = (margin_x + 62, card_top + img_h - 36, 104, False)
        card_top += img_h + 20
      except Exception:
        has_visual_panel = False
    if (not has_visual_panel) and show_char_stage:
      v_actor_sz = min(196, max(126, int(W * 0.20)))
      actor_slot = (W // 2, card_top + v_actor_sz // 2 + 4, v_actor_sz, ar)
      card_top += v_actor_sz + 18
    card_left, card_right = margin_x, card_right_edge
  else:
    card_top = base_top
    card_left, card_right = margin_x, card_right_edge
    if has_visual_panel:
      img_w = min(530, max(120, int(W * 0.43)))
      img_h = min(430, max(96, card_bottom - card_top - 4))
      ix = margin_x if ar else (W - margin_x - img_w)
      iy = card_top + max(0, (card_bottom - card_top - img_h) // 2)
      try:
        if has_img:
          framed = prepare_framed_image(illus_path, img_w, img_h, pal["accent"])
          img.paste(framed, (ix - 8, iy - 8), framed)
        else:
          diag_im = render_diagram_image(diagram, img_w, img_h, pal, rtl=ar)
          img.paste(diag_im, (ix, iy), diag_im)
        if resolved_char != "none":
          badge_cx = (ix + img_w - 32) if ar else (ix + 32)
          actor_slot = (badge_cx, iy + img_h - 28, 124, not ar)
        if ar:
          card_left = ix + img_w + 26
        else:
          card_right = ix - 26
      except Exception:
        has_visual_panel = False

    if (not has_visual_panel) and show_char_stage:
      stage_w = min(244, max(120, int(W * 0.25)))
      sx1 = margin_x if ar else (W - margin_x - stage_w)
      sx2 = sx1 + stage_w
      draw.rounded_rectangle([(sx1 + 4, card_top + 5), (sx2 + 4, card_bottom + 5)], radius=16, fill=(6, 10, 20))
      draw.rounded_rectangle([(sx1, card_top), (sx2, card_bottom)], radius=16, fill=pal["card_bg"], outline=pal["card_border"], width=2)
      stage_cy = (card_top + card_bottom) // 2 - min(18, max(4, (card_bottom - card_top) // 10))
      actor_sz = min(192, max(64, card_bottom - card_top - 48))
      actor_slot = ((sx1 + sx2) // 2, stage_cy, actor_sz, not ar)
      if is_custom_avatar:
        role_lbl = "المقدّم" if ar else "Presenter"
      else:
        role_lbl = (CHAR_LABELS_AR if ar else CHAR_LABELS_EN).get(resolved_char, "")
      if role_lbl and (card_bottom - card_top) >= 90 and (sx2 - sx1) >= 60:
        lbl_y1 = max(card_top + 8, card_bottom - 56)
        lbl_y2 = max(lbl_y1 + 24, card_bottom - 16)
        lbl_x1 = sx1 + min(26, max(8, (sx2 - sx1) // 6))
        lbl_x2 = max(lbl_x1 + 20, sx2 - min(26, max(8, (sx2 - sx1) // 6)))
        draw.rounded_rectangle([(lbl_x1, lbl_y1), (lbl_x2, lbl_y2)], radius=12, fill=pal["accent_soft"], outline=pal["accent"], width=1)
        draw_text_aligned(draw, (sx1 + sx2) / 2, lbl_y1 + 5, role_lbl, m_font, pal["tip_text"], align="center", rtl=ar)
      if ar:
        card_left = sx2 + 24
      else:
        card_right = sx1 - 24

  card_right = max(card_left + 80, card_right)
  if norm_layout in ("comparison", "dialogue"):
    draw.rounded_rectangle([(card_left + 4, card_top + 5), (card_right + 4, card_bottom + 5)], radius=16, fill=(6, 10, 20))
    draw.rounded_rectangle([(card_left, card_top), (card_right, card_bottom)], radius=16, fill=pal["card_bg"], outline=pal["card_border"], width=2)
    stripe_x = (card_right - 6) if ar else (card_left + 2)
    draw.rounded_rectangle([(stripe_x, card_top + 16), (stripe_x + 4, max(card_top + 20, card_bottom - 16))], radius=2, fill=pal["accent"])

  if not is_tall_social:
    footer_txt = f"{lesson_title}   |   {slide_idx} من {total_slides}" if ar else f"{lesson_title}   |   {slide_idx} of {total_slides}"
    draw_text_aligned(draw, (W / 2) if is_vertical else (W - margin_x if ar else margin_x), H - 40, footer_txt, m_font, (148, 163, 184), align="center" if is_vertical else ("right" if ar else "left"), rtl=ar)

  return img, (card_left, card_top, card_right, card_bottom), resolved_char, actor_slot


def draw_content_slide(
    lesson_title,
    slide_title,
    bullets,
    illus_path,
    out_img,
    slide_idx,
    total_slides,
    is_ar=None,
    pro_tip="",
    lesson_num=None,
    visible_bullets=None,
    show_tip=True,
    palette_idx=None,
    canvas_size=(1280, 720),
    content_mode="كورس احترافي (Course)",
    layout="cards",
    character="auto",
    mood="explaining",
    skip_actor_overlay=False,
    diagram=None,
    background_theme="auto",
    shot_type="auto",
):
  """Render a complete slide (reusing cached chrome across bullet reveal frames)."""
  W, H = canvas_size
  is_vertical = H > W
  mode_cfg = CONTENT_MODES.get(content_mode, CONTENT_MODES["كورس احترافي (Course)"])
  mode_key = mode_cfg["key"]
  p_idx = ((lesson_num or 1) + slide_idx - 2) if palette_idx is None else palette_idx
  pal = SLIDE_PALETTES[p_idx % len(SLIDE_PALETTES)]
  ar = (
      is_arabic(slide_title) or any(is_arabic(b) for b in bullets)
      if is_ar is None
      else is_ar
  )
  norm_layout = layout if layout in ("cards", "steps", "comparison", "dialogue", "cinema") else "cards"
  if norm_layout == "comparison" and len(bullets) < 2:
    norm_layout = "cards"

  use_fullbleed = (
      norm_layout == "cinema"
      or (shot_type == "broll_fullscreen" and norm_layout not in ("comparison", "dialogue") and not isinstance(diagram, dict))
  )
  if use_fullbleed:
    active_mood = _resolve_active_mood(mood, visible_bullets, show_tip, bool(pro_tip and str(pro_tip).strip()))
    return _draw_cinema_slide(
        lesson_title, slide_title, bullets, illus_path, out_img, slide_idx, total_slides,
        ar, pro_tip, lesson_num, visible_bullets, show_tip, W, H, pal, mode_cfg,
        character=resolve_slide_character(character, mode_key, slide_idx),
        mood=active_mood,
        skip_actor_overlay=skip_actor_overlay,
    )

  bg_theme = resolve_background_theme(mode_key, slide_title, explicit_theme=background_theme)
  has_tip = bool(pro_tip and str(pro_tip).strip())
  illus_mtime = int(os.path.getmtime(illus_path)) if (illus_path and os.path.exists(illus_path)) else 0
  diag_json = json.dumps(diagram, sort_keys=True, ensure_ascii=False) if isinstance(diagram, dict) else ""

  base_img, card_box, resolved_char, actor_slot = _build_slide_chrome_cached(
      lesson_title,
      slide_title,
      illus_path or "",
      illus_mtime,
      slide_idx,
      total_slides,
      ar,
      has_tip,
      lesson_num,
      p_idx,
      tuple(canvas_size),
      content_mode,
      norm_layout,
      character,
      diag_json,
      bg_theme,
  )
  img = base_img.copy()
  draw = ImageDraw.Draw(img)
  _, b_font, m_font = get_fonts(
      title_size=34 if is_vertical else 35,
      body_size=25 if is_vertical else 24,
      meta_size=18,
  )

  active_mood = _resolve_active_mood(mood, visible_bullets, show_tip, has_tip)
  actor_pose = (visible_bullets or 1) % 3
  actor_overlay_meta = None
  if actor_slot is not None and resolved_char != "none":
    ax, ay, asz, aflip = actor_slot
    actor_overlay_meta = (
        ax, ay, asz, resolved_char, active_mood, pal["accent"], pal["accent_soft"], aflip, actor_pose
    )
    if not skip_actor_overlay:
      paste_character(img, *actor_overlay_meta)

  card_left, card_top, card_right, card_bottom = card_box
  shown_count = len(bullets) if visible_bullets is None else min(len(bullets), visible_bullets)
  if norm_layout == "dialogue":
    dialogue_actors = _render_dialogue_layout(
        img, draw, bullets, shown_count, visible_bullets, show_tip, has_tip,
        card_box, pal, b_font, ar, is_vertical, resolved_char, active_mood,
        skip_actor_overlay=skip_actor_overlay,
    )
    if dialogue_actors and resolved_char != "none":
      actor_overlay_meta = {"kind": "dialogue", "actors": dialogue_actors}
  elif norm_layout == "comparison":
    _render_comparison_layout(
        draw, bullets, shown_count, visible_bullets, show_tip, has_tip,
        card_box, pal, b_font, m_font, ar, is_vertical
    )
  else:
    _render_cards_or_steps(
        draw, bullets, shown_count, visible_bullets, show_tip, has_tip,
        card_box, pal, b_font, m_font, ar, is_vertical, as_steps=(norm_layout == "steps")
    )

  if has_tip and show_tip:
    safe_bottom_pad = _vertical_safe_bottom_pad(H, is_vertical)
    is_tall_social = is_vertical and H >= 900
    tip_block_h = min(116 if is_vertical else 84, max(40, int(H * 0.18)))
    tip_top = min(card_bottom + 10, max(card_top + 20, H - safe_bottom_pad - tip_block_h))
    tip_bottom = min(H - safe_bottom_pad + 6 if is_tall_social else H - 62, tip_top + max(58, tip_block_h))
    tip_bottom = max(tip_top + 30, tip_bottom)
    tip_ar = is_arabic(pro_tip) or ar
    draw.rounded_rectangle([(card_left, tip_top), (card_right, tip_bottom)], radius=12, fill=pal["tip_bg"], outline=pal["accent"], width=2)
    tip_prefix = mode_cfg["tip_ar"] if tip_ar else mode_cfg["tip_en"]
    tip_lines = wrap_text_by_width(draw, f"{tip_prefix}{pro_tip.strip()}", m_font, (card_right - card_left) - 48, rtl=tip_ar)[: (3 if is_vertical else 2)]
    tip_y = tip_top + 14
    for t_line in tip_lines:
      draw_text_aligned(draw, card_right - 22 if tip_ar else card_left + 22, tip_y, t_line, m_font, pal["tip_text"], align="right" if tip_ar else "left", rtl=tip_ar)
      tip_y += 28

  img.save(out_img)
  return actor_overlay_meta


def render_floating_badge_rgba(
    text: str,
    accent_rgb=(56, 189, 248),
    bg_rgb=(16, 27, 52),
    text_rgb=(248, 250, 252),
    rtl: Optional[bool] = None,
    width: int = 340,
    height: int = 56,
) -> Image.Image:
  """Render a crisp transparent RGBA callout pill layer for animated keyframe compositing."""
  w, h = max(120, int(width)), max(36, int(height))
  im = Image.new("RGBA", (w, h), (0, 0, 0, 0))
  draw = ImageDraw.Draw(im)
  draw.rounded_rectangle([(2, 2), (w - 3, h - 3)], radius=16, fill=tuple(bg_rgb) + (235,), outline=tuple(accent_rgb) + (255,), width=2)
  is_rtl = is_arabic(text) if rtl is None else bool(rtl)
  _, _, m_font = get_fonts(24, 20, max(16, int(h * 0.36)))
  draw_text_aligned(draw, w // 2, max(6, int(h * 0.24)), str(text or "").strip(), m_font, tuple(text_rgb) + (255,), align="center", rtl=is_rtl)
  return im


def render_watermark_rgba(
    text: str,
    accent_rgb=(56, 189, 248),
    rtl: Optional[bool] = None,
    width: int = 210,
    height: int = 34,
) -> Image.Image:
  """Render a subtle semi-transparent channel watermark pill for corner overlay."""
  w, h = max(96, int(width)), max(26, int(height))
  im = Image.new("RGBA", (w, h), (0, 0, 0, 0))
  draw = ImageDraw.Draw(im)
  draw.rounded_rectangle([(1, 1), (w - 2, h - 2)], radius=h // 2, fill=(10, 15, 28, 155), outline=tuple(accent_rgb) + (165,), width=1)
  is_rtl = is_arabic(text) if rtl is None else bool(rtl)
  _, _, m_font = get_fonts(20, 16, max(13, int(h * 0.44)))
  draw_text_aligned(draw, w // 2, max(4, int(h * 0.22)), str(text or "").strip()[:28], m_font, (241, 245, 249, 225), align="center", rtl=is_rtl)
  return im
