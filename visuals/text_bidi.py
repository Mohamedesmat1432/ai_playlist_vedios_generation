"""Arabic + English Raqm/BiDi typography, font caching, and line wrapping."""

from functools import lru_cache
import os
import re

import arabic_reshaper
from bidi.algorithm import get_display
from PIL import ImageFont, features
import requests

from config import FONT_BOLD_OVERRIDE, FONT_REG_OVERRIDE, FONTS_DIR, get_logger

_LOGGER = get_logger("visuals.text_bidi")

HAS_RAQM = features.check("raqm")
_DEFAULT_BOLD_PATH = os.path.join(FONTS_DIR, "Cairo-Bold.ttf")
_DEFAULT_REG_PATH = os.path.join(FONTS_DIR, "Cairo-Regular.ttf")
FONT_BOLD_PATH = (
    FONT_BOLD_OVERRIDE
    if (FONT_BOLD_OVERRIDE and os.path.exists(FONT_BOLD_OVERRIDE))
    else _DEFAULT_BOLD_PATH
)
FONT_REG_PATH = (
    FONT_REG_OVERRIDE
    if (FONT_REG_OVERRIDE and os.path.exists(FONT_REG_OVERRIDE))
    else _DEFAULT_REG_PATH
)

LRI, PDI, RLM = "\u2066", "\u2069", "\u200F"
_LTR_SPAN_RE = re.compile(
    r"(?:<[/!]?[A-Za-z][^<>]*?>"
    r"|(?<![A-Za-z0-9])[$@]?[A-Za-z0-9]+(?:(?:[ \t]*(?:->|=>|::|[._:/@+-])[ \t]*|[ \t]+)[A-Za-z0-9]+)*(?:\([^\u0600-\u06FF()\n]{0,40}\))?)"
)


def ensure_fonts():
  urls = {
      _DEFAULT_BOLD_PATH: "https://github.com/google/fonts/raw/main/ofl/cairo/Cairo%5Bslnt%2Cwght%5D.ttf",
      _DEFAULT_REG_PATH: "https://github.com/google/fonts/raw/main/ofl/cairo/Cairo%5Bslnt%2Cwght%5D.ttf",
  }
  if FONT_BOLD_OVERRIDE and os.path.exists(FONT_BOLD_OVERRIDE):
    urls.pop(_DEFAULT_BOLD_PATH, None)
  if FONT_REG_OVERRIDE and os.path.exists(FONT_REG_OVERRIDE):
    urls.pop(_DEFAULT_REG_PATH, None)
  for path, url in urls.items():
    if not os.path.exists(path) or os.path.getsize(path) < 10000:
      try:
        with requests.get(url, timeout=15) as r:
          if r.status_code == 200:
            with open(path, "wb") as f:
              f.write(r.content)
      except Exception as err:
        _LOGGER.warning("Could not download default font %s: %s", path, err)


def _apply_font_weight(font_obj, target_weight):
  """Set Weight/Slant axes on variable fonts like Cairo when supported."""
  try:
    axes = font_obj.get_variation_axes()
    if not axes:
      return
    values = []
    for axis in axes:
      name = axis.get("name", b"").decode("utf-8", errors="ignore").lower()
      if "weight" in name:
        lo = axis.get("minimum", 400)
        hi = axis.get("maximum", 700)
        values.append(max(lo, min(hi, target_weight)))
      elif "slant" in name:
        values.append(0)
      else:
        values.append(axis.get("default", 0))
    font_obj.set_variation_by_axes(values)
  except Exception:
    pass


def _supports_arabic_presentation_forms(font_obj):
  """Check if a font contains Arabic Presentation Forms-B glyphs (needed without Raqm)."""
  try:
    notdef = bytes(font_obj.getmask("\uffff"))
    for ch in ("\ufe8d", "\ufead", "\ufe93"):
      if bytes(font_obj.getmask(ch)) == notdef:
        return False
    return True
  except Exception:
    return False


@lru_cache(maxsize=16)
def _load_fonts_cached(title_size, body_size, meta_size, has_bold, has_reg):
  fb_bold = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
  fb_reg = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
  bold_path = FONT_BOLD_PATH if has_bold else fb_bold
  reg_path = FONT_REG_PATH if has_reg else fb_reg
  t_f = ImageFont.truetype(bold_path, title_size)
  b_f = ImageFont.truetype(reg_path, body_size)
  m_f = ImageFont.truetype(reg_path, meta_size)
  _apply_font_weight(t_f, 700)
  _apply_font_weight(b_f, 400)
  _apply_font_weight(m_f, 400)
  if not HAS_RAQM and not _supports_arabic_presentation_forms(t_f):
    if os.path.exists(fb_bold) and os.path.exists(fb_reg):
      t_f = ImageFont.truetype(fb_bold, title_size)
      b_f = ImageFont.truetype(fb_reg, body_size)
      m_f = ImageFont.truetype(fb_reg, meta_size)
  return t_f, b_f, m_f


def get_fonts(title_size=38, body_size=26, meta_size=18):
  try:
    return _load_fonts_cached(
        title_size,
        body_size,
        meta_size,
        os.path.exists(FONT_BOLD_PATH),
        os.path.exists(FONT_REG_PATH),
    )
  except Exception:
    d = ImageFont.load_default()
    return d, d, d


def is_arabic(text):
  return bool(re.search(r"[\u0600-\u06FF]", text or ""))


def isolate_ltr_in_rtl(text):
  """Wrap English/code tokens in Unicode LRI/PDI so mixed spans stay LTR inside RTL."""
  if not text:
    return ""

  def _wrap(match):
    tok = match.group(0)
    if not re.search(r"[A-Za-z]", tok):
      return tok
    return f"{LRI}{tok}{PDI}"

  return _LTR_SPAN_RE.sub(_wrap, text)


def shape_text(text, rtl=None):
  """Prepare text for PIL drawing using Raqm+BiDi isolates or reshaper+BiDi fallback."""
  if not text:
    return ""
  is_rtl = is_arabic(text) if rtl is None else rtl
  if HAS_RAQM:
    return isolate_ltr_in_rtl(text) if is_rtl else text
  if is_rtl:
    return get_display(arabic_reshaper.reshape(text), base_dir="R")
  return text


def measure_text(draw, text, font, rtl=None):
  """Return (prepared_text, direction, width, height, bbox_x0, bbox_y0)."""
  is_rtl = is_arabic(text) if rtl is None else rtl
  prepared = shape_text(text, rtl=is_rtl)
  direction = ("rtl" if is_rtl else "ltr") if HAS_RAQM else None
  bbox_kwargs = {"font": font}
  if direction:
    bbox_kwargs["direction"] = direction
  bbox = draw.textbbox((0, 0), prepared, **bbox_kwargs)
  return prepared, direction, bbox[2] - bbox[0], bbox[3] - bbox[1], bbox[0], bbox[1]


def draw_text_aligned(draw, x_anchor, y, text, font, fill, align="left", rtl=None):
  """Draw text left-aligned, right-aligned, or centered at x_anchor."""
  prepared, direction, w, h, x0, _ = measure_text(draw, text, font, rtl=rtl)
  if align == "right":
    x = x_anchor - w - x0
  elif align == "center":
    x = x_anchor - (w / 2) - x0
  else:
    x = x_anchor - x0
  draw_kwargs = {"fill": fill, "font": font}
  if direction:
    draw_kwargs["direction"] = direction
  draw.text((x, y), prepared, **draw_kwargs)
  return h


def wrap_text_by_width(draw, text, font, max_width_px, rtl=None):
  """Wrap text into lines that fit within max_width_px without splitting <tag ...> tokens."""
  tokens = re.findall(r"<[^<>]+>|\S+", text or "")
  if not tokens:
    return [""]
  lines = []
  current = tokens[0]
  for word in tokens[1:]:
    candidate = f"{current} {word}"
    _, _, w, _, _, _ = measure_text(draw, candidate, font, rtl=rtl)
    if w <= max_width_px:
      current = candidate
    else:
      lines.append(current)
      current = word
  lines.append(current)
  return lines


def draw_centered_text(draw, text, y, font, fill, canvas_w=1280, rtl=None):
  draw_text_aligned(draw, canvas_w / 2, y, text, font, fill, align="center", rtl=rtl)
