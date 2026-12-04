"""Crisp Vector UI Overlay Renderer using resvg-py (Lower-Thirds, Glass Cards, Kinetic Pills)."""

from functools import lru_cache
from html import escape
from io import BytesIO
from typing import Tuple

from PIL import Image, ImageDraw

from visuals.text_bidi import draw_text_aligned, get_fonts, is_arabic

try:
  import resvg_py
  HAS_RESVG = True
except ImportError:
  HAS_RESVG = False


def _rgb_hex(rgb: Tuple[int, int, int]) -> str:
  return f"#{int(rgb[0]):02x}{int(rgb[1]):02x}{int(rgb[2]):02x}"


@lru_cache(maxsize=64)
def render_lower_third_rgba(
    title: str,
    subtitle: str = "",
    accent_rgb: Tuple[int, int, int] = (56, 189, 248),
    width: int = 560,
    height: int = 96,
    rtl: bool = True,
    card_style: str = "glass",
) -> Image.Image:
  """Render a crisp broadcast lower-third nameplate RGBA layer."""
  w, h = max(240, int(width)), max(64, int(height))
  c_acc = _rgb_hex(accent_rgb)
  bg_op = "0.82" if card_style == "glass" else "0.94"
  bar_x = w - 12 if rtl else 4

  if HAS_RESVG:
    svg_bg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">'
        f'<defs><linearGradient id="lt_bg" x1="0" y1="0" x2="1" y2="1">'
        f'<stop offset="0%" stop-color="#0a1224" stop-opacity="{bg_op}"/>'
        f'<stop offset="100%" stop-color="#132240" stop-opacity="{bg_op}"/>'
        f'</linearGradient></defs>'
        f'<rect x="2" y="2" width="{w - 4}" height="{h - 4}" rx="16" fill="url(#lt_bg)" stroke="{c_acc}" stroke-opacity="0.7" stroke-width="2"/>'
        f'<rect x="{bar_x}" y="14" width="6" height="{h - 28}" rx="3" fill="{c_acc}"/>'
        f'</svg>'
    )
    try:
      png_bytes = resvg_py.svg_to_bytes(svg_string=svg_bg, width=w, height=h)
      canvas = Image.open(BytesIO(png_bytes)).convert("RGBA")
    except Exception:
      canvas = Image.new("RGBA", (w, h), (12, 20, 38, 220))
  else:
    canvas = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(canvas)
    d.rounded_rectangle([(2, 2), (w - 3, h - 3)], radius=16, fill=(12, 20, 38, 224), outline=accent_rgb + (210,), width=2)
    d.rounded_rectangle([(bar_x, 14), (bar_x + 6, h - 14)], radius=3, fill=accent_rgb + (255,))

  # Use Cairo font via Pillow/python-bidi for reliable Arabic shaping inside SVG/RGBA overlay
  draw = ImageDraw.Draw(canvas)
  t_font, b_font, _ = get_fonts(title_size=max(20, int(h * 0.28)), body_size=max(15, int(h * 0.20)), meta_size=14)
  tx = (w - 28) if rtl else 24
  align = "right" if rtl else "left"
  t_ar = is_arabic(title) or rtl
  draw_text_aligned(draw, tx, int(h * 0.16), title[:48], t_font, (248, 250, 252), align=align, rtl=t_ar)
  if subtitle:
    s_ar = is_arabic(subtitle) or rtl
    draw_text_aligned(draw, tx, int(h * 0.54), subtitle[:64], b_font, accent_rgb, align=align, rtl=s_ar)
  return canvas
