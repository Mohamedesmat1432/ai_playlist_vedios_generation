"""Deterministic vector diagram renderer (flowchart, timeline, bar_chart, code_block)."""

from io import BytesIO
from typing import Any, Dict, List

from PIL import Image, ImageDraw

from visuals.text_bidi import draw_text_aligned, get_fonts, is_arabic, wrap_text_by_width

try:
  import resvg_py
  HAS_RESVG = True
except ImportError:
  HAS_RESVG = False


def _rgb_hex(rgb) -> str:
  return f"#{rgb[0]:02x}{rgb[1]:02x}{rgb[2]:02x}"


def _rasterize_svg_or_blank(svg_str: str, w: int, h: int, bg_rgb) -> Image.Image:
  if HAS_RESVG:
    try:
      png_bytes = resvg_py.svg_to_bytes(svg_string=svg_str, width=w, height=h)
      return Image.open(BytesIO(png_bytes)).convert("RGBA")
    except Exception:
      pass
  return Image.new("RGBA", (w, h), bg_rgb + (255,))


def _draw_flowchart(img: Image.Image, draw: ImageDraw.ImageDraw, items: List[Dict[str, Any]], pal, title_font, body_font, rtl: bool) -> None:
  W, H = img.size
  n = max(1, min(len(items), 5))
  top_y = 66
  avail_h = H - top_y - 22
  box_h = min(68, max(44, (avail_h - (n - 1) * 20) // n))
  gap = max(14, (avail_h - n * box_h) // max(1, n))
  bx1, bx2 = 28, W - 28

  for idx, item in enumerate(items[:n]):
    y1 = top_y + idx * (box_h + gap)
    y2 = y1 + box_h
    is_last = idx == n - 1
    draw.rounded_rectangle(
        [(bx1, y1), (bx2, y2)],
        radius=12,
        fill=pal["accent_soft"] if is_last else pal["bg_top"],
        outline=pal["accent"],
        width=2,
    )
    badge_x = (bx2 - 42) if rtl else (bx1 + 14)
    draw.ellipse([(badge_x, y1 + (box_h - 26) // 2), (badge_x + 26, y1 + (box_h + 26) // 2)], fill=pal["accent"])
    draw_text_aligned(draw, badge_x + 13, y1 + (box_h - 20) // 2, str(idx + 1), body_font, (10, 15, 28), align="center", rtl=False)

    lbl = str(item.get("label") or "")
    lbl_ar = is_arabic(lbl) or rtl
    max_tw = (bx2 - bx1) - 88
    lines = wrap_text_by_width(draw, lbl, body_font, max_tw, rtl=lbl_ar)[:1]
    if lines:
      draw_text_aligned(
          draw,
          (bx2 - 54) if lbl_ar else (bx1 + 54),
          y1 + (box_h - 22) // 2,
          lines[0],
          body_font,
          (248, 250, 252),
          align="right" if lbl_ar else "left",
          rtl=lbl_ar,
      )
    if not is_last:
      cx = W // 2
      draw.line([(cx, y2 + 2), (cx, y2 + gap - 4)], fill=pal["accent"], width=2)
      draw.polygon([(cx, y2 + gap - 2), (cx - 5, y2 + gap - 9), (cx + 5, y2 + gap - 9)], fill=pal["accent"])


def _draw_timeline(img: Image.Image, draw: ImageDraw.ImageDraw, items: List[Dict[str, Any]], pal, body_font, meta_font, rtl: bool) -> None:
  W, H = img.size
  n = max(1, min(len(items), 5))
  spine_x = (W - 52) if rtl else 52
  top_y, bot_y = 76, H - 30
  draw.line([(spine_x, top_y), (spine_x, bot_y)], fill=pal["accent"], width=3)
  step_y = (bot_y - top_y) / max(1, n)

  for idx, item in enumerate(items[:n]):
    cy = int(top_y + idx * step_y + step_y * 0.35)
    draw.ellipse([(spine_x - 10, cy - 10), (spine_x + 10, cy + 10)], fill=pal["accent"], outline=(255, 255, 255), width=2)
    bx1 = 24 if rtl else (spine_x + 24)
    bx2 = (spine_x - 24) if rtl else (W - 24)
    draw.rounded_rectangle([(bx1, cy - 22), (bx2, cy + 26)], radius=10, fill=pal["bg_top"], outline=pal["card_border"], width=1)
    lbl = str(item.get("label") or "")
    lbl_ar = is_arabic(lbl) or rtl
    lines = wrap_text_by_width(draw, lbl, body_font, (bx2 - bx1) - 24, rtl=lbl_ar)[:1]
    if lines:
      draw_text_aligned(
          draw,
          (bx2 - 12) if lbl_ar else (bx1 + 12),
          cy - 11,
          lines[0],
          body_font,
          (241, 245, 249),
          align="right" if lbl_ar else "left",
          rtl=lbl_ar,
      )


def _draw_bar_chart(img: Image.Image, draw: ImageDraw.ImageDraw, items: List[Dict[str, Any]], pal, body_font, meta_font, rtl: bool) -> None:
  W, H = img.size
  n = max(1, min(len(items), 6))
  vals = [max(0.0, float(it.get("value") if it.get("value") is not None else (idx + 1) * 20)) for idx, it in enumerate(items[:n])]
  max_val = max(vals) or 1.0

  left, right = 34, W - 34
  top, bottom = 74, H - 48
  draw.line([(left, bottom), (right, bottom)], fill=pal["card_border"], width=2)
  slot_w = (right - left) / n
  bar_w = max(22, int(slot_w * 0.56))

  for idx, (item, val) in enumerate(zip(items[:n], vals)):
    bar_h = max(14, int(((bottom - top - 24) * val) / max_val))
    cx = int(left + idx * slot_w + slot_w / 2)
    x1, x2 = cx - bar_w // 2, cx + bar_w // 2
    y1 = bottom - bar_h
    draw.rounded_rectangle([(x1, y1), (x2, bottom)], radius=8, fill=pal["accent"], outline=(255, 255, 255), width=1)
    val_lbl = f"{int(val)}" if val == int(val) else f"{val:.1f}"
    draw_text_aligned(draw, cx, y1 - 24, val_lbl, meta_font, pal["tip_text"], align="center", rtl=False)
    lbl = str(item.get("label") or "")[:14]
    draw_text_aligned(draw, cx, bottom + 8, lbl, meta_font, (226, 232, 240), align="center", rtl=is_arabic(lbl))


def _draw_code_block(img: Image.Image, draw: ImageDraw.ImageDraw, spec: Dict[str, Any], pal, meta_font) -> None:
  W, H = img.size
  code_txt = spec.get("code") or "\n".join(str(it.get("label") or "") for it in spec.get("items", []))
  # Top window bar with traffic lights
  draw.rounded_rectangle([(14, 56), (W - 14, H - 14)], radius=12, fill=(10, 14, 24), outline=pal["card_border"], width=1)
  for dx, col in ((32, (239, 68, 68)), (50, (245, 158, 11)), (68, (34, 197, 94))):
    draw.ellipse([(dx - 5, 68), (dx + 5, 78)], fill=col)
  lang_lbl = str(spec.get("language") or "code").upper()
  draw_text_aligned(draw, W - 28, 64, lang_lbl, meta_font, pal["accent"], align="right", rtl=False)

  y = 94
  for ln_num, raw_line in enumerate(code_txt.splitlines()[:10], 1):
    if y > H - 34:
      break
    draw_text_aligned(draw, 26, y, f"{ln_num:02d}", meta_font, (100, 116, 139), align="left", rtl=False)
    draw_text_aligned(draw, 62, y, raw_line[:52], meta_font, (226, 232, 240), align="left", rtl=False)
    y += 26


def render_diagram_image(
    diagram_spec: Dict[str, Any],
    target_w: int,
    target_h: int,
    pal: Dict[str, Any],
    rtl: bool = False,
) -> Image.Image:
  """Render a deterministic educational diagram card (RGBA) for slide composition."""
  W, H = max(240, int(target_w)), max(180, int(target_h))
  d_type = str(diagram_spec.get("diagram_type") or "flowchart").lower()
  items = diagram_spec.get("items") or []

  c_bg = _rgb_hex(pal["card_bg"])
  c_acc = _rgb_hex(pal["accent"])
  svg_frame = (
      f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">'
      f'<rect x="2" y="2" width="{W - 4}" height="{H - 4}" rx="18" fill="{c_bg}" stroke="{c_acc}" stroke-width="2.5"/>'
      f'</svg>'
  )
  img = _rasterize_svg_or_blank(svg_frame, W, H, pal["card_bg"])
  draw = ImageDraw.Draw(img)
  if not HAS_RESVG:
    draw.rounded_rectangle([(2, 2), (W - 3, H - 3)], radius=18, fill=pal["card_bg"] + (255,), outline=pal["accent"] + (240,), width=3)

  _, body_font, meta_font = get_fonts(title_size=26, body_size=20, meta_size=16)
  title = str(diagram_spec.get("title") or d_type.replace("_", " ").title()).strip()
  t_ar = is_arabic(title) or rtl
  draw_text_aligned(
      draw,
      (W - 24) if t_ar else 24,
      18,
      title[:42],
      body_font,
      pal["accent"],
      align="right" if t_ar else "left",
      rtl=t_ar,
  )
  draw.line([(20, 50), (W - 20, 50)], fill=pal["card_border"], width=1)

  if d_type == "timeline":
    _draw_timeline(img, draw, items, pal, body_font, meta_font, rtl)
  elif d_type == "bar_chart":
    _draw_bar_chart(img, draw, items, pal, body_font, meta_font, rtl)
  elif d_type == "code_block":
    _draw_code_block(img, draw, diagram_spec, pal, meta_font)
  else:
    _draw_flowchart(img, draw, items, pal, body_font, body_font, rtl)

  return img
