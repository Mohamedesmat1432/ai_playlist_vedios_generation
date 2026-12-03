"""Themed SVG/Pillow scene background generator for courses, labs, cartoons, and cinema."""

from functools import lru_cache
from io import BytesIO
from typing import Tuple

from PIL import Image, ImageDraw

try:
  import resvg_py
  HAS_RESVG = True
except ImportError:
  HAS_RESVG = False

BACKGROUND_THEMES = {
    "studio": "Modern presenter studio grid with soft radial glow",
    "classroom": "Chalkboard-inspired educational grid and subtle framing lines",
    "lab": "Molecular/tech hex-node network accent backdrop",
    "storybook": "Playful layered clouds, stars, and soft cartoon shapes",
    "cinema_night": "Atmospheric horizon vignette with dramatic spotlight beams",
    "minimal": "Clean gradient with subtle corner accents",
}

_LAB_KEYWORDS = ("cell", "biology", "dna", "chemistry", "molecule", "physics", "lab", "science", "خلية", "كيمياء", "فيزياء")
_CODE_KEYWORDS = ("code", "python", "api", "software", "network", "database", "algorithm", "برمجة", "بايثون", "خوارزم")
_STORY_KEYWORDS = ("story", "cartoon", "adventure", "hero", "journey", "قصة", "كرتون", "رحلة")
_CINEMA_KEYWORDS = ("cinema", "history", "ancient", "documentary", "dramatic", "تاريخ", "وثائقي", "سينما")


def resolve_background_theme(
    mode_key: str, visual_query: str = "", explicit_theme: str = "auto"
) -> str:
  """Deterministically choose a scene background theme from mode or keywords."""
  if explicit_theme and explicit_theme in BACKGROUND_THEMES:
    return explicit_theme
  q = (visual_query or "").lower()
  if mode_key == "cartoon" or any(k in q for k in _STORY_KEYWORDS):
    return "storybook"
  if mode_key == "cinema" or any(k in q for k in _CINEMA_KEYWORDS):
    return "cinema_night"
  if any(k in q for k in _LAB_KEYWORDS):
    return "lab"
  if any(k in q for k in _CODE_KEYWORDS) or mode_key == "course":
    return "studio"
  if mode_key == "educational":
    return "classroom"
  return "minimal"


def _rgb_hex(rgb: Tuple[int, int, int]) -> str:
  return f"#{rgb[0]:02x}{rgb[1]:02x}{rgb[2]:02x}"


def _build_theme_svg(W: int, H: int, top_rgb, bot_rgb, accent_rgb, theme_name: str) -> str:
  c_top = _rgb_hex(top_rgb)
  c_bot = _rgb_hex(bot_rgb)
  c_acc = _rgb_hex(accent_rgb)
  shapes = []
  if theme_name == "lab":
    # Subtle molecular hex/node lattice
    for cx, cy, r in ((int(W * 0.14), int(H * 0.25), 55), (int(W * 0.86), int(H * 0.72), 75), (int(W * 0.78), int(H * 0.22), 42)):
      shapes.append(f'<circle cx="{cx}" cy="{cy}" r="{r}" fill="none" stroke="{c_acc}" stroke-opacity="0.16" stroke-width="2"/>')
      shapes.append(f'<circle cx="{cx}" cy="{cy}" r="6" fill="{c_acc}" fill-opacity="0.22"/>')
    shapes.append(f'<line x1="{int(W * 0.14)}" y1="{int(H * 0.25)}" x2="{int(W * 0.78)}" y2="{int(H * 0.22)}" stroke="{c_acc}" stroke-opacity="0.08" stroke-width="1.5"/>')
  elif theme_name == "storybook":
    for sx, sy, sr in ((90, 95, 22), (W - 110, 140, 28), (W // 2, 74, 15), (140, H - 110, 24), (W - 95, H - 120, 18)):
      shapes.append(f'<circle cx="{sx}" cy="{sy}" r="{sr}" fill="none" stroke="{c_acc}" stroke-opacity="0.20" stroke-width="2.5"/>')
    shapes.append(f'<circle cx="{W - 60}" cy="60" r="190" fill="{c_acc}" fill-opacity="0.07"/>')
    shapes.append(f'<circle cx="40" cy="{H - 40}" r="170" fill="{c_acc}" fill-opacity="0.06"/>')
  elif theme_name == "cinema_night":
    shapes.append(f'<polygon points="{W // 2},0 {int(W * 0.2)},{H} {int(W * 0.8)},{H}" fill="{c_acc}" fill-opacity="0.05"/>')
    shapes.append(f'<rect x="0" y="{int(H * 0.78)}" width="{W}" height="{int(H * 0.22)}" fill="#04060c" fill-opacity="0.35"/>')
  elif theme_name == "classroom":
    for gy in range(72, H - 40, 48):
      shapes.append(f'<line x1="32" y1="{gy}" x2="{W - 32}" y2="{gy}" stroke="{c_acc}" stroke-opacity="0.06" stroke-width="1"/>')
  else:  # studio / minimal
    shapes.append(f'<circle cx="{W - 50}" cy="50" r="170" fill="none" stroke="{c_acc}" stroke-opacity="0.14" stroke-width="2"/>')
    shapes.append(f'<circle cx="20" cy="{H - 60}" r="160" fill="none" stroke="{c_acc}" stroke-opacity="0.12" stroke-width="2"/>')

  return (
      f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">'
      f'<defs><linearGradient id="bg" x1="0" y1="0" x2="0" y2="1">'
      f'<stop offset="0%" stop-color="{c_top}"/><stop offset="100%" stop-color="{c_bot}"/>'
      f'</linearGradient></defs>'
      f'<rect width="{W}" height="{H}" fill="url(#bg)"/>'
      + "".join(shapes)
      + "</svg>"
  )


@lru_cache(maxsize=24)
def render_themed_background(
    W: int,
    H: int,
    top_rgb: Tuple[int, int, int],
    bot_rgb: Tuple[int, int, int],
    accent_rgb: Tuple[int, int, int],
    theme_name: str = "studio",
) -> Image.Image:
  """Render and cache a themed scene background via resvg-py or Pillow fallback."""
  if HAS_RESVG:
    try:
      svg_str = _build_theme_svg(W, H, top_rgb, bot_rgb, accent_rgb, theme_name)
      png_bytes = resvg_py.svg_to_bytes(svg_string=svg_str, width=W, height=H)
      return Image.open(BytesIO(png_bytes)).convert("RGB")
    except Exception:
      pass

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
  if theme_name == "storybook":
    for sx, sy, sr in ((90, 95, 18), (W - 110, 140, 24), (W // 2, 70, 12), (140, H - 110, 22), (W - 95, H - 120, 16)):
      draw.ellipse([(sx - sr, sy - sr), (sx + sr, sy + sr)], outline=glow_c, width=2)
    draw.ellipse([(W - 260, -140), (W + 140, 260)], outline=glow_c, width=3)
  elif theme_name == "lab":
    pts = [(int(W * 0.14), int(H * 0.25)), (int(W * 0.78), int(H * 0.22)), (int(W * 0.86), int(H * 0.72))]
    draw.line(pts, fill=glow_c, width=2)
    for cx, cy in pts:
      draw.ellipse([(cx - 42, cy - 42), (cx + 42, cy + 42)], outline=glow_c, width=2)
      draw.ellipse([(cx - 6, cy - 6), (cx + 6, cy + 6)], fill=glow_c)
  elif theme_name == "classroom":
    for gy in range(72, H - 40, 48):
      draw.line([(32, gy), (W - 32, gy)], fill=dot_c, width=1)
  else:
    for gx in range(48, W - 24, 56):
      for gy in range(60, H - 56, 56):
        draw.ellipse([(gx - 1, gy - 1), (gx + 1, gy + 1)], fill=dot_c)
    draw.ellipse([(W - 220, -120), (W + 120, 220)], outline=glow_c, width=2)
    draw.ellipse([(-140, H - 220), (180, H + 100)], outline=glow_c, width=2)
  return img
