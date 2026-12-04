"""Actor Rig Engine: SVG / Pre-baked Blender 3D / Built-in Studio Vector Actors with lip-sync."""

from functools import lru_cache
from io import BytesIO
import os
import re
from typing import Optional, Tuple

from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageOps

from config import ASSETS_DIR

try:
  import resvg_py
  HAS_RESVG = True
except ImportError:
  HAS_RESVG = False

try:
  import cairosvg
  HAS_CAIROSVG = True
except ImportError:
  HAS_CAIROSVG = False

CHARACTER_PROFILES = {
    "teacher": {
        "skin": (246, 206, 172),
        "outfit": (30, 41, 59),
        "hair": (38, 32, 48),
        "glasses": True,
        "kind": "human",
    },
    "student": {
        "skin": (235, 188, 148),
        "outfit": (51, 65, 85),
        "hair": (54, 38, 28),
        "glasses": False,
        "kind": "student",
    },
    "hero": {
        "skin": (252, 214, 178),
        "outfit": (30, 58, 95),
        "hair": (26, 24, 38),
        "glasses": False,
        "kind": "hero",
    },
    "robot": {
        "skin": (214, 224, 236),
        "outfit": (42, 56, 76),
        "hair": (100, 116, 139),
        "glasses": False,
        "kind": "robot",
    },
    "presenter_f": {
        "skin": (244, 202, 174),
        "outfit": (28, 66, 78),
        "hair": (54, 38, 30),
        "glasses": False,
        "kind": "hero",
    },
}

CHAR_LABELS_AR = {
    "teacher": "المعلّم",
    "robot": "المساعد الذكي",
    "student": "المتعلّم",
    "hero": "الراوي",
    "presenter_f": "المقدّمة",
}
CHAR_LABELS_EN = {
    "teacher": "Instructor",
    "robot": "AI Guide",
    "student": "Learner",
    "hero": "Story Host",
    "presenter_f": "Presenter",
}


def _apply_svg_actor_states(svg_txt: str, mouth_state: int, blink: bool) -> str:
  """Hide inactive eye/mouth SVG groups so external SVG rigs support lip-sync and blink."""
  out = svg_txt
  hide_ids = [
      "eyes_open" if blink else "eyes_blink",
      *[f"mouth_{m}" for m in (0, 1, 2) if m != int(mouth_state)],
  ]
  for gid in hide_ids:
    out = re.sub(
        rf'(<g\b[^>]*\bid=["\']{gid}["\'][^>]*)(>)',
        r'\1 style="display:none"\2',
        out,
    )
  return out


CUSTOM_AVATAR_PREFIX = "custom:"
DEFAULT_AVATAR_IDS = ("teacher", "presenter_f", "hero", "student", "robot")

_ALLOWED_AVATAR_FORMATS = {"PNG", "JPEG", "WEBP", "BMP"}


def _detect_face_crop_box(pil_img: Image.Image) -> Optional[Tuple[int, int, int, int]]:
  """Return a square (left, top, right, bottom) box centered on the largest detected face if cv2 is available."""
  try:
    import cv2
    import numpy as np
  except ImportError:
    return None
  cascade_dir = getattr(getattr(cv2, "data", None), "haarcascades", "")
  cascade_path = os.path.join(cascade_dir, "haarcascade_frontalface_default.xml") if cascade_dir else ""
  if not cascade_path or not os.path.exists(cascade_path):
    return None
  try:
    rgb = np.array(pil_img.convert("RGB"))
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    clf = cv2.CascadeClassifier(cascade_path)
    faces = clf.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(40, 40))
    if len(faces) == 0:
      return None
    fx, fy, fw, fh = max(faces, key=lambda b: int(b[2]) * int(b[3]))
    cx = fx + fw / 2.0
    cy = fy + fh * 0.48
    side = int(max(fw, fh) * 2.15)
    W, H = pil_img.size
    side = max(min(side, min(W, H)), min(W, H) // 2)
    x0 = max(0, min(W - side, int(cx - side / 2.0)))
    y0 = max(0, min(H - side, int(cy - side / 2.0)))
    return (x0, y0, x0 + side, y0 + side)
  except Exception:
    return None


def generate_avatar_from_image(
    raw_bytes: bytes,
    out_path: str,
    size: int = 512,
) -> str:
  """Generate a clean circular transparent PNG presenter avatar from an uploaded photo."""
  resample = getattr(Image, "Resampling", Image).LANCZOS
  with Image.open(BytesIO(raw_bytes)) as opened:
    if opened.format and opened.format.upper() not in _ALLOWED_AVATAR_FORMATS:
      raise ValueError(f"Unsupported avatar image format: {opened.format}")
    im = ImageOps.exif_transpose(opened).convert("RGBA")

  if min(im.size) < 48:
    raise ValueError("Uploaded photo is too small for an avatar (minimum 48x48).")

  face_box = _detect_face_crop_box(im)
  if face_box is not None:
    cropped = im.crop(face_box).resize((size, size), resample)
  else:
    cropped = ImageOps.fit(im, (size, size), method=resample, centering=(0.5, 0.28))

  # Anti-aliased 2x circular mask with subtle transparent padding for speaking ring
  pad = max(12, size // 24)
  inner_sz = size - pad * 2
  cropped = cropped.resize((inner_sz, inner_sz), resample)

  S2 = inner_sz * 2
  mask2 = Image.new("L", (S2, S2), 0)
  ImageDraw.Draw(mask2).ellipse([(0, 0), (S2 - 1, S2 - 1)], fill=255)
  mask = mask2.resize((inner_sz, inner_sz), resample)
  cropped.putalpha(mask)

  canvas = Image.new("RGBA", (size, size), (0, 0, 0, 0))
  canvas.paste(cropped, (pad, pad), cropped)

  os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
  tmp_out = f"{out_path}.{os.getpid()}.tmp.png"
  canvas.save(tmp_out, format="PNG")
  os.replace(tmp_out, out_path)
  return os.path.abspath(out_path)


def _render_custom_avatar_sprite(
    avatar_path: str,
    accent_rgb,
    soft_rgb,
    size: int,
    flip: bool = False,
    mouth_state: int = 0,
):
  """Load a generated circular avatar PNG and add a voice-reactive studio speaking ring."""
  if not avatar_path or not os.path.isfile(avatar_path):
    return None
  try:
    resample = getattr(Image, "Resampling", Image).LANCZOS
    base = Image.open(avatar_path).convert("RGBA").resize((size, size), resample)
    if flip:
      base = base.transpose(getattr(Image, "Transpose", Image).FLIP_LEFT_RIGHT)

    draw = ImageDraw.Draw(base)
    pad = max(3, size // 26)
    m_st = max(0, min(2, int(mouth_state)))
    # Pulse ring width and brightness during speech (mouth_state 1 or 2)
    ring_w = max(2, size // 34) + (m_st * max(1, size // 64))
    ring_alpha = 215 if m_st == 0 else (245 if m_st == 1 else 255)
    ring_col = tuple(accent_rgb[:3]) + (ring_alpha,)
    if m_st > 0:
      outer_col = tuple(soft_rgb[:3]) + (160,)
      draw.ellipse([(1, 1), (size - 2, size - 2)], outline=outer_col, width=max(2, ring_w + 2))
    draw.ellipse([(pad, pad), (size - pad - 1, size - pad - 1)], outline=ring_col, width=ring_w)
    return base
  except Exception:
    return None


def get_avatar_preview_bytes(char_type: str, size: int = 128) -> bytes:
  """Return PNG bytes for a default or custom avatar thumbnail."""
  sp = get_character_sprite(
      char_type,
      "happy",
      (56, 189, 248),
      (14, 48, 78),
      size=int(size),
      pose=1,
      mouth_state=0,
      blink=False,
  )
  buf = BytesIO()
  sp.save(buf, format="PNG")
  return buf.getvalue()


def _blend_rgb(c1, c2, t: float):
  t = max(0.0, min(1.0, float(t)))
  return tuple(int(round(c1[i] * (1.0 - t) + c2[i] * t)) for i in range(3))


def _draw_3d_shaded_ellipse(
    base_canvas: Image.Image,
    bbox,
    base_rgb,
    highlight_rgb,
    shadow_rgb,
    light_offset=(-0.22, -0.24),
):
  """Paint a soft 3D-lit spherical/ellipsoidal surface masked strictly to bbox."""
  x0, y0, x1, y1 = [int(round(v)) for v in bbox]
  w = max(4, x1 - x0)
  h = max(4, y1 - y0)
  layer = Image.new("RGBA", (w, h), shadow_rgb + (255,))
  ld = ImageDraw.Draw(layer)

  # Ambient midtone + directional key light + crisp specular highlight
  lx = int(w * (0.5 + light_offset[0]))
  ly = int(h * (0.5 + light_offset[1]))
  steps = 8
  for s_i in range(steps):
    frac = s_i / max(1, steps - 1)
    col = _blend_rgb(base_rgb, highlight_rgb, frac * 0.85)
    rad_x = int(w * (0.58 - frac * 0.38))
    rad_y = int(h * (0.58 - frac * 0.38))
    cx = int(w * 0.5 + (lx - w * 0.5) * frac)
    cy = int(h * 0.5 + (ly - h * 0.5) * frac)
    ld.ellipse([(cx - rad_x, cy - rad_y), (cx + rad_x, cy + rad_y)], fill=col + (255,))

  layer = layer.filter(ImageFilter.GaussianBlur(radius=max(2, min(w, h) * 0.08)))
  # Rim light along opposite lower-right edge for 3D depth
  rim = Image.new("RGBA", (w, h), (0, 0, 0, 0))
  rd = ImageDraw.Draw(rim)
  rd.arc([(3, 3), (w - 4, h - 4)], start=15, end=110, fill=highlight_rgb + (95,), width=max(2, min(w, h) // 22))
  rim = rim.filter(ImageFilter.GaussianBlur(radius=max(1, min(w, h) * 0.02)))
  layer = Image.alpha_composite(layer, rim)

  mask = Image.new("L", (w, h), 0)
  ImageDraw.Draw(mask).ellipse([(0, 0), (w - 1, h - 1)], fill=255)
  layer.putalpha(mask)
  base_canvas.paste(layer, (x0, y0), layer)


def build_3d_avatar_image(
    char_type: str = "teacher",
    size: int = 256,
    mouth_state: int = 0,
    blink: bool = False,
) -> Image.Image:
  """Render a 3D-shaded studio RGBA avatar with specular lighting, lip-sync, and eye blink."""
  S = 512
  canvas = Image.new("RGBA", (S, S), (0, 0, 0, 0))
  d = ImageDraw.Draw(canvas)
  cx = S // 2
  m_st = max(0, min(2, int(mouth_state)))

  themes = {
      "teacher": {
          "accent": (56, 189, 248),
          "bg_base": (15, 38, 68),
          "bg_hi": (30, 78, 128),
          "bg_sh": (7, 16, 34),
          "skin": (240, 194, 158),
          "skin_hi": (255, 228, 204),
          "skin_sh": (182, 128, 96),
          "outfit": (28, 44, 74),
          "outfit_hi": (66, 94, 142),
          "outfit_sh": (12, 20, 38),
          "hair": (44, 34, 48),
          "hair_hi": (98, 80, 108),
          "hair_sh": (18, 14, 24),
          "iris": (42, 92, 148),
      },
      "hero": {
          "accent": (251, 191, 36),
          "bg_base": (44, 28, 72),
          "bg_hi": (88, 56, 138),
          "bg_sh": (18, 10, 34),
          "skin": (244, 200, 162),
          "skin_hi": (255, 232, 208),
          "skin_sh": (186, 134, 98),
          "outfit": (30, 64, 118),
          "outfit_hi": (68, 118, 196),
          "outfit_sh": (14, 28, 58),
          "hair": (32, 26, 44),
          "hair_hi": (84, 72, 110),
          "hair_sh": (14, 10, 22),
          "iris": (56, 116, 98),
      },
      "student": {
          "accent": (52, 211, 153),
          "bg_base": (16, 48, 54),
          "bg_hi": (32, 96, 102),
          "bg_sh": (8, 22, 26),
          "skin": (232, 184, 146),
          "skin_hi": (252, 218, 192),
          "skin_sh": (172, 120, 86),
          "outfit": (48, 68, 92),
          "outfit_hi": (86, 116, 150),
          "outfit_sh": (22, 32, 48),
          "hair": (52, 36, 28),
          "hair_hi": (110, 80, 62),
          "hair_sh": (24, 16, 12),
          "iris": (78, 54, 38),
      },
      "robot": {
          "accent": (34, 211, 238),
          "bg_base": (14, 34, 58),
          "bg_hi": (28, 68, 112),
          "bg_sh": (6, 14, 28),
          "skin": (196, 212, 228),
          "skin_hi": (246, 250, 255),
          "skin_sh": (112, 130, 154),
          "outfit": (42, 58, 82),
          "outfit_hi": (92, 120, 156),
          "outfit_sh": (18, 26, 40),
          "hair": (100, 124, 152),
          "hair_hi": (176, 204, 234),
          "hair_sh": (44, 58, 76),
          "iris": (34, 211, 238),
      },
  }
  th = themes.get(char_type, themes["teacher"])
  accent = th["accent"]

  # Outer drop shadow + 3D studio sphere backdrop
  halo_r = 218
  halo_cy = 264
  sh_layer = Image.new("RGBA", (S, S), (0, 0, 0, 0))
  ImageDraw.Draw(sh_layer).ellipse(
      [(cx - halo_r + 6, halo_cy - halo_r + 12), (cx + halo_r + 6, halo_cy + halo_r + 12)],
      fill=(2, 6, 16, 150),
  )
  sh_layer = sh_layer.filter(ImageFilter.GaussianBlur(radius=12))
  canvas = Image.alpha_composite(canvas, sh_layer)

  _draw_3d_shaded_ellipse(
      canvas,
      (cx - halo_r, halo_cy - halo_r, cx + halo_r, halo_cy + halo_r),
      th["bg_base"],
      th["bg_hi"],
      th["bg_sh"],
  )
  d = ImageDraw.Draw(canvas)
  d.ellipse([(cx - halo_r, halo_cy - halo_r), (cx + halo_r, halo_cy + halo_r)], outline=accent + (245,), width=7)

  # Inner avatar layer masked cleanly to the studio circle
  inner = Image.new("RGBA", (S, S), (0, 0, 0, 0))

  # Shoulders / 3D Torso
  _draw_3d_shaded_ellipse(
      inner,
      (cx - 142, 316, cx + 142, 512),
      th["outfit"],
      th["outfit_hi"],
      th["outfit_sh"],
  )
  idraw = ImageDraw.Draw(inner)
  if char_type == "teacher":
    idraw.polygon([(cx - 46, 326), (cx + 46, 326), (cx, 424)], fill=(244, 248, 255, 255))
    idraw.polygon([(cx - 12, 338), (cx + 12, 338), (cx, 456)], fill=accent + (255,))
  elif char_type == "hero":
    idraw.polygon([(cx - 56, 326), (cx + 56, 326), (cx, 396)], fill=(254, 243, 199, 245))
    idraw.polygon([(cx - 10, 344), (cx + 10, 344), (cx, 412)], fill=accent + (255,))
  elif char_type == "student":
    idraw.arc([(cx - 58, 304), (cx + 58, 378)], start=10, end=170, fill=accent + (240,), width=10)
    idraw.line([(cx - 22, 368), (cx - 22, 430)], fill=(226, 232, 240, 230), width=5)
    idraw.line([(cx + 22, 368), (cx + 22, 430)], fill=(226, 232, 240, 230), width=5)
  else:  # robot chest core
    _draw_3d_shaded_ellipse(inner, (cx - 34, 366, cx + 34, 434), (18, 40, 68), accent, (8, 16, 32))
    idraw = ImageDraw.Draw(inner)
    idraw.ellipse([(cx - 16, 384), (cx + 16, 416)], fill=accent + (255,))

  # Neck shadow + 3D neck
  _draw_3d_shaded_ellipse(
      inner,
      (cx - 34, 258, cx + 34, 348),
      th["skin_sh"],
      th["skin"],
      th["skin_sh"],
  )

  if char_type == "robot":
    # 3D Antenna + Ear pods
    idraw = ImageDraw.Draw(inner)
    idraw.line([(cx, 72), (cx, 114)], fill=th["hair_hi"] + (255,), width=9)
    _draw_3d_shaded_ellipse(inner, (cx - 16, 52, cx + 16, 84), accent, (240, 255, 255), (14, 116, 144))
    _draw_3d_shaded_ellipse(inner, (cx - 122, 168, cx - 80, 244), accent, (220, 252, 255), (14, 116, 144))
    _draw_3d_shaded_ellipse(inner, (cx + 80, 168, cx + 122, 244), accent, (220, 252, 255), (14, 116, 144))

    # Glossy 3D metallic helmet head
    _draw_3d_shaded_ellipse(inner, (cx - 102, 102, cx + 102, 296), th["skin"], th["skin_hi"], th["skin_sh"])
    # Curved glass visor
    _draw_3d_shaded_ellipse(inner, (cx - 82, 134, cx + 82, 236), (16, 28, 52), (48, 72, 114), (6, 12, 24))
    idraw = ImageDraw.Draw(inner)
    idraw.rounded_rectangle([(cx - 78, 138), (cx + 78, 224)], radius=38, outline=accent + (210,), width=4)
    # Visor specular gloss
    idraw.line([(cx - 56, 152), (cx - 22, 146)], fill=(255, 255, 255, 110), width=5)

    # Glowing LED eyes
    for ex in (cx - 36, cx + 36):
      if blink:
        idraw.arc([(ex - 18, 174), (ex + 18, 196)], start=10, end=170, fill=accent + (255,), width=6)
      else:
        _draw_3d_shaded_ellipse(inner, (ex - 16, 166, ex + 16, 198), accent, (240, 255, 255), (14, 116, 144))
        idraw = ImageDraw.Draw(inner)
        idraw.ellipse([(ex - 7, 171), (ex - 1, 177)], fill=(255, 255, 255, 245))

    # Robot voice-reactive LED mouth
    if m_st == 0:
      idraw.arc([(cx - 26, 234), (cx + 26, 260)], start=15, end=165, fill=accent + (245,), width=5)
    elif m_st == 1:
      idraw.rounded_rectangle([(cx - 26, 242), (cx + 26, 262)], radius=10, fill=accent + (240,))
    else:
      for bx, bh in ((-24, 18), (-8, 28), (8, 28), (24, 18)):
        idraw.rounded_rectangle([(cx + bx - 5, 252 - bh // 2), (cx + bx + 5, 252 + bh // 2)], radius=4, fill=accent + (255,))
  else:
    # 3D Ears
    _draw_3d_shaded_ellipse(inner, (cx - 106, 186, cx - 72, 234), th["skin"], th["skin_hi"], th["skin_sh"])
    _draw_3d_shaded_ellipse(inner, (cx + 72, 186, cx + 106, 234), th["skin"], th["skin_hi"], th["skin_sh"])

    # 3D Back hair volume
    _draw_3d_shaded_ellipse(inner, (cx - 102, 86, cx + 102, 248), th["hair"], th["hair_hi"], th["hair_sh"])

    # 3D Sculpted Face Sphere
    _draw_3d_shaded_ellipse(inner, (cx - 88, 108, cx + 88, 294), th["skin"], th["skin_hi"], th["skin_sh"])

    # Soft warm cheek highlights
    cheeks = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    cd = ImageDraw.Draw(cheeks)
    cd.ellipse([(cx - 64, 212), (cx - 30, 234)], fill=(244, 128, 128, 70))
    cd.ellipse([(cx + 30, 212), (cx + 64, 234)], fill=(244, 128, 128, 70))
    cheeks = cheeks.filter(ImageFilter.GaussianBlur(radius=7))
    inner = Image.alpha_composite(inner, cheeks)

    # 3D Top Hair Crown + Glossy Bangs
    _draw_3d_shaded_ellipse(inner, (cx - 94, 80, cx + 94, 168), th["hair"], th["hair_hi"], th["hair_sh"])
    idraw = ImageDraw.Draw(inner)
    # Trim lower hair edge smoothly so forehead shows cleanly
    _draw_3d_shaded_ellipse(inner, (cx - 76, 122, cx + 76, 206), th["skin"], th["skin_hi"], th["skin_sh"])
    if char_type == "hero":
      _draw_3d_shaded_ellipse(inner, (cx - 72, 76, cx + 52, 146), th["hair"], th["hair_hi"], th["hair_sh"])
    elif char_type == "student":
      _draw_3d_shaded_ellipse(inner, (cx - 62, 84, cx + 84, 148), th["hair"], th["hair_hi"], th["hair_sh"])
    else:
      _draw_3d_shaded_ellipse(inner, (cx - 84, 84, cx + 84, 142), th["hair"], th["hair_hi"], th["hair_sh"])

    idraw = ImageDraw.Draw(inner)
    # Expressive eyebrows
    brow_lift = -4 if m_st == 2 else (-2 if m_st == 1 else 0)
    idraw.arc([(cx - 56, 164 + brow_lift), (cx - 16, 182 + brow_lift)], start=195, end=345, fill=th["hair_sh"] + (240,), width=6)
    idraw.arc([(cx + 16, 164 + brow_lift), (cx + 56, 182 + brow_lift)], start=195, end=345, fill=th["hair_sh"] + (240,), width=6)

    # 3D Pixar-style Eyes (open vs blink)
    for ex in (cx - 34, cx + 34):
      if blink:
        idraw.arc([(ex - 18, 186), (ex + 18, 206)], start=15, end=165, fill=(32, 26, 36, 250), width=5)
      else:
        idraw.ellipse([(ex - 17, 178), (ex + 17, 212)], fill=(252, 254, 255, 255))
        _draw_3d_shaded_ellipse(inner, (ex - 11, 183, ex + 11, 209), th["iris"], (140, 210, 255), (16, 24, 42))
        idraw = ImageDraw.Draw(inner)
        idraw.ellipse([(ex - 6, 189), (ex + 6, 201)], fill=(12, 16, 26, 255))
        idraw.ellipse([(ex - 8, 185), (ex - 2, 191)], fill=(255, 255, 255, 250))
        idraw.ellipse([(ex + 2, 197), (ex + 6, 201)], fill=(255, 255, 255, 200))

    # Soft 3D nose bridge & tip
    _draw_3d_shaded_ellipse(inner, (cx - 10, 208, cx + 10, 226), th["skin"], th["skin_hi"], th["skin_sh"])
    idraw = ImageDraw.Draw(inner)

    # Teacher 3D glasses with subtle reflection
    if char_type == "teacher":
      idraw.rounded_rectangle([(cx - 64, 170), (cx - 8, 216)], radius=14, outline=(28, 38, 56, 245), width=5)
      idraw.rounded_rectangle([(cx + 8, 170), (cx + 64, 216)], radius=14, outline=(28, 38, 56, 245), width=5)
      idraw.line([(cx - 8, 192), (cx + 8, 192)], fill=(28, 38, 56, 245), width=5)
      idraw.line([(cx - 56, 180), (cx - 44, 174)], fill=(255, 255, 255, 130), width=3)
      idraw.line([(cx + 16, 180), (cx + 28, 174)], fill=(255, 255, 255, 130), width=3)

    # 3-State Lip-Sync Mouth (m0 smile, m1 speaking, m2 wide vowel)
    if m_st == 0:
      idraw.arc([(cx - 24, 234), (cx + 24, 256)], start=12, end=168, fill=(142, 48, 54, 250), width=6)
    elif m_st == 1:
      idraw.ellipse([(cx - 20, 238), (cx + 20, 258)], fill=(122, 32, 42, 255))
      idraw.rounded_rectangle([(cx - 12, 239), (cx + 12, 246)], radius=3, fill=(250, 252, 255, 245))
    else:
      idraw.chord([(cx - 24, 230), (cx + 24, 270)], start=0, end=180, fill=(116, 26, 36, 255))
      idraw.rounded_rectangle([(cx - 14, 246), (cx + 14, 254)], radius=4, fill=(250, 252, 255, 245))
      idraw.ellipse([(cx - 11, 256), (cx + 11, 268)], fill=(228, 108, 118, 255))

  # Clip inner avatar cleanly inside the studio circle
  circle_mask = Image.new("L", (S, S), 0)
  ImageDraw.Draw(circle_mask).ellipse([(cx - halo_r + 5, halo_cy - halo_r + 5), (cx + halo_r - 5, halo_cy + halo_r - 5)], fill=255)
  inner_alpha = ImageChops.multiply(inner.getchannel("A"), circle_mask)
  inner.putalpha(inner_alpha)
  canvas = Image.alpha_composite(canvas, inner)

  # Subtle glossy glass rim over the upper arc
  gloss = Image.new("RGBA", (S, S), (0, 0, 0, 0))
  ImageDraw.Draw(gloss).arc(
      [(cx - halo_r + 8, halo_cy - halo_r + 8), (cx + halo_r - 8, halo_cy + halo_r - 8)],
      start=205, end=335, fill=(255, 255, 255, 75), width=7,
  )
  canvas = Image.alpha_composite(canvas, gloss)

  resample = getattr(Image, "Resampling", Image).LANCZOS
  return canvas.resize((int(size), int(size)), resample)


def ensure_default_3d_actor_pack(assets_dir: str = ASSETS_DIR, force: bool = False) -> int:
  """Generate the pre-baked 3D PNG avatar pack (with m0/m1/m2 + open/blink) in assets/actors_3d/."""
  written = 0
  for cid in DEFAULT_AVATAR_IDS:
    char_dir = os.path.join(assets_dir, "actors_3d", cid)
    os.makedirs(char_dir, exist_ok=True)
    for m_st in (0, 1, 2):
      for blk, eye_tag in ((False, "open"), (True, "blink")):
        out_p = os.path.join(char_dir, f"explaining_m{m_st}_{eye_tag}.png")
        if force or not os.path.exists(out_p):
          im = build_3d_avatar_image(cid, size=256, mouth_state=m_st, blink=blk)
          im.save(out_p, format="PNG")
          written += 1
  return written


def _try_load_external_actor(
    char_type: str, mood: str, size: int, mouth_state: int = 0, blink: bool = False
):
  """Check pre-baked 3D PNG or state-aware SVG actor pack inside assets/."""
  resample = getattr(Image, "Resampling", Image).LANCZOS
  m_st = max(0, min(2, int(mouth_state)))
  eye_tag = "blink" if blink else "open"

  for folder, exts in (("actors_3d", (".png", ".webp", ".jpg", ".jpeg")), ("actors_svg", (".svg",))):
    base_dir = os.path.join(ASSETS_DIR, folder, char_type)
    if not os.path.isdir(base_dir):
      continue
    candidate_names = [
        f"{mood}_m{m_st}_{eye_tag}",
        f"{mood}_m{m_st}",
        f"{mood}",
        f"explaining_m{m_st}_{eye_tag}",
        f"explaining_m{m_st}",
        "explaining",
        "idle",
        "default",
    ]
    for name in candidate_names:
      for ext in exts:
        p = os.path.join(base_dir, f"{name}{ext}")
        if not os.path.exists(p):
          continue
        try:
          if ext in (".png", ".webp", ".jpg", ".jpeg"):
            raw_im = Image.open(p)
            has_alpha = raw_im.mode in ("RGBA", "LA") or ("transparency" in raw_im.info)
            if has_alpha:
              return raw_im.convert("RGBA").resize((size, size), resample)
            # Crop opaque portraits into a clean circular studio avatar
            fitted = ImageOps.fit(raw_im.convert("RGBA"), (size, size), method=resample)
            mask = Image.new("L", (size, size), 0)
            ImageDraw.Draw(mask).ellipse([(2, 2), (size - 3, size - 3)], fill=255)
            fitted.putalpha(mask)
            ImageDraw.Draw(fitted).ellipse(
                [(2, 2), (size - 3, size - 3)], outline=(56, 189, 248, 220), width=max(2, size // 42)
            )
            return fitted
          if ext == ".svg":
            with open(p, "r", encoding="utf-8") as sf:
              svg_txt = _apply_svg_actor_states(sf.read(), m_st, blink)
            if HAS_RESVG:
              png_bytes = resvg_py.svg_to_bytes(svg_string=svg_txt, width=size, height=size)
              return Image.open(BytesIO(png_bytes)).convert("RGBA")
            if HAS_CAIROSVG:
              png_bytes = cairosvg.svg2png(bytestring=svg_txt.encode("utf-8"), output_width=size, output_height=size)
              return Image.open(BytesIO(png_bytes)).convert("RGBA")
        except Exception:
          continue
  return None


def is_photorealistic_actor(char_type: str) -> bool:
  """Return True if char_type resolves to an uploaded portrait or baked 3D human pack."""
  if isinstance(char_type, str) and char_type.startswith(CUSTOM_AVATAR_PREFIX):
    return True
  c = str(char_type or "").strip().lower()
  if not c or c in ("none", "robot"):
    return False
  return os.path.isfile(os.path.join(ASSETS_DIR, "actors_3d", c, "explaining_m0_open.png"))


@lru_cache(maxsize=256)
def get_character_sprite(
    char_type,
    mood,
    accent_rgb,
    soft_rgb,
    size=180,
    flip=False,
    pose=0,
    mouth_state=None,
    blink=False,
):
  """Render a cached 2x supersampled transparent RGBA character sprite with lip-sync + blink."""
  p_mod = int(pose) % 3
  m_state = (1 if p_mod == 1 else 0) if mouth_state is None else int(mouth_state)
  if isinstance(char_type, str) and char_type.startswith(CUSTOM_AVATAR_PREFIX):
    custom_p = char_type[len(CUSTOM_AVATAR_PREFIX) :]
    custom_sp = _render_custom_avatar_sprite(
        custom_p, accent_rgb, soft_rgb, int(size), flip=bool(flip), mouth_state=m_state
    )
    if custom_sp is not None:
      return custom_sp
    char_type = "teacher"

  ext_sprite = _try_load_external_actor(
      char_type, mood or "explaining", int(size), mouth_state=m_state, blink=bool(blink)
  )
  if ext_sprite is not None:
    if flip:
      ext_sprite = ext_sprite.transpose(getattr(Image, "Transpose", Image).FLIP_LEFT_RIGHT)
    return ext_sprite

  prof = CHARACTER_PROFILES.get(char_type, CHARACTER_PROFILES["teacher"])
  kind = prof["kind"]
  S = max(96, int(size * 2))
  canvas = Image.new("RGBA", (S, S), (0, 0, 0, 0))
  d = ImageDraw.Draw(canvas)
  cx = S // 2

  # Subtle drop shadow + double glowing studio halo
  halo_r = int(S * 0.43)
  halo_cy = int(S * 0.52)
  d.ellipse(
      [(cx - halo_r + 4, halo_cy - halo_r + 6), (cx + halo_r + 4, halo_cy + halo_r + 6)],
      fill=(4, 8, 18, 120),
  )
  d.ellipse(
      [(cx - halo_r, halo_cy - halo_r), (cx + halo_r, halo_cy + halo_r)],
      fill=soft_rgb + (242,),
      outline=accent_rgb + (255,),
      width=max(5, S // 48),
  )
  inner_r = int(halo_r * 0.88)
  d.ellipse(
      [(cx - inner_r, halo_cy - inner_r), (cx + inner_r, halo_cy + inner_r)],
      outline=accent_rgb + (80,),
      width=max(2, S // 110),
  )

  bob = -int(S * 0.015) if (p_mod == 1 or m_state == 2) else (-int(S * 0.008) if p_mod == 2 else 0)

  if kind == "hero":
    d.polygon(
        [
            (cx - int(S * 0.16), int(S * 0.60) + bob),
            (cx + int(S * 0.16), int(S * 0.60) + bob),
            (cx + int(S * 0.30), int(S * 0.90)),
            (cx - int(S * 0.30), int(S * 0.90)),
        ],
        fill=(max(10, accent_rgb[0] - 40), max(10, accent_rgb[1] - 40), max(10, accent_rgb[2] - 40), 220),
    )

  body_w = int(S * 0.48)
  body_top = int(S * 0.57) + bob
  body_bot = int(S * 0.92)
  d.rounded_rectangle(
      [(cx - body_w // 2, body_top), (cx + body_w // 2, body_bot)],
      radius=max(18, S // 9),
      fill=prof["outfit"] + (255,),
      outline=accent_rgb + (210,),
      width=max(3, S // 85),
  )

  if kind == "robot":
    core_r = max(12, S // 15)
    core_y = int(S * 0.74) + bob
    d.ellipse([(cx - core_r - 4, core_y - core_r - 4), (cx + core_r + 4, core_y + core_r + 4)], fill=accent_rgb + (90,))
    d.ellipse([(cx - core_r, core_y - core_r), (cx + core_r, core_y + core_r)], fill=accent_rgb + (255,))
    for bx_off, bh in ((-18, 6), (0, 14 if m_state > 0 else 7), (18, 6)):
      bx = cx + int(bx_off * S / 360)
      d.rounded_rectangle([(bx - 3, core_y - bh), (bx + 3, core_y + bh)], radius=2, fill=(248, 250, 252, 230))
    ant_y1, ant_y2 = int(S * 0.13) + bob, int(S * 0.22) + bob
    d.line([(cx, ant_y1), (cx, ant_y2)], fill=(203, 213, 225, 255), width=max(5, S // 46))
    ant_r = max(7, S // 26)
    d.ellipse([(cx - ant_r, ant_y1 - ant_r), (cx + ant_r, ant_y1 + ant_r)], fill=accent_rgb + (255,))
    if m_state > 0:
      d.arc([(cx - ant_r * 2, ant_y1 - ant_r * 2), (cx + ant_r * 2, ant_y1 + ant_r * 2)], start=210, end=330, fill=accent_rgb + (190,), width=max(2, S // 90))
  else:
    neck_w = int(S * 0.13)
    d.rectangle(
        [(cx - neck_w // 2, int(S * 0.49) + bob), (cx + neck_w // 2, int(S * 0.63) + bob)],
        fill=prof["skin"] + (255,),
    )
    if kind == "human":
      d.polygon(
          [(cx - int(S * 0.10), body_top), (cx + int(S * 0.10), body_top), (cx, int(S * 0.74) + bob)],
          fill=(248, 250, 252, 255),
      )
      d.polygon(
          [(cx - int(S * 0.13), body_top), (cx - int(S * 0.06), body_top), (cx, int(S * 0.75) + bob)],
          fill=(45, 58, 82, 255),
      )
      d.polygon(
          [(cx + int(S * 0.13), body_top), (cx + int(S * 0.06), body_top), (cx, int(S * 0.75) + bob)],
          fill=(45, 58, 82, 255),
      )
      d.polygon(
          [(cx - int(S * 0.026), body_top + 6), (cx + int(S * 0.026), body_top + 6), (cx, int(S * 0.82) + bob)],
          fill=accent_rgb + (255,),
      )
    elif kind == "student":
      d.rounded_rectangle(
          [(cx - int(S * 0.15), body_top - 4), (cx + int(S * 0.15), body_top + int(S * 0.08))],
          radius=12,
          fill=accent_rgb + (255,),
      )
      for dx in (-int(S * 0.05), int(S * 0.05)):
        d.line([(cx + dx, body_top + 6), (cx + dx, body_top + int(S * 0.19))], fill=(241, 245, 249, 230), width=max(3, S // 95))
    else:
      d.rounded_rectangle(
          [(cx - int(S * 0.15), body_top - 4), (cx + int(S * 0.15), body_top + int(S * 0.08))],
          radius=12,
          fill=accent_rgb + (255,),
      )
      st_r = max(10, S // 19)
      st_y = int(S * 0.76) + bob
      d.ellipse([(cx - st_r, st_y - st_r), (cx + st_r, st_y + st_r)], fill=accent_rgb + (255,))
      d.ellipse([(cx - st_r // 2, st_y - st_r // 2), (cx + st_r // 2, st_y + st_r // 2)], fill=(255, 255, 255, 240))

  head_r = int(S * 0.195)
  head_cy = int(S * 0.365) + bob
  if kind == "robot":
    hw, hh = int(head_r * 1.16), int(head_r * 0.92)
    for ex_side in (cx - hw - 8, cx + hw - 4):
      d.rounded_rectangle([(ex_side, head_cy - 18), (ex_side + 12, head_cy + 18)], radius=6, fill=accent_rgb + (255,))
    d.rounded_rectangle(
        [(cx - hw, head_cy - hh), (cx + hw, head_cy + hh)],
        radius=max(20, S // 13),
        fill=prof["skin"] + (255,),
        outline=(100, 116, 139, 255),
        width=max(3, S // 75),
    )
    vw, vh = int(hw * 0.84), int(hh * 0.58)
    d.rounded_rectangle(
        [(cx - vw, head_cy - vh), (cx + vw, head_cy + int(vh * 0.58))],
        radius=max(14, S // 18),
        fill=(15, 23, 42, 255),
        outline=accent_rgb + (140,),
        width=max(2, S // 110),
    )
    d.line([(cx - vw + 12, head_cy - vh + 8), (cx - vw // 3, head_cy - vh + 8)], fill=(255, 255, 255, 90), width=max(3, S // 95))
  else:
    ear_r = max(7, int(head_r * 0.22))
    for side_x in (cx - head_r, cx + head_r):
      d.ellipse([(side_x - ear_r, head_cy - ear_r // 2), (side_x + ear_r, head_cy + ear_r)], fill=prof["skin"] + (255,))
    d.ellipse(
        [(cx - head_r - 6, head_cy - head_r - 10), (cx + head_r + 6, head_cy + int(head_r * 0.45))],
        fill=prof["hair"] + (255,),
    )
    d.ellipse(
        [(cx - head_r, head_cy - head_r), (cx + head_r, head_cy + head_r)],
        fill=prof["skin"] + (255,),
    )
    ch_r = max(5, int(head_r * 0.16))
    ch_y = head_cy + int(head_r * 0.24)
    for ch_x in (cx - int(head_r * 0.56), cx + int(head_r * 0.56)):
      d.ellipse([(ch_x - ch_r, ch_y - ch_r // 2), (ch_x + ch_r, ch_y + ch_r // 2)], fill=(244, 143, 143, 95))

    if kind == "student":
      d.arc(
          [(cx - head_r - 6, head_cy - head_r - 12), (cx + head_r + 6, head_cy + int(head_r * 0.35))],
          start=185,
          end=355,
          fill=accent_rgb + (255,),
          width=max(12, S // 16),
      )
    else:
      d.pieslice(
          [(cx - head_r - 2, head_cy - head_r - 7), (cx + head_r + 2, head_cy + int(head_r * 0.28))],
          start=188,
          end=352,
          fill=prof["hair"] + (255,),
      )

  # Eyes & Blink
  eye_dx = int(head_r * 0.42)
  eye_y = head_cy - int(head_r * 0.08)
  eye_r = max(6, int(head_r * 0.17))
  for idx_e, ex in enumerate((cx - eye_dx, cx + eye_dx)):
    if blink:
      c_e = accent_rgb + (255,) if kind == "robot" else (24, 32, 48, 255)
      d.line([(ex - eye_r, eye_y + 2), (ex + eye_r, eye_y + 2)], fill=c_e, width=max(4, S // 65))
    elif mood == "happy":
      c_e = accent_rgb + (255,) if kind == "robot" else (24, 32, 48, 255)
      d.arc([(ex - eye_r, eye_y - eye_r), (ex + eye_r, eye_y + eye_r)], start=195, end=345, fill=c_e, width=max(4, S // 60))
    elif kind == "robot":
      er = int(eye_r * 1.18) if mood == "excited" else eye_r
      d.ellipse([(ex - er, eye_y - er), (ex + er, eye_y + er)], fill=accent_rgb + (255,))
      d.ellipse([(ex - er // 2, eye_y - er // 2), (ex + 2, eye_y)], fill=(255, 255, 255, 235))
    else:
      er = int(eye_r * 1.14) if mood == "excited" else eye_r
      d.ellipse([(ex - er, eye_y - er), (ex + er, eye_y + er)], fill=(255, 255, 255, 255))
      ir = max(4, int(er * 0.72))
      d.ellipse([(ex - ir, eye_y - ir), (ex + ir, eye_y + ir)], fill=(38, 48, 68, 255))
      pr = max(2, int(er * 0.42))
      d.ellipse([(ex - pr, eye_y - pr), (ex + pr, eye_y + pr)], fill=(10, 14, 24, 255))
      d.ellipse([(ex - er // 2, eye_y - er // 2), (ex, eye_y)], fill=(255, 255, 255, 245))

    if kind != "robot":
      tilt = -4 if (mood == "thinking" and idx_e == 1) else (3 if mood == "excited" else 0)
      brow_y = eye_y - eye_r - (max(8, S // 32) if (mood == "thinking" and idx_e == 1) else max(5, S // 52))
      d.line([(ex - eye_r, brow_y + tilt), (ex + eye_r, brow_y - tilt)], fill=prof["hair"] + (255,), width=max(4, S // 75))

  if prof["glasses"]:
    gw = int(eye_r * 1.65)
    for ex in (cx - eye_dx, cx + eye_dx):
      d.rounded_rectangle([(ex - gw, eye_y - gw), (ex + gw, eye_y + gw)], radius=8, outline=(30, 41, 59, 255), width=max(4, S // 85))
      d.line([(ex - gw + 5, eye_y - gw + 5), (ex - 2, eye_y - gw + 5)], fill=(255, 255, 255, 130), width=max(2, S // 110))
    d.line([(cx - eye_dx + gw, eye_y), (cx + eye_dx - gw, eye_y)], fill=(30, 41, 59, 255), width=max(4, S // 85))

  # Lip-synced Mouth (0=rest smile, 1=half open, 2=wide open)
  mouth_w = int(head_r * 0.42)
  mouth_y = head_cy + int(head_r * 0.36)
  mouth_c = accent_rgb + (255,) if kind == "robot" else (142, 48, 52, 255)
  if m_state == 2 or mood == "excited":
    d.pieslice([(cx - mouth_w, mouth_y - 4), (cx + mouth_w, mouth_y + int(mouth_w * 1.15))], start=0, end=180, fill=mouth_c)
    if kind != "robot":
      d.arc([(cx - mouth_w // 2, mouth_y + 3), (cx + mouth_w // 2, mouth_y + mouth_w)], start=15, end=165, fill=(244, 143, 143, 220), width=max(3, S // 95))
  elif m_state == 1:
    mw = int(mouth_w * 0.78)
    d.ellipse([(cx - mw, mouth_y - 2), (cx + mw, mouth_y + int(mw * 0.72))], fill=mouth_c)
  elif mood == "thinking":
    d.line([(cx - mouth_w // 2, mouth_y + 4), (cx + mouth_w // 2, mouth_y)], fill=mouth_c, width=max(4, S // 75))
  else:
    d.arc([(cx - mouth_w, mouth_y - 8), (cx + mouth_w, mouth_y + mouth_w)], start=15, end=165, fill=mouth_c, width=max(4, S // 65))

  if m_state > 0:
    arc_x = cx + head_r + int(S * 0.05)
    for r_wav in (int(S * 0.05), int(S * 0.085)):
      d.arc([(arc_x - r_wav, head_cy - r_wav), (arc_x + r_wav, head_cy + r_wav)], start=315, end=45, fill=accent_rgb + (200,), width=max(3, S // 95))

  hand_r = max(11, int(S * 0.065))
  if mood in ("pointing", "explaining") or p_mod == 2:
    hy_shift = -int(S * 0.06) if p_mod == 2 else 0
    hx, hy = int(cx + body_w * 0.62), int(S * 0.62) + bob + hy_shift
    d.line([(cx + body_w // 3, int(S * 0.72) + bob), (hx, hy)], fill=prof["outfit"] + (255,), width=max(11, S // 20))
    d.ellipse([(hx - hand_r, hy - hand_r), (hx + hand_r, hy + hand_r)], fill=prof["skin"] + (255,))
    if kind == "human":
      d.line([(hx, hy), (hx + int(S * 0.11), hy - int(S * 0.14))], fill=(226, 232, 240, 255), width=max(4, S // 80))
      tip_x, tip_y = hx + int(S * 0.11), hy - int(S * 0.14)
      d.ellipse([(tip_x - 6, tip_y - 6), (tip_x + 6, tip_y + 6)], fill=accent_rgb + (255,))
    else:
      sp_x, sp_y = hx + int(S * 0.08), hy - int(S * 0.09)
      d.ellipse([(sp_x - 6, sp_y - 6), (sp_x + 6, sp_y + 6)], fill=accent_rgb + (255,))
  elif mood == "thinking":
    hx, hy = int(cx + head_r * 0.45), int(head_cy + head_r * 0.92)
    d.ellipse([(hx - hand_r, hy - hand_r), (hx + hand_r, hy + hand_r)], fill=prof["skin"] + (255,))
    for tx, ty, tr in ((cx + head_r + 16, head_cy - head_r, 8), (cx + head_r + 34, head_cy - head_r - 22, 12)):
      d.ellipse([(tx - tr, ty - tr), (tx + tr, ty + tr)], fill=accent_rgb + (230,))
  elif mood == "excited":
    hx, hy = int(cx + body_w * 0.60), int(S * 0.44) + bob
    d.line([(cx + body_w // 3, int(S * 0.70) + bob), (hx, hy)], fill=prof["outfit"] + (255,), width=max(11, S // 20))
    d.ellipse([(hx - hand_r, hy - hand_r), (hx + hand_r, hy + hand_r)], fill=prof["skin"] + (255,))

  if flip:
    canvas = canvas.transpose(getattr(Image, "Transpose", Image).FLIP_LEFT_RIGHT)

  resample_lanczos = getattr(Image, "Resampling", Image).LANCZOS
  return canvas.resize((size, size), resample_lanczos)


def paste_character(
    img, cx, cy, size, char_type, mood, accent_rgb, soft_rgb, flip=False, pose=0, mouth_state=None, blink=False
):
  """Paste a cached transparent character sprite centered at (cx, cy)."""
  if not char_type or char_type == "none":
    return
  sprite = get_character_sprite(
      char_type,
      mood or "explaining",
      accent_rgb,
      soft_rgb,
      size=int(size),
      flip=flip,
      pose=int(pose) % 3,
      mouth_state=mouth_state,
      blink=blink,
  )
  img.paste(sprite, (int(cx - sprite.width // 2), int(cy - sprite.height // 2)), sprite)
