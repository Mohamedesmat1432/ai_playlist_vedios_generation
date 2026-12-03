"""Actor Rig Engine: SVG / Pre-baked Blender 3D / Built-in Studio Vector Actors with lip-sync."""

from functools import lru_cache
from io import BytesIO
import os
import re

from PIL import Image, ImageDraw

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
}

CHAR_LABELS_AR = {
    "teacher": "المعلّم",
    "robot": "المساعد الذكي",
    "student": "المتعلّم",
    "hero": "الراوي",
}
CHAR_LABELS_EN = {
    "teacher": "Instructor",
    "robot": "AI Guide",
    "student": "Learner",
    "hero": "Story Host",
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


def _try_load_external_actor(
    char_type: str, mood: str, size: int, mouth_state: int = 0, blink: bool = False
):
  """Check pre-baked 3D PNG or state-aware SVG actor pack inside assets/."""
  resample = getattr(Image, "Resampling", Image).LANCZOS
  m_st = max(0, min(2, int(mouth_state)))
  eye_tag = "blink" if blink else "open"

  for folder, exts in (("actors_3d", (".png",)), ("actors_svg", (".svg",))):
    base_dir = os.path.join(ASSETS_DIR, folder, char_type)
    if not os.path.isdir(base_dir):
      continue
    candidate_names = [
        f"{mood}_m{m_st}_{eye_tag}",
        f"{mood}_m{m_st}",
        f"{mood}",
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
          if ext == ".png":
            return Image.open(p).convert("RGBA").resize((size, size), resample)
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
