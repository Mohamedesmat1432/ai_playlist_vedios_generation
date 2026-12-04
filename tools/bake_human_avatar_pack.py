"""Bake high-detail 3D human studio portraits into lip-sync + blink RGBA packs & repo character packs."""

import json
import math
import os
from typing import Dict, Tuple

from PIL import Image, ImageDraw, ImageFilter

from config import ASSETS_DIR, REPO_DIR

HUMAN_AVATAR_SPECS: Dict[str, dict] = {
    "teacher": {
        "name_ar": "المعلّم (3D بشري)",
        "name_en": "Instructor (3D Human)",
        "ar_voice": "ar-SA-HamedNeural",
        "en_voice": "en-US-GuyNeural",
        "accent": (56, 189, 248),
        "left_eye": (436, 358, 40, 17),
        "right_eye": (585, 358, 40, 17),
        "mouth": (511, 510, 70, 15),
    },
    "hero": {
        "name_ar": "الراوي (3D بشري)",
        "name_en": "Story Host (3D Human)",
        "ar_voice": "ar-AE-HamdanNeural",
        "en_voice": "en-GB-RyanNeural",
        "accent": (251, 191, 36),
        "left_eye": (427, 395, 42, 18),
        "right_eye": (594, 395, 42, 18),
        "mouth": (511, 570, 74, 17),
    },
    "student": {
        "name_ar": "المتعلّم (3D بشري)",
        "name_en": "Learner (3D Human)",
        "ar_voice": "ar-EG-ShakirNeural",
        "en_voice": "en-US-GuyNeural",
        "accent": (52, 211, 153),
        "left_eye": (438, 363, 40, 18),
        "right_eye": (588, 363, 40, 18),
        "mouth": (511, 515, 66, 16),
    },
    "presenter_f": {
        "name_ar": "المقدّمة (3D بشري)",
        "name_en": "Presenter (3D Human)",
        "ar_voice": "ar-EG-SalmaNeural",
        "en_voice": "en-US-AriaNeural",
        "accent": (56, 189, 248),
        "left_eye": (431, 355, 42, 19),
        "right_eye": (591, 355, 42, 19),
        "mouth": (511, 504, 68, 17),
    },
}


def _avg_patch_rgb(im: Image.Image, cx: int, cy: int, rad: int = 8) -> Tuple[int, int, int]:
  r_sum = g_sum = b_sum = cnt = 0
  w, h = im.size
  for y in range(max(0, cy - rad), min(h, cy + rad + 1)):
    for x in range(max(0, cx - rad), min(w, cx + rad + 1)):
      r, g, b = im.getpixel((x, y))[:3]
      r_sum += r
      g_sum += g
      b_sum += b
      cnt += 1
  if cnt == 0:
    return (210, 165, 138)
  return (r_sum // cnt, g_sum // cnt, b_sum // cnt)


def _apply_natural_blink(im: Image.Image, eye_box: Tuple[int, int, int, int]) -> Image.Image:
  """Close eye naturally by blending sampled upper-eyelid skin + curved lash line."""
  cx, cy, rx, ry = eye_box
  out = im.copy()
  # Sample skin tone just above upper lid (below eyebrow)
  lid_rgb = _avg_patch_rgb(im, cx, cy - ry - 6, rad=5)
  lash_rgb = (
      max(18, lid_rgb[0] // 5),
      max(14, lid_rgb[1] // 5),
      max(14, lid_rgb[2] // 5),
  )

  lid_layer = Image.new("RGBA", out.size, (0, 0, 0, 0))
  ld = ImageDraw.Draw(lid_layer)
  # Soft curved closed eyelid dome covering sclera & iris
  pad_x = int(rx * 1.05)
  pad_y = int(ry * 1.15)
  ld.ellipse(
      [(cx - pad_x, cy - pad_y), (cx + pad_x, cy + pad_y)],
      fill=lid_rgb + (248,),
  )
  # Subtle warm crease shadow above lid
  crease_rgb = (max(0, lid_rgb[0] - 28), max(0, lid_rgb[1] - 28), max(0, lid_rgb[2] - 26))
  ld.arc(
      [(cx - pad_x + 4, cy - pad_y + 2), (cx + pad_x - 4, cy + int(pad_y * 0.4))],
      start=195, end=345, fill=crease_rgb + (130,), width=3,
  )
  lid_layer = lid_layer.filter(ImageFilter.GaussianBlur(radius=3.5))

  # Crisp downward-curved lash line
  lash_layer = Image.new("RGBA", out.size, (0, 0, 0, 0))
  lsd = ImageDraw.Draw(lash_layer)
  lsd.arc(
      [(cx - int(rx * 0.96), cy - int(ry * 0.55)), (cx + int(rx * 0.96), cy + int(ry * 0.65))],
      start=12, end=168, fill=lash_rgb + (235,), width=4,
  )
  lash_layer = lash_layer.filter(ImageFilter.GaussianBlur(radius=0.8))

  rgba = out.convert("RGBA")
  rgba = Image.alpha_composite(rgba, lid_layer)
  rgba = Image.alpha_composite(rgba, lash_layer)
  return rgba.convert("RGB")


def _apply_natural_mouth(
    im: Image.Image,
    mouth_box: Tuple[int, int, int, int],
    mouth_state: int,
) -> Image.Image:
  """Animate natural subtle jaw/lower-lip movement (m1/m2) using smooth cosine warp without uncanny blobs."""
  if mouth_state <= 0:
    return im
  cx, cy, rx, _ = mouth_box
  w, h = im.size
  drop_px = 4.0 if mouth_state == 1 else 7.5
  # Smooth local pixel warp around lower lip + chin (no hard oval overlays!)
  x0 = max(0, cx - int(rx * 1.45))
  x1 = min(w, cx + int(rx * 1.45))
  y0 = max(0, cy - 2)
  y1 = min(h, cy + 125)
  out = im.copy()
  src_px = im.load()
  dst_px = out.load()

  # Sample natural lip-shadow color from the portrait's own mouth corner
  lip_col = _avg_patch_rgb(im, cx, cy, rad=3)
  inner_col = (
      max(24, int(lip_col[0] * 0.36)),
      max(12, int(lip_col[1] * 0.28)),
      max(12, int(lip_col[2] * 0.30)),
  )
  seam_rx = rx * (0.48 if mouth_state == 1 else 0.56)
  seam_half_h = 2.6 if mouth_state == 1 else 4.5

  for py in range(y0, y1):
    dy = py - y0
    # Vertical envelope: peaks just below lip seam, fades smoothly to 0 at chin bottom
    if dy < 16:
      vy_env = math.sin((dy / 16.0) * (math.pi * 0.5))
    else:
      vy_env = max(0.0, math.cos(((dy - 16) / max(1.0, (y1 - y0) - 16)) * (math.pi * 0.5)))
    for px in range(x0, x1):
      dx = abs(px - cx) / max(1.0, (x1 - x0) * 0.5)
      if dx >= 1.0:
        continue
      hx_env = 0.5 * (1.0 + math.cos(math.pi * dx))
      shift = drop_px * vy_env * hx_env
      sy_f = max(0.0, min(h - 1.001, py - shift))
      sy_i = int(sy_f)
      frac = sy_f - sy_i
      r0, g0, b0 = src_px[px, sy_i][:3]
      r1, g1, b1 = src_px[px, min(h - 1, sy_i + 1)][:3]
      rr = int(r0 * (1.0 - frac) + r1 * frac)
      gg = int(g0 * (1.0 - frac) + g1 * frac)
      bb = int(b0 * (1.0 - frac) + b1 * frac)

      # Subtle tapered natural oral parting strictly inside central lip seam
      nx = abs(px - cx) / max(1.0, seam_rx)
      if nx < 1.0:
        local_h = seam_half_h * (0.5 * (1.0 + math.cos(math.pi * nx))) ** 1.3
        seam_cy = cy + 1.5 + (local_h * 0.5)
        ny = abs(py - seam_cy) / max(0.5, local_h)
        if ny < 1.0:
          shade_w = (0.5 * (1.0 + math.cos(math.pi * ny))) * (0.55 if mouth_state == 1 else 0.72)
          rr = int(rr * (1.0 - shade_w) + inner_col[0] * shade_w)
          gg = int(gg * (1.0 - shade_w) + inner_col[1] * shade_w)
          bb = int(bb * (1.0 - shade_w) + inner_col[2] * shade_w)
      dst_px[px, py] = (rr, gg, bb)
  return out


def _frame_studio_avatar(rgb_img: Image.Image, accent_rgb: Tuple[int, int, int], size: int = 512) -> Image.Image:
  """Crop to circular studio RGBA avatar with crisp rim light and soft drop shadow."""
  resample = getattr(Image, "Resampling", Image).LANCZOS
  w, h = rgb_img.size
  # Center-weighted bust framing showing full head + shoulders cleanly
  side = int(min(w, h) * 0.90)
  x0 = (w - side) // 2
  y0 = max(0, int((h - side) * 0.18))
  cropped = rgb_img.crop((x0, y0, x0 + side, y0 + side)).resize((size, size), resample).convert("RGBA")

  pad = max(14, size // 24)
  inner_sz = size - pad * 2
  cropped = cropped.resize((inner_sz, inner_sz), resample)

  S2 = inner_sz * 2
  mask2 = Image.new("L", (S2, S2), 0)
  ImageDraw.Draw(mask2).ellipse([(0, 0), (S2 - 1, S2 - 1)], fill=255)
  mask = mask2.resize((inner_sz, inner_sz), resample)
  cropped.putalpha(mask)

  canvas = Image.new("RGBA", (size, size), (0, 0, 0, 0))
  # Subtle outer drop shadow
  sh = Image.new("RGBA", (size, size), (0, 0, 0, 0))
  ImageDraw.Draw(sh).ellipse([(pad + 3, pad + 6), (size - pad + 3, size - pad + 6)], fill=(4, 8, 18, 130))
  sh = sh.filter(ImageFilter.GaussianBlur(radius=7))
  canvas = Image.alpha_composite(canvas, sh)

  canvas.paste(cropped, (pad, pad), cropped)
  d = ImageDraw.Draw(canvas)
  d.ellipse([(pad, pad), (size - pad - 1, size - pad - 1)], outline=accent_rgb + (235,), width=max(4, size // 72))
  return canvas


def bake_human_pack(source_images: Dict[str, str], size: int = 512) -> int:
  """Generate 6 lip-sync/blink PNGs in assets/actors_3d/ and register repo character packs."""
  written = 0
  for cid, src_path in source_images.items():
    if cid not in HUMAN_AVATAR_SPECS or not os.path.isfile(src_path):
      continue
    spec = HUMAN_AVATAR_SPECS[cid]
    base_rgb = Image.open(src_path).convert("RGB")

    # 1. Save full uncropped 1024x1024 portrait into assets/repo/characters/<cid>/
    repo_cdir = os.path.join(REPO_DIR, "characters", cid)
    os.makedirs(repo_cdir, exist_ok=True)
    portrait_dst = os.path.join(repo_cdir, "portrait.png")
    base_rgb.save(portrait_dst, format="PNG")
    char_meta = {
        "character_id": cid,
        "name_ar": spec["name_ar"],
        "name_en": spec["name_en"],
        "backend": "talking_head",
        "ar_voice": spec["ar_voice"],
        "en_voice": spec["en_voice"],
        "style_seed": 202 + written,
        "portrait_file": "portrait.png",
    }
    with open(os.path.join(repo_cdir, "character.json"), "w", encoding="utf-8") as cf:
      json.dump(char_meta, cf, ensure_ascii=False, indent=2)

    # 2. Generate 6 studio RGBA sprites (m0/m1/m2 x open/blink) in assets/actors_3d/<cid>/
    out_dir = os.path.join(ASSETS_DIR, "actors_3d", cid)
    os.makedirs(out_dir, exist_ok=True)
    for m_st in (0, 1, 2):
      mouthed = _apply_natural_mouth(base_rgb, spec["mouth"], m_st)
      for blk, eye_tag in ((False, "open"), (True, "blink")):
        framed_src = mouthed
        if blk:
          framed_src = _apply_natural_blink(framed_src, spec["left_eye"])
          framed_src = _apply_natural_blink(framed_src, spec["right_eye"])
        sprite = _frame_studio_avatar(framed_src, spec["accent"], size=size)
        out_p = os.path.join(out_dir, f"explaining_m{m_st}_{eye_tag}.png")
        sprite.save(out_p, format="PNG")
        written += 1
  return written


if __name__ == "__main__":
  SOURCES = {
      cid: os.path.join(REPO_DIR, "characters", cid, "portrait.png")
      for cid in HUMAN_AVATAR_SPECS
      if os.path.isfile(os.path.join(REPO_DIR, "characters", cid, "portrait.png"))
  }
  count = bake_human_pack(SOURCES, size=512)
  print(f"Baked {count} realistic 3D human avatar sprites across {len(SOURCES)} characters.")
