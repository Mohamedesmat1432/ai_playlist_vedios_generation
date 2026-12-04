"""Unified Character Engine: 2D Layered Puppet Rig, Pre-baked 3D Alpha Clips, and Talking-Head."""

import math
import os
from typing import Any, Dict, Optional, Tuple

from PIL import Image, ImageDraw

from assets.repo import CharacterPackSpec, StudioRepository
from visuals.actors_rig import get_character_sprite, is_photorealistic_actor

try:
  import cv2
  import numpy as np
  HAS_CV2_CHAR = True
except ImportError:
  HAS_CV2_CHAR = False
  cv2 = None  # type: ignore
  np = None  # type: ignore


class Puppet2DRigBackend:
  """Layered 2D Puppet Renderer with 6-viseme mouth shapes, blinking, head tilt, and breathing."""

  def __init__(self, char_id: str = "teacher", pack: Optional[CharacterPackSpec] = None):
    self.char_id = char_id
    self.pack = pack
    self._cache: Dict[Tuple[int, bool, str], Tuple[Any, Any, int, int]] = {}

  def _draw_6viseme_mouth(self, draw: ImageDraw.ImageDraw, cx: int, my: int, mw: int, viseme: int, col) -> None:
    v = int(viseme) % 6
    if v == 0:  # rest smile
      draw.arc([(cx - mw, my - 4), (cx + mw, my + mw // 2 + 4)], start=15, end=165, fill=col, width=4)
    elif v == 1:  # narrow E/I
      draw.rounded_rectangle([(cx - mw, my - 3), (cx + mw, my + 7)], radius=5, fill=col)
      draw.line([(cx - mw + 4, my), (cx + mw - 4, my)], fill=(250, 252, 255, 240), width=2)
    elif v == 2:  # wide A
      draw.chord([(cx - mw, my - 6), (cx + mw, my + mw + 4)], start=0, end=180, fill=col)
      draw.ellipse([(cx - mw // 2, my + 4), (cx + mw // 2, my + mw // 2 + 2)], fill=(230, 108, 120, 255))
    elif v == 3:  # round O/U
      r = max(6, int(mw * 0.52))
      draw.ellipse([(cx - r, my - 2), (cx + r, my + r * 2 - 2)], fill=col)
    elif v == 4:  # labiodental F/V
      draw.rounded_rectangle([(cx - int(mw * 0.85), my - 2), (cx + int(mw * 0.85), my + 6)], radius=3, fill=(250, 252, 255, 245), outline=col, width=2)
    else:  # sibilant S/SH
      draw.rounded_rectangle([(cx - int(mw * 0.9), my - 2), (cx + int(mw * 0.9), my + 8)], radius=4, fill=(245, 248, 255, 245), outline=col, width=2)

  def render_frame_rgba(
      self,
      size: int = 220,
      viseme: int = 0,
      blink: bool = False,
      mood: str = "explaining",
      accent_rgb: Tuple[int, int, int] = (56, 189, 248),
      soft_rgb: Tuple[int, int, int] = (14, 48, 78),
      head_tilt_deg: float = 0.0,
      flip: bool = False,
  ) -> Image.Image:
    # Base studio avatar from actors_rig (mapped viseme -> 3-state base)
    m_map = {0: 0, 1: 1, 2: 2, 3: 2, 4: 1, 5: 1}
    base = get_character_sprite(
        self.char_id,
        mood,
        accent_rgb,
        soft_rgb,
        size=int(size),
        flip=False,
        pose=1 if viseme in (2, 3) else 0,
        mouth_state=m_map.get(int(viseme), 0),
        blink=blink,
    ).copy()
    # Never paint flat 2D vector mouths on top of photorealistic human portraits
    if self.char_id != "robot" and not is_photorealistic_actor(self.char_id) and viseme in (3, 4, 5):
      d = ImageDraw.Draw(base)
      cx = base.width // 2
      my = int(base.height * 0.48)
      mw = max(8, int(base.width * 0.07))
      self._draw_6viseme_mouth(d, cx, my, mw, viseme, (124, 30, 42, 255))
    elif is_photorealistic_actor(self.char_id) and viseme > 0:
      # Subtle speaking glow halo on active human speech visemes instead of cartoon shapes
      d = ImageDraw.Draw(base)
      pad = max(4, base.width // 26)
      ring_w = max(2, base.width // 56)
      d.ellipse(
          [(pad, pad), (base.width - pad - 1, base.height - pad - 1)],
          outline=tuple(accent_rgb[:3]) + (250 if viseme in (2, 3) else 200,),
          width=ring_w,
      )
    if abs(head_tilt_deg) > 0.2:
      resample = getattr(Image, "Resampling", Image).BICUBIC
      base = base.rotate(head_tilt_deg, resample=resample, expand=False)
    if flip:
      base = base.transpose(getattr(Image, "Transpose", Image).FLIP_LEFT_RIGHT)
    return base

  def get_cached_bgr_alpha(
      self,
      size: int,
      viseme: int,
      blink: bool,
      mood: str,
      accent_rgb: Tuple[int, int, int],
      soft_rgb: Tuple[int, int, int],
      flip: bool = False,
  ):
    key = (int(viseme), bool(blink), f"{mood}:{size}:{flip}")
    if key not in self._cache:
      pil_im = self.render_frame_rgba(
          size=size, viseme=viseme, blink=blink, mood=mood,
          accent_rgb=accent_rgb, soft_rgb=soft_rgb, flip=flip,
      )
      arr = np.array(pil_im, dtype=np.uint8)
      bgr = arr[:, :, [2, 1, 0]].astype(np.float32)
      alpha = arr[:, :, 3:4].astype(np.float32) / 255.0
      self._cache[key] = (bgr, alpha, pil_im.width, pil_im.height)
    return self._cache[key]


class Prebaked3DVideoBackend:
  """Streams pre-baked 3D character alpha/chroma clips from assets/repo/characters/."""

  def __init__(self, pack: CharacterPackSpec, mood: str = "explaining"):
    self.pack = pack
    clip_p = pack.clips.get(mood) or pack.clips.get("explaining") or next(iter(pack.clips.values()), "")
    self.clip_path = clip_p if (clip_p and os.path.isfile(clip_p)) else ""
    self._cap = cv2.VideoCapture(self.clip_path) if (HAS_CV2_CHAR and self.clip_path) else None

  def is_ready(self) -> bool:
    return self._cap is not None and self._cap.isOpened()

  def read_frame_bgr_alpha(self, target_size: int):
    if not self.is_ready():
      return None
    ok, frame = self._cap.read()
    if not ok or frame is None:
      self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
      ok, frame = self._cap.read()
    if not ok or frame is None:
      return None
    resized = cv2.resize(frame, (int(target_size), int(target_size)), interpolation=cv2.INTER_LINEAR)
    bgr = resized.astype(np.float32)
    # Treat near-black background as transparent alpha when alpha channel isn't exposed by VideoCapture
    luma = np.max(resized, axis=2)
    alpha = (luma > 12).astype(np.float32)[:, :, None]
    return bgr, alpha, int(target_size), int(target_size)

  def close(self) -> None:
    if self._cap is not None:
      self._cap.release()
      self._cap = None


def resolve_character_backend(
    char_id: str,
    mood: str = "explaining",
    repo: Optional[StudioRepository] = None,
):
  """Resolve best available character renderer (Pre-baked 3D -> Puppet 2D Rig)."""
  r = repo or StudioRepository()
  pack = r.get_character_pack(char_id)
  if pack and pack.backend == "prebaked_3d" and pack.clips:
    b3d = Prebaked3DVideoBackend(pack, mood=mood)
    if b3d.is_ready():
      return b3d
  return Puppet2DRigBackend(char_id=char_id, pack=pack)
