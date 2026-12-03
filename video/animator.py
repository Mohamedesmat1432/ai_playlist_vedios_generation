"""Layered 2D animation primitives: easing curves, multi-actor caches, and Manim overlays."""

import math
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

from visuals.actors_rig import get_character_sprite

try:
  import cv2
  import numpy as np
  HAS_CV2_ANIM = True
except ImportError:
  HAS_CV2_ANIM = False
  cv2 = None  # type: ignore
  np = None  # type: ignore


def ease_in_out(t: float) -> float:
  """Smooth cubic Hermite easing in [0.0, 1.0]."""
  x = max(0.0, min(1.0, float(t)))
  return x * x * (3.0 - 2.0 * x)


def ease_out_cubic(t: float) -> float:
  x = max(0.0, min(1.0, float(t)))
  return 1.0 - ((1.0 - x) ** 3)


def compute_camera_transform(
    progress: float, camera_motion: str, width: int, height: int
) -> Tuple[float, float, float]:
  """Return eased (scale, tx, ty) for Ken Burns camera motion."""
  if not camera_motion or camera_motion == "static":
    return 1.0, 0.0, 0.0
  eased = ease_in_out(progress)
  if camera_motion == "zoom_out":
    scale = 1.06 - 0.06 * eased
    tx, ty = 0.0, 0.0
  elif camera_motion == "pan_lr":
    scale = 1.06
    max_shift = width * 0.025
    tx = -max_shift + (2.0 * max_shift * eased)
    ty = 0.0
  else:  # zoom_in / auto
    scale = 1.0 + 0.055 * eased
    tx, ty = 0.0, 0.0
  return scale, tx, ty


def prepare_sprite_rgba_cache(actor_meta: Sequence[Any]) -> Tuple[int, int, Dict[Tuple[int, bool], Tuple[Any, Any, int, int]]]:
  """Pre-build NumPy (bgr, alpha) tuples for 3 mouth states x blink on an actor."""
  cx, cy, size, char_type, mood, accent_rgb, soft_rgb, flip, pose = actor_meta[:9]
  cache = {}
  for m_state in (0, 1, 2):
    for blk in (False, True):
      pil_sp = get_character_sprite(
          char_type,
          mood or "explaining",
          tuple(accent_rgb),
          tuple(soft_rgb),
          size=int(size),
          flip=bool(flip),
          pose=int(pose),
          mouth_state=m_state,
          blink=blk,
      )
      arr = np.array(pil_sp, dtype=np.uint8)
      bgr = arr[:, :, [2, 1, 0]].astype(np.float32)
      alpha = (arr[:, :, 3:4].astype(np.float32)) / 255.0
      cache[(m_state, blk)] = (bgr, alpha, pil_sp.width, pil_sp.height)
  return int(cx), int(cy), cache


def composite_sprite_bgr(frame_bgr, cx: int, cy: int, bgr_sp, alpha_sp, sw: int, sh: int) -> None:
  H, W = frame_bgr.shape[:2]
  x0 = int(cx - sw // 2)
  y0 = int(cy - sh // 2)
  x1, y1 = x0 + sw, y0 + sh
  fx0, fy0 = max(0, x0), max(0, y0)
  fx1, fy1 = min(W, x1), min(H, y1)
  if fx1 <= fx0 or fy1 <= fy0:
    return
  sx0, sy0 = fx0 - x0, fy0 - y0
  sx1, sy1 = sx0 + (fx1 - fx0), sy0 + (fy1 - fy0)
  roi = frame_bgr[fy0:fy1, fx0:fx1].astype(np.float32)
  a = alpha_sp[sy0:sy1, sx0:sx1]
  blended = roi * (1.0 - a) + bgr_sp[sy0:sy1, sx0:sx1] * a
  frame_bgr[fy0:fy1, fx0:fx1] = np.clip(blended, 0, 255).astype(np.uint8)


def load_manim_overlay_frames(
    manim_mp4_path: Optional[str],
    target_w: int,
    target_h: int,
    max_frames: int = 180,
) -> List[Any]:
  """Load resized BGR frames from a cached Manim MP4 clip for PiP/overlay compositing."""
  if not (HAS_CV2_ANIM and manim_mp4_path and os.path.exists(manim_mp4_path)):
    return []
  cap = cv2.VideoCapture(manim_mp4_path)
  frames: List[Any] = []
  try:
    while len(frames) < max_frames:
      ok, frame = cap.read()
      if not ok or frame is None:
        break
      resized = cv2.resize(frame, (int(target_w), int(target_h)), interpolation=cv2.INTER_AREA)
      frames.append(resized)
  finally:
    cap.release()
  return frames


def composite_manim_pip_bgr(frame_bgr, manim_frame_bgr, x: int, y: int) -> None:
  """Composite a framed Manim animation PiP card onto frame_bgr with subtle border."""
  H, W = frame_bgr.shape[:2]
  mh, mw = manim_frame_bgr.shape[:2]
  if x + mw > W or y + mh > H or x < 0 or y < 0:
    return
  frame_bgr[y : y + mh, x : x + mw] = manim_frame_bgr
  cv2.rectangle(frame_bgr, (x, y), (x + mw - 1, y + mh - 1), (56, 189, 248), 2)
