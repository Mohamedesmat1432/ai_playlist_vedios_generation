"""Layered 2D animation primitives: easing curves, multi-actor caches, and Manim overlays."""

import math
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

from video.easing import ease_in_out, ease_out_back, ease_out_cubic
from visuals.actors_rig import get_character_sprite

try:
  import cv2
  import numpy as np
  HAS_CV2_ANIM = True
except ImportError:
  HAS_CV2_ANIM = False
  cv2 = None  # type: ignore
  np = None  # type: ignore


def compute_camera_transform(
    progress: float, camera_motion: str, width: int, height: int
) -> Tuple[float, float, float]:
  """Return eased (scale, tx, ty) for Ken Burns & social punch-in camera motion."""
  if not camera_motion or camera_motion == "static":
    return 1.0, 0.0, 0.0
  p = max(0.0, min(1.0, float(progress)))
  if camera_motion == "punch_in":
    # Crisp hook overshoot in the first 28% of the shot, then steady micro-drift
    hook_t = min(1.0, p / 0.28)
    scale = 1.0 + 0.062 * ease_out_back(hook_t, overshoot=1.2) + 0.012 * p
    return scale, 0.0, 0.0
  if camera_motion == "snap_zoom":
    snap_t = min(1.0, p / 0.22)
    scale = 1.07 - 0.055 * ease_out_cubic(snap_t)
    return scale, 0.0, 0.0
  eased = ease_in_out(p)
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


def _pil_to_fast_sprite(pil_sp):
  """Convert PIL RGBA sprite into integer fixed-point (premul_u16, inv_alpha_u16, w, h)."""
  arr = np.array(pil_sp.convert("RGBA"), dtype=np.uint8)
  bgr_u16 = arr[:, :, [2, 1, 0]].astype(np.uint16)
  alpha_q = np.clip(np.rint(arr[:, :, 3:4].astype(np.float32) * (256.0 / 255.0)), 0, 256).astype(np.uint16)
  premul = bgr_u16 * alpha_q
  inv_a = 256 - alpha_q
  return premul, inv_a, pil_sp.width, pil_sp.height


def prepare_sprite_rgba_cache(
    actor_meta: Sequence[Any],
    num_visemes: int = 3,
    pulse_scales: Sequence[float] = (1.0,),
) -> Tuple[int, int, Dict[Any, Tuple[Any, Any, int, int]]]:
  """Pre-build fixed-point integer sprite caches across visemes x blink x quantized pulse scales."""
  cx, cy, size, char_type, mood, accent_rgb, soft_rgb, flip, pose = actor_meta[:9]
  cache: Dict[Any, Tuple[Any, Any, int, int]] = {}
  vis_list = (0, 1, 2, 3, 4, 5) if num_visemes >= 6 else (0, 1, 2)
  puppet = None
  if num_visemes >= 6:
    from visuals.character_engine import Puppet2DRigBackend

    puppet = Puppet2DRigBackend(char_id=char_type)

  for m_state in vis_list:
    for blk in (False, True):
      if puppet is not None:
        pil_sp = puppet.render_frame_rgba(
            size=int(size),
            viseme=m_state,
            blink=blk,
            mood=mood or "explaining",
            accent_rgb=tuple(accent_rgb),
            soft_rgb=tuple(soft_rgb),
            flip=bool(flip),
        )
      else:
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
      base_tuple = _pil_to_fast_sprite(pil_sp)
      cache[(m_state, blk)] = base_tuple
      for sc in pulse_scales:
        sc_key = round(float(sc), 3)
        if abs(sc_key - 1.0) < 0.005:
          cache[(m_state, blk, 1.0)] = base_tuple
        else:
          nsw = max(8, int(round(pil_sp.width * sc_key)))
          nsh = max(8, int(round(pil_sp.height * sc_key)))
          resample = getattr(__import__("PIL.Image", fromlist=["Image"]), "Resampling", __import__("PIL.Image", fromlist=["Image"])).BILINEAR
          scaled_im = pil_sp.resize((nsw, nsh), resample=resample)
          cache[(m_state, blk, sc_key)] = _pil_to_fast_sprite(scaled_im)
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
  # Fast integer premultiplied path (bgr_sp = premul_u16, alpha_sp = inv_a_u16)
  if alpha_sp.dtype == np.uint16 and bgr_sp.dtype == np.uint16:
    roi_u16 = frame_bgr[fy0:fy1, fx0:fx1].astype(np.uint16)
    blended = (roi_u16 * alpha_sp[sy0:sy1, sx0:sx1] + bgr_sp[sy0:sy1, sx0:sx1]) >> 8
    frame_bgr[fy0:fy1, fx0:fx1] = np.clip(blended, 0, 255).astype(np.uint8)
    return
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
