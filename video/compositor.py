"""Multi-Layer Scene Compositor supporting looping B-Roll video, Keyframe UI, Actors, and Post-FX."""

import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

from video.easing import Keyframe, sample_keyframe_track
from video.post_fx import apply_post_fx_pipeline, load_cube_lut

try:
  import cv2
  import numpy as np
  HAS_CV2_COMP = True
except ImportError:
  HAS_CV2_COMP = False
  cv2 = None  # type: ignore
  np = None  # type: ignore


def pil_rgba_to_bgr_alpha(pil_img) -> Tuple[Any, Any, int, int]:
  """Convert a PIL RGBA image once to fixed-point (bgr_u16, alpha_q256_u16, w, h)."""
  arr = np.array(pil_img.convert("RGBA"), dtype=np.uint8)
  bgr = arr[:, :, [2, 1, 0]].astype(np.uint16)
  alpha_q = np.clip(np.rint(arr[:, :, 3:4].astype(np.float32) * (256.0 / 255.0)), 0, 256).astype(np.uint16)
  return bgr, alpha_q, pil_img.width, pil_img.height


def composite_bgr_alpha_roi(
    frame_bgr,
    cx: int,
    cy: int,
    bgr_sp,
    alpha_sp,
    sw: int,
    sh: int,
    opacity: float = 1.0,
) -> None:
  """In-place ROI alpha blend onto frame_bgr with optional opacity multiplier."""
  if opacity <= 0.01:
    return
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
  if alpha_sp.dtype == np.uint16 and bgr_sp.dtype == np.uint16:
    roi_u16 = frame_bgr[fy0:fy1, fx0:fx1].astype(np.uint16)
    a_q = alpha_sp[sy0:sy1, sx0:sx1]
    if opacity < 0.999:
      op_q = int(round(max(0.0, min(1.0, float(opacity))) * 256.0))
      a_q = (a_q * op_q) >> 8
    inv_a = 256 - a_q
    blended = (roi_u16 * inv_a + bgr_sp[sy0:sy1, sx0:sx1] * a_q) >> 8
    frame_bgr[fy0:fy1, fx0:fx1] = np.clip(blended, 0, 255).astype(np.uint8)
    return
  roi = frame_bgr[fy0:fy1, fx0:fx1].astype(np.float32)
  a = alpha_sp[sy0:sy1, sx0:sx1]
  if opacity < 0.999:
    a = a * float(opacity)
  blended = roi * (1.0 - a) + bgr_sp[sy0:sy1, sx0:sx1] * a
  frame_bgr[fy0:fy1, fx0:fx1] = np.clip(blended, 0, 255).astype(np.uint8)


class BrollVideoReader:
  """Loops and center-crops a B-Roll MP4 clip to (target_w, target_h) on demand."""

  def __init__(self, video_path: str, target_w: int, target_h: int):
    self.video_path = video_path
    self.target_w = int(target_w)
    self.target_h = int(target_h)
    self._cap = cv2.VideoCapture(video_path) if (HAS_CV2_COMP and video_path and os.path.isfile(video_path)) else None
    self._last_frame = None

  def read_next_bgr(self):
    if self._cap is None or not self._cap.isOpened():
      return self._last_frame
    ok, frame = self._cap.read()
    if not ok or frame is None:
      self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
      ok, frame = self._cap.read()
    if not ok or frame is None:
      return self._last_frame
    fh, fw = frame.shape[:2]
    if fw != self.target_w or fh != self.target_h:
      scale = max(self.target_w / max(1, fw), self.target_h / max(1, fh))
      rw, rh = max(self.target_w, int(round(fw * scale))), max(self.target_h, int(round(fh * scale)))
      resized = cv2.resize(frame, (rw, rh), interpolation=cv2.INTER_LINEAR)
      x0 = max(0, (rw - self.target_w) // 2)
      y0 = max(0, (rh - self.target_h) // 2)
      frame = resized[y0 : y0 + self.target_h, x0 : x0 + self.target_w]
    self._last_frame = frame
    return frame

  def close(self) -> None:
    if self._cap is not None:
      self._cap.release()
      self._cap = None


class LayerCompositor:
  """Composites background/B-Roll, lower-third UI, Manim, Actors, and Post-FX per frame."""

  def __init__(
      self,
      width: int,
      height: int,
      theme_spec: Optional[Any] = None,
      post_fx_flags: Optional[Sequence[str]] = None,
      broll_video_path: Optional[str] = None,
      lower_third_rgba=None,
      rtl: bool = True,
  ):
    self.width = int(width)
    self.height = int(height)
    self.rtl = bool(rtl)
    self.flags = {str(f).strip().lower() for f in (post_fx_flags or []) if str(f).strip()}

    lut_path = getattr(theme_spec, "lut_file", "") if theme_spec is not None else ""
    self.lut_bgr = load_cube_lut(lut_path) if (lut_path and ("lut" in self.flags or not self.flags)) else None
    self.vignette_strength = (
        float(getattr(theme_spec, "vignette_strength", 0.22))
        if (theme_spec is not None and ("vignette" in self.flags or not self.flags))
        else (0.22 if "vignette" in self.flags else 0.0)
    )
    self.grain_strength = (
        float(getattr(theme_spec, "grain_strength", 0.0))
        if (theme_spec is not None and ("film_grain" in self.flags or "grain" in self.flags or not self.flags))
        else (0.03 if ("film_grain" in self.flags or "grain" in self.flags) else 0.0)
    )

    self.broll = BrollVideoReader(broll_video_path, self.width, self.height) if broll_video_path else None
    self.lower_third = pil_rgba_to_bgr_alpha(lower_third_rgba) if lower_third_rgba is not None else None
    self._extra_layers: List[Tuple[Tuple[Any, Any, int, int], int, int, Tuple[Keyframe, ...]]] = []
    self._lt_track = (
        Keyframe(0.0, x=-40 if not rtl else 40, y=0, alpha=0.0),
        Keyframe(0.14, x=0, y=0, alpha=1.0, curve="out_back"),
        Keyframe(0.86, x=0, y=0, alpha=1.0, curve="linear"),
        Keyframe(1.0, x=-24 if not rtl else 24, y=0, alpha=0.0, curve="out_cubic"),
    )

  def add_animated_layer(
      self,
      pil_rgba,
      cx: int,
      cy: int,
      keyframes: Optional[Sequence[Keyframe]] = None,
  ) -> None:
    """Register an independent foreground RGBA layer animated via keyframe easing."""
    if not HAS_CV2_COMP or pil_rgba is None:
      return
    sprite = pil_rgba_to_bgr_alpha(pil_rgba)
    kf_track = tuple(
        keyframes
        or (
            Keyframe(0.0, x=0, y=28, alpha=0.0),
            Keyframe(0.18, x=0, y=0, alpha=1.0, curve="out_back"),
            Keyframe(1.0, x=0, y=0, alpha=1.0, curve="linear"),
        )
    )
    self._extra_layers.append((sprite, int(cx), int(cy), kf_track))

  def composite_extra_layers(self, frame_bgr, progress: float) -> None:
    """Composite any registered keyframed RGBA card/badge layers onto frame_bgr."""
    if not self._extra_layers:
      return
    for (sp_bgr, sp_alpha, sw, sh), base_cx, base_cy, kf_track in self._extra_layers:
      kf = sample_keyframe_track(kf_track, progress)
      composite_bgr_alpha_roi(
          frame_bgr,
          int(round(base_cx + kf.x)),
          int(round(base_cy + kf.y)),
          sp_bgr,
          sp_alpha,
          sw,
          sh,
          opacity=kf.alpha,
      )

  def apply_broll_backdrop(self, frame_bgr, blend_alpha: float = 0.35):
    """Mix a live B-Roll frame beneath or over the backdrop if present."""
    if self.broll is None:
      return frame_bgr
    b_frame = self.broll.read_next_bgr()
    if b_frame is None:
      return frame_bgr
    if blend_alpha >= 0.99:
      return b_frame.copy()
    return cv2.addWeighted(frame_bgr, 1.0 - blend_alpha, b_frame, blend_alpha, 0.0)

  def composite_lower_third(self, frame_bgr, progress: float) -> None:
    self.composite_extra_layers(frame_bgr, progress)
    if self.lower_third is None:
      return
    lt_bgr, lt_alpha, lw, lh = self.lower_third
    kf = sample_keyframe_track(self._lt_track, progress)
    margin = max(24, int(self.width * 0.04))
    base_cx = (self.width - margin - lw // 2) if self.rtl else (margin + lw // 2)
    base_cy = self.height - max(84, int(self.height * 0.14))
    composite_bgr_alpha_roi(
        frame_bgr,
        int(round(base_cx + kf.x)),
        int(round(base_cy + kf.y)),
        lt_bgr,
        lt_alpha,
        lw,
        lh,
        opacity=kf.alpha,
    )

  def apply_post_fx(self, frame_bgr, frame_idx: int = 0):
    return apply_post_fx_pipeline(
        frame_bgr,
        lut_bgr=self.lut_bgr,
        lut_intensity=0.80,
        vignette_strength=self.vignette_strength,
        grain_strength=self.grain_strength,
        frame_idx=frame_idx,
    )

  def close(self) -> None:
    if self.broll is not None:
      self.broll.close()
