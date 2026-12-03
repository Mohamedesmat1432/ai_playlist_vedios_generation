"""OpenCV + NumPy real-time compositor piped directly to FFmpeg stdin (replaces slow MoviePy)."""

import math
import subprocess

from audio.lip_sync import extract_speech_envelope
from config import get_logger
from video.animator import (
    composite_manim_pip_bgr,
    composite_sprite_bgr,
    compute_camera_transform,
    load_manim_overlay_frames,
    prepare_sprite_rgba_cache,
)

_LOGGER = get_logger("video.motion_pipe")

try:
  import cv2
  import numpy as np
  HAS_OPENCV_PIPE = True
except ImportError:
  HAS_OPENCV_PIPE = False
  cv2 = None  # type: ignore
  np = None  # type: ignore


def _prepare_sprite_rgba_cache(actor_meta):
  return prepare_sprite_rgba_cache(actor_meta)


def _composite_sprite_bgr(frame_bgr, cx, cy, bgr_sp, alpha_sp, sw, sh):
  composite_sprite_bgr(frame_bgr, cx, cy, bgr_sp, alpha_sp, sw, sh)


def _apply_camera_motion(frame_bgr, progress: float, camera_motion: str):
  """Smooth eased sub-pixel OpenCV affine zoom/pan (1.00x - 1.07x)."""
  if not camera_motion or camera_motion == "static":
    return frame_bgr
  H, W = frame_bgr.shape[:2]
  scale, tx, ty = compute_camera_transform(progress, camera_motion, W, H)
  M = np.float32([
      [scale, 0.0, (W * (1.0 - scale) * 0.5) + tx],
      [0.0, scale, (H * (1.0 - scale) * 0.5) + ty],
  ])
  return cv2.warpAffine(frame_bgr, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)


def _build_actor_caches(actor_meta):
  """Normalize actor_meta into ('beats', [...]) or ('dialogue', [...]) or None."""
  if not actor_meta:
    return None
  # Multi-actor dialogue dict: {"kind": "dialogue", "actors": [meta0, meta1, ...]}
  if isinstance(actor_meta, dict) and actor_meta.get("kind") == "dialogue":
    actors = [prepare_sprite_rgba_cache(m) for m in actor_meta.get("actors", []) if m]
    return ("dialogue", actors) if actors else None
  # Per-beat pose list: {"kind": "beats", "beats": [meta0, meta1, ...]}
  if isinstance(actor_meta, dict) and actor_meta.get("kind") == "beats":
    beats = [prepare_sprite_rgba_cache(m) for m in actor_meta.get("beats", []) if m]
    return ("beats", beats) if beats else None
  # Legacy single 9-tuple
  if isinstance(actor_meta, (list, tuple)) and len(actor_meta) >= 9 and not isinstance(actor_meta[0], (list, tuple)):
    return ("beats", [prepare_sprite_rgba_cache(actor_meta)])
  return None


def encode_animated_segment_pipe(
    idx,
    frames,
    aud_p,
    dur,
    seg_mkv,
    fps,
    preset,
    crf,
    exact_dur,
    n_frames,
    pad_sec,
    camera_motion="zoom_in",
    actor_meta=None,
    ffmpeg_threads=2,
    manim_clip=None,
):
  """Animate camera + multi-actor lip-sync/blinking + Manim PiP at C-speed and pipe raw BGR."""
  if not HAS_OPENCV_PIPE:
    return False

  loaded_bgr = []
  for fp in frames:
    im_bgr = cv2.imread(fp, cv2.IMREAD_COLOR)
    if im_bgr is None:
      return False
    loaded_bgr.append(im_bgr)

  H, W = loaded_bgr[0].shape[:2]
  n_steps = len(loaded_bgr)
  actor_bundle = _build_actor_caches(actor_meta)
  manim_w = max(200, int(W * 0.30))
  manim_h = max(120, int(manim_w * 9 / 16))
  manim_frames = load_manim_overlay_frames(manim_clip, manim_w, manim_h) if manim_clip else []

  # Fast skip: if there is zero camera motion, zero actors, and zero Manim overlay, let FFmpeg encode static frames directly
  if (not camera_motion or camera_motion == "static") and actor_bundle is None and not manim_frames:
    return False

  speech_env = extract_speech_envelope(aud_p, fps, n_frames)

  aud_filter = f"apad=pad_dur={pad_sec:.4f}" if pad_sec > 0.005 else "anull"
  cmd = [
      "ffmpeg",
      "-y",
      "-f",
      "rawvideo",
      "-vcodec",
      "rawvideo",
      "-pix_fmt",
      "bgr24",
      "-s",
      f"{W}x{H}",
      "-r",
      str(fps),
      "-i",
      "-",
      "-i",
      aud_p,
      "-af",
      aud_filter,
      "-frames:v",
      str(n_frames),
      "-c:v",
      "libx264",
      "-preset",
      preset,
      "-crf",
      str(crf),
      "-threads",
      str(max(1, int(ffmpeg_threads))),
      "-c:a",
      "pcm_s16le",
      "-ar",
      "44100",
      "-ac",
      "1",
      "-pix_fmt",
      "yuv420p",
      "-t",
      f"{exact_dur:.4f}",
      seg_mkv,
  ]

  proc = subprocess.Popen(
      cmd,
      stdin=subprocess.PIPE,
      stdout=subprocess.DEVNULL,
      stderr=subprocess.PIPE,
  )
  try:
    speech_frames = max(1, round(dur * fps))
    fade_frames = max(2, min(int(fps * 0.28), speech_frames // max(1, n_steps * 2)))
    step_span = speech_frames / max(1, n_steps)

    for f_i in range(n_frames):
      progress = min(1.0, f_i / max(1, n_frames - 1))
      step_pos = min(n_steps - 1, int(f_i / max(1.0, step_span)))
      next_pos = min(n_steps - 1, step_pos + 1)

      base_frame = loaded_bgr[step_pos]
      # Smooth cross-dissolve between reveal beats
      if step_pos < n_steps - 1:
        step_end = (step_pos + 1) * step_span
        dist_to_cut = step_end - f_i
        if 0 <= dist_to_cut < fade_frames:
          alpha_next = 1.0 - (dist_to_cut / max(1, fade_frames))
          base_frame = cv2.addWeighted(
              loaded_bgr[step_pos], 1.0 - alpha_next, loaded_bgr[next_pos], alpha_next, 0.0
          )

      out_frame = _apply_camera_motion(base_frame, progress, camera_motion)
      if out_frame is base_frame:
        out_frame = base_frame.copy()

      if manim_frames:
        mf = manim_frames[min(len(manim_frames) - 1, f_i)]
        mx = W - manim_w - 28
        my = H - manim_h - 62
        composite_manim_pip_bgr(out_frame, mf, mx, my)

      if actor_bundle is not None:
        bundle_kind, actor_list = actor_bundle
        m_state, energy = speech_env[f_i] if f_i < len(speech_env) else (0, 0.0)
        blink_period = max(24, int(fps * 3.6))
        is_blink = (f_i % blink_period) in (blink_period - 2, blink_period - 1)
        if bundle_kind == "dialogue":
          # Render each dialogue speaker revealed so far; active speaker tracks current beat step
          visible_speakers = min(len(actor_list), step_pos + 1)
          for sp_i in range(visible_speakers):
            acx, acy, scache = actor_list[sp_i]
            is_speaking = (sp_i == min(step_pos, len(actor_list) - 1))
            sp_mouth = m_state if is_speaking else 0
            sp_blink = (f_i % (blink_period + sp_i * 7)) in (blink_period + sp_i * 7 - 2, blink_period + sp_i * 7 - 1)
            bob_y = int(round(math.sin(2.0 * math.pi * f_i / max(12, fps * 1.4)) * (2.2 * energy))) if is_speaking else 0
            bgr_sp, alpha_sp, sw, sh = scache[(sp_mouth, sp_blink)]
            _composite_sprite_bgr(out_frame, acx, acy + bob_y, bgr_sp, alpha_sp, sw, sh)
        else:
          beat_idx = min(len(actor_list) - 1, step_pos)
          acx, acy, scache = actor_list[beat_idx]
          bob_y = int(round(math.sin(2.0 * math.pi * f_i / max(12, fps * 1.4)) * (2.5 + 2.0 * energy)))
          bgr_sp, alpha_sp, sw, sh = scache[(m_state, is_blink)]
          _composite_sprite_bgr(out_frame, acx, acy + bob_y, bgr_sp, alpha_sp, sw, sh)

      proc.stdin.write(memoryview(out_frame.data))
    proc.stdin.close()
    stderr_bytes = proc.stderr.read() if proc.stderr else b""
    ret = proc.wait()
    if ret != 0:
      err_tail = stderr_bytes.decode("utf-8", errors="replace")[-500:]
      _LOGGER.warning("OpenCV pipe FFmpeg failed (seg %d, code %d): %s", idx, ret, err_tail)
    return ret == 0
  except Exception as err:
    _LOGGER.warning("OpenCV pipe exception on segment %d: %s", idx, err)
    try:
      proc.kill()
      proc.wait()
    except Exception:
      pass
    return False
