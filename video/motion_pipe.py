"""OpenCV + NumPy real-time compositor piped directly to FFmpeg stdin (replaces slow MoviePy)."""

import math
import subprocess

from audio.lip_sync import extract_viseme_timeline, extract_word_visemes
from config import get_logger
from video.animator import (
    composite_manim_pip_bgr,
    composite_sprite_bgr,
    compute_camera_transform,
    load_manim_overlay_frames,
    prepare_sprite_rgba_cache,
)
from video.compositor import LayerCompositor
from video.easing import ease_out_cubic
from video.ffmpeg_utils import detect_hardware_encoder, get_video_encode_args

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


_PULSE_SCALES = (1.0, 1.015, 1.03, 1.045)


def _select_pulse_frame(scache, mouth: int, blink: bool, energy: float, speaking: bool):
  """Lookup pre-scaled quantized sprite without any per-frame cv2.resize."""
  if not speaking or mouth <= 0 or energy <= 0.25:
    sc_key = 1.0
  else:
    target = 1.0 + min(0.045, 0.045 * energy)
    sc_key = min(_PULSE_SCALES, key=lambda s: abs(s - target))
  return scache.get((mouth, blink, sc_key)) or scache.get((mouth, blink)) or scache.get((min(2, mouth), blink))


def _apply_camera_motion(frame_bgr, progress: float, camera_motion: str):
  """Smooth eased sub-pixel OpenCV affine zoom/pan without mirror artifacts."""
  if not camera_motion or camera_motion == "static":
    return frame_bgr
  H, W = frame_bgr.shape[:2]
  scale, tx, ty = compute_camera_transform(progress, camera_motion, W, H)
  M = np.float32([
      [scale, 0.0, (W * (1.0 - scale) * 0.5) + tx],
      [0.0, scale, (H * (1.0 - scale) * 0.5) + ty],
  ])
  return cv2.warpAffine(frame_bgr, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def _build_actor_caches(actor_meta):
  """Normalize actor_meta into ('beats', [...]) or ('dialogue', [...]) using 6 visemes & cached scales."""
  if not actor_meta:
    return None
  # Multi-actor dialogue dict: {"kind": "dialogue", "actors": [meta0, meta1, ...]}
  if isinstance(actor_meta, dict) and actor_meta.get("kind") == "dialogue":
    actors = [
        prepare_sprite_rgba_cache(m, num_visemes=6, pulse_scales=_PULSE_SCALES)
        for m in actor_meta.get("actors", []) if m
    ]
    return ("dialogue", actors) if actors else None
  # Per-beat pose list: {"kind": "beats", "beats": [meta0, meta1, ...]}
  if isinstance(actor_meta, dict) and actor_meta.get("kind") == "beats":
    beats = [
        prepare_sprite_rgba_cache(m, num_visemes=6, pulse_scales=_PULSE_SCALES)
        for m in actor_meta.get("beats", []) if m
    ]
    return ("beats", beats) if beats else None
  # Legacy single 9-tuple
  if isinstance(actor_meta, (list, tuple)) and len(actor_meta) >= 9 and not isinstance(actor_meta[0], (list, tuple)):
    return ("beats", [prepare_sprite_rgba_cache(actor_meta, num_visemes=6, pulse_scales=_PULSE_SCALES)])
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
    theme_spec=None,
    post_fx=None,
    broll_video_path=None,
    lower_third_rgba=None,
    extra_layers=None,
    rtl=True,
    shot_type="auto",
    word_timings=None,
    talking_head_clip=None,
    is_fullbleed=False,
):
  """Animate camera + multi-actor lip-sync/blinking + Manim PiP + Post-FX at C-speed and pipe raw BGR."""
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

  has_fx = bool(
      post_fx or theme_spec is not None or broll_video_path or lower_third_rgba is not None or extra_layers or talking_head_clip
  )
  # Fast skip: if there is zero camera motion, zero actors, zero Manim, and zero Post-FX, let FFmpeg encode static frames directly
  if (not camera_motion or camera_motion == "static") and actor_bundle is None and not manim_frames and not has_fx:
    return False

  th_cap = None
  th_mask_u16 = None
  th_inv_u16 = None
  th_ring_bgr = None
  th_ring_a = None
  th_target_sz = 128
  if talking_head_clip and actor_bundle is not None:
    import os as _os
    if _os.path.isfile(talking_head_clip):
      cap_try = cv2.VideoCapture(talking_head_clip)
      if cap_try.isOpened():
        th_cap = cap_try
        _, first_actors = actor_bundle
        if first_actors:
          _, _, sc0 = first_actors[0]
          sample_sp = next(iter(sc0.values()), None)
          if sample_sp is not None:
            th_target_sz = max(64, int(sample_sp[2]))
        m_u8 = np.zeros((th_target_sz, th_target_sz), dtype=np.uint8)
        rad = max(12, th_target_sz // 2 - 4)
        cv2.circle(m_u8, (th_target_sz // 2, th_target_sz // 2), rad, 255, -1, lineType=cv2.LINE_AA)
        th_mask_u16 = np.clip(np.rint(m_u8[:, :, None].astype(np.float32) * (256.0 / 255.0)), 0, 256).astype(np.uint16)
        th_inv_u16 = 256 - th_mask_u16
        acc = getattr(theme_spec, "accent", (56, 189, 248)) if theme_spec is not None else (56, 189, 248)
        ring_u8 = np.zeros((th_target_sz, th_target_sz), dtype=np.uint8)
        cv2.circle(ring_u8, (th_target_sz // 2, th_target_sz // 2), rad, 255, max(2, th_target_sz // 42), lineType=cv2.LINE_AA)
        th_ring_a = np.clip(np.rint(ring_u8[:, :, None].astype(np.float32) * (256.0 / 255.0)), 0, 256).astype(np.uint16)
        th_ring_bgr = np.zeros((th_target_sz, th_target_sz, 3), dtype=np.uint16)
        th_ring_bgr[:, :] = (int(acc[2]), int(acc[1]), int(acc[0]))

  compositor = (
      LayerCompositor(
          W, H,
          theme_spec=theme_spec,
          post_fx_flags=post_fx,
          broll_video_path=broll_video_path,
          lower_third_rgba=lower_third_rgba,
          rtl=rtl,
      )
      if has_fx
      else None
  )
  if compositor is not None and extra_layers:
    for item in extra_layers:
      if isinstance(item, (list, tuple)) and len(item) >= 3:
        kf = item[3] if len(item) >= 4 else None
        compositor.add_animated_layer(item[0], item[1], item[2], keyframes=kf)

  speech_env = (
      extract_word_visemes(word_timings, fps, n_frames, audio_path=aud_p)
      if word_timings
      else extract_viseme_timeline(aud_p, fps, n_frames)
  )

  aud_filter = f"apad=pad_dur={pad_sec:.4f}" if pad_sec > 0.005 else "anull"
  enc = "libx264" if preset == "ultrafast" else detect_hardware_encoder()
  v_args = get_video_encode_args(enc, preset, crf, threads=ffmpeg_threads)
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
      *v_args,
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
    broll_alpha = 0.92 if shot_type == "broll_fullscreen" else 0.26

    for f_i in range(n_frames):
      progress = min(1.0, f_i / max(1, n_frames - 1))
      step_pos = min(n_steps - 1, int(f_i / max(1.0, step_span)))
      next_pos = min(n_steps - 1, step_pos + 1)

      base_frame = loaded_bgr[step_pos]
      # Smooth eased slide-up + blend reveal between bullet beats
      if step_pos < n_steps - 1:
        step_end = (step_pos + 1) * step_span
        dist_to_cut = step_end - f_i
        if 0 <= dist_to_cut < fade_frames:
          alpha_next = ease_out_cubic(1.0 - (dist_to_cut / max(1, fade_frames)))
          dy = int(round((1.0 - alpha_next) * 14))
          nxt = loaded_bgr[next_pos]
          if dy > 0 and H > 40:
            shifted = np.empty_like(nxt)
            shifted[: H - dy] = nxt[dy:]
            shifted[H - dy :] = nxt[H - 1 : H]
            nxt = shifted
          base_frame = cv2.addWeighted(loaded_bgr[step_pos], 1.0 - alpha_next, nxt, alpha_next, 0.0)

      if compositor is not None and compositor.broll is not None:
        base_frame = compositor.apply_broll_backdrop(base_frame, blend_alpha=broll_alpha)

      # Only warp full-frame camera on full-bleed/cinema/hook beats so structured titles/footers never clip off screen
      allow_full_warp = bool(is_fullbleed or shot_type == "broll_fullscreen" or camera_motion in ("punch_in", "snap_zoom"))
      out_frame = _apply_camera_motion(base_frame, progress, camera_motion) if allow_full_warp else base_frame
      if out_frame is base_frame and (actor_bundle is not None or manim_frames or (compositor is not None and (compositor.lower_third is not None or compositor._extra_layers or compositor.broll is not None))):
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
            bgr_sp, alpha_sp, sw, sh = _select_pulse_frame(scache, sp_mouth, sp_blink, energy, is_speaking)
            _composite_sprite_bgr(out_frame, acx, acy + bob_y, bgr_sp, alpha_sp, sw, sh)
        else:
          beat_idx = min(len(actor_list) - 1, step_pos)
          acx, acy, scache = actor_list[beat_idx]
          used_th = False
          if th_cap is not None and th_mask_u16 is not None:
            ok_th, th_fr = th_cap.read()
            if not ok_th or th_fr is None:
              th_cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
              ok_th, th_fr = th_cap.read()
            if ok_th and th_fr is not None:
              th_res = cv2.resize(th_fr, (th_target_sz, th_target_sz), interpolation=cv2.INTER_LINEAR).astype(np.uint16)
              premul_th = th_res * th_mask_u16
              _composite_sprite_bgr(out_frame, acx, acy, premul_th, th_inv_u16, th_target_sz, th_target_sz)
              _composite_sprite_bgr(out_frame, acx, acy, th_ring_bgr * th_ring_a, 256 - th_ring_a, th_target_sz, th_target_sz)
              used_th = True
          if not used_th:
            bob_y = int(round(math.sin(2.0 * math.pi * f_i / max(12, fps * 1.4)) * (2.5 + 2.0 * energy)))
            bgr_sp, alpha_sp, sw, sh = _select_pulse_frame(scache, m_state, is_blink, energy, m_state > 0)
            _composite_sprite_bgr(out_frame, acx, acy + bob_y, bgr_sp, alpha_sp, sw, sh)

      if compositor is not None:
        compositor.composite_lower_third(out_frame, progress)
        out_frame = compositor.apply_post_fx(out_frame, frame_idx=f_i)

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
  finally:
    if th_cap is not None:
      th_cap.release()
    if compositor is not None:
      compositor.close()
    for stream in (proc.stdin, proc.stderr):
      if stream is not None:
        try:
          stream.close()
        except OSError:
          pass
