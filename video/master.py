"""FFmpeg Video Mastering Pipeline: parallel encoding, xfade/acrossfade, mood BGM, SRT & ZIP."""

from concurrent.futures import ThreadPoolExecutor
import os
import shutil
import subprocess
import zipfile

from audio.tts_router import get_audio_duration
from config import get_logger
from schemas.plan import VIDEO_QUALITY_PRESETS
from video.ffmpeg_utils import (
    build_ducked_audio_mix_filter,
    calc_segment_worker_budget,
    merge_segments_hierarchical_xfade,
    normalize_video_clip_segment,
    run_ffmpeg as _run_ffmpeg,
)
from video.motion_pipe import HAS_OPENCV_PIPE, encode_animated_segment_pipe

_LOGGER = get_logger("video.master")


def ensure_bg_music_wav(project_dir: str, bgm_mood: str = "calm") -> str:
  """Generate a mood-tailored 16s loopable royalty-free ambient pad WAV once per project."""
  mood = bgm_mood if bgm_mood in ("calm", "upbeat", "cinematic") else "calm"
  bg_wav = os.path.join(project_dir, f"_bg_pad_{mood}.wav")
  if os.path.exists(bg_wav) and os.path.getsize(bg_wav) > 1000:
    return bg_wav

  if mood == "cinematic":
    expr = (
        "aevalsrc=0.014*((0.4+0.6*sin(2*PI*0.18*t))*(sin(2*PI*98.00*t)+0.8*sin(2*PI*146.83*t)"
        "+0.6*sin(2*PI*196.00*t)+0.4*sin(2*PI*220.00*t))/4):s=44100:d=16"
    )
    lp = "lowpass=f=650"
  elif mood == "upbeat":
    expr = (
        "aevalsrc=0.011*((0.5+0.5*sin(2*PI*1.0*t))*(sin(2*PI*196.00*t)+0.7*sin(2*PI*246.94*t)"
        "+0.6*sin(2*PI*293.66*t)+0.5*sin(2*PI*392.00*t))/4):s=44100:d=16"
    )
    lp = "lowpass=f=1000"
  else:
    expr = (
        "aevalsrc=0.012*((0.5+0.5*sin(2*PI*0.25*t))*(sin(2*PI*130.81*t)+0.7*sin(2*PI*164.81*t)"
        "+0.6*sin(2*PI*196.00*t)+0.5*sin(2*PI*246.94*t))/4):s=44100:d=16"
    )
    lp = "lowpass=f=800"

  _run_ffmpeg(
      [
          "ffmpeg",
          "-y",
          "-f",
          "lavfi",
          "-i",
          expr,
          "-af",
          f"{lp},afade=t=in:st=0:d=0.5,afade=t=out:st=15.5:d=0.5",
          bg_wav,
      ],
      context=f"ensure_bg_music_wav({mood})",
  )
  return bg_wav


def _encode_slide_segment(args):
  (
      idx, frames, aud_p, dur, seg_mkv, fps, preset, crf, seg_dur,
      rtl, is_hero, is_dlg, cam_motion, actor_meta, use_motion_pipe,
      ffmpeg_threads, media_source, canvas_size, cached_seg_path, manim_clip
  ) = args
  frames = list(frames) if isinstance(frames, (list, tuple)) else [frames]
  n_frames = max(6, round(seg_dur * fps))
  exact_dur = n_frames / fps
  pad_sec = max(0.0, exact_dur - dur)

  # Segment-level incremental cache hit
  if cached_seg_path and os.path.exists(cached_seg_path) and os.path.getsize(cached_seg_path) > 1000:
    shutil.copy2(cached_seg_path, seg_mkv)
    return idx, seg_mkv, exact_dur

  # Uploaded short video clip segment path
  if (
      isinstance(media_source, dict)
      and media_source.get("media_type") == "video"
      and media_source.get("source_path")
      and os.path.exists(media_source["source_path"])
  ):
    tw, th = canvas_size
    normalize_video_clip_segment(
        media_source["source_path"],
        aud_p,
        seg_mkv,
        target_w=tw,
        target_h=th,
        fps=fps,
        preset=preset,
        crf=crf,
        exact_dur=exact_dur,
        n_frames=n_frames,
        pad_sec=pad_sec,
        trim_start=float(media_source.get("trim_start") or 0.0),
        trim_end=media_source.get("trim_end"),
        audio_mode=str(media_source.get("audio_mode") or "replace"),
        fit_mode=str(media_source.get("fit_mode") or "blur_pad"),
        ffmpeg_threads=ffmpeg_threads,
    )
    return idx, seg_mkv, exact_dur

  # Fast OpenCV+NumPy raw pipe path (camera motion + multi-actor lip-sync + blinking + Manim PiP)
  if use_motion_pipe and HAS_OPENCV_PIPE and not (is_hero and len(frames) == 2):
    if encode_animated_segment_pipe(
        idx, frames, aud_p, dur, seg_mkv, fps, preset, crf, exact_dur, n_frames, pad_sec,
        camera_motion=cam_motion, actor_meta=actor_meta, ffmpeg_threads=ffmpeg_threads,
        manim_clip=manim_clip,
    ):
      return idx, seg_mkv, exact_dur

  fps_str = str(fps)
  crf_str = str(crf)
  th_str = str(max(1, int(ffmpeg_threads)))
  aud_filter = f"apad=pad_dur={pad_sec:.4f}" if pad_sec > 0.005 else "anull"

  if len(frames) == 1 or dur < 1.8:
    has_manim = bool(manim_clip and os.path.exists(manim_clip))
    if has_manim:
      tw, th = canvas_size
      mw = max(200, int(tw * 0.30))
      mh = max(120, int(mw * 9 / 16))
      mx, my = tw - mw - 28, th - mh - 62
      cmd = [
          "ffmpeg", "-y", "-loop", "1", "-framerate", fps_str,
          "-t", f"{exact_dur + 0.1:.4f}", "-i", frames[0],
          "-i", manim_clip, "-i", aud_p,
          "-filter_complex",
          f"[0:v]fade=t=in:st=0:d=0.25[base];"
          f"[1:v]scale={mw}:{mh}[pip];"
          f"[base][pip]overlay={mx}:{my}:eof_action=pass[vout];"
          f"[2:a]{aud_filter}[aout]",
          "-map", "[vout]", "-map", "[aout]",
          "-r", fps_str, "-frames:v", str(n_frames),
          "-c:v", "libx264", "-preset", preset, "-crf", crf_str, "-threads", th_str,
          "-c:a", "pcm_s16le", "-ar", "44100", "-ac", "1", "-pix_fmt", "yuv420p",
          "-t", f"{exact_dur:.4f}", seg_mkv,
      ]
      _run_ffmpeg(cmd, context=f"encode_static_manim_segment({idx})")
    else:
      _run_ffmpeg(
          [
              "ffmpeg", "-y", "-loop", "1", "-framerate", fps_str,
              "-t", f"{exact_dur + 0.1:.4f}", "-i", frames[0], "-i", aud_p,
              "-vf", "fade=t=in:st=0:d=0.25", "-af", aud_filter,
              "-r", fps_str, "-frames:v", str(n_frames),
              "-c:v", "libx264", "-preset", preset, "-crf", crf_str, "-threads", th_str,
              "-c:a", "pcm_s16le", "-ar", "44100", "-ac", "1", "-pix_fmt", "yuv420p",
              "-t", f"{exact_dur:.4f}", seg_mkv,
          ],
          context=f"encode_static_segment({idx})",
      )
    return idx, seg_mkv, exact_dur

  n = len(frames)
  if is_hero and n == 2:
    t_fade = min(0.45, dur * 0.30)
    offsets = [min(0.48, dur * 0.24)]
    in_durs = [offsets[0] + t_fade, exact_dur - offsets[0] + 0.15]
    trans_pool = ("circleopen",) if idx == 0 else ("smoothdown",)
  else:
    step_dur = dur / n
    t_fade = min(0.28, step_dur * 0.42)
    offsets = [k * step_dur for k in range(1, n)]
    in_durs = [
        (step_dur + t_fade) if k < n - 1 else (max(0.4, exact_dur - (n - 1) * step_dur) + 0.15)
        for k in range(n)
    ]
    if is_dlg:
      trans_pool = ("fade", "smoothup", "dissolve")
    elif rtl:
      trans_pool = ("smoothright", "wiperight", "fade", "slideright")
    else:
      trans_pool = ("smoothleft", "wipeleft", "fade", "slideleft")

  cmd = ["ffmpeg", "-y"]
  for k, frame_p in enumerate(frames):
    cmd += ["-loop", "1", "-framerate", fps_str, "-t", f"{in_durs[k]:.4f}", "-i", frame_p]
  cmd += ["-i", aud_p]

  fc_parts = ["[0:v]fade=t=in:st=0:d=0.20[v0]"]
  prev = "v0"
  for k in range(1, n):
    out_lbl = "vout" if k == n - 1 else f"vx{k}"
    tr = trans_pool[(k - 1) % len(trans_pool)]
    fc_parts.append(
        f"[{prev}][{k}:v]xfade=transition={tr}:duration={t_fade:.4f}:offset={offsets[k - 1]:.4f}[{out_lbl}]"
    )
    prev = out_lbl
  fc_parts.append(f"[{n}:a]{aud_filter}[aout]")

  cmd += [
      "-filter_complex", ";".join(fc_parts),
      "-map", "[vout]", "-map", "[aout]",
      "-r", fps_str, "-frames:v", str(n_frames),
      "-c:v", "libx264", "-preset", preset, "-crf", crf_str, "-threads", th_str,
      "-c:a", "pcm_s16le", "-ar", "44100", "-ac", "1", "-pix_fmt", "yuv420p",
      "-t", f"{exact_dur:.4f}", seg_mkv,
  ]
  _run_ffmpeg(cmd, context=f"encode_xfade_segment({idx})")
  return idx, seg_mkv, exact_dur


def build_video_ffmpeg_direct(
    slide_pairs,
    output_mp4,
    add_music=True,
    temp_dir=".",
    bg_wav_path=None,
    quality_preset="متوازن (جودة عالية + سرعة ممتازة)",
    rtl=True,
    use_motion_pipe=True,
    lesson_concurrency=3,
    canvas_size=(1280, 720),
    segment_cache_hooks=None,
):
  """Assemble slide/video segments with hierarchical xfade + ducked BGM + audio polish."""
  os.makedirs(temp_dir, exist_ok=True)
  q_cfg = VIDEO_QUALITY_PRESETS.get(
      quality_preset, VIDEO_QUALITY_PRESETS["متوازن (جودة عالية + سرعة ممتازة)"]
  )
  fps, preset, crf = q_cfg["fps"], q_cfg["preset"], q_cfg["crf"]
  is_ultra_fast = (preset == "ultrafast")
  use_xfade_merge = (len(slide_pairs) >= 2) and (not is_ultra_fast)
  t_trans = round(0.40 * fps) / fps
  seg_preset = "ultrafast" if use_xfade_merge else preset
  seg_crf = 12 if use_xfade_merge else crf

  max_seg_workers, ffmpeg_threads = calc_segment_worker_budget(
      len(slide_pairs), lesson_concurrency=lesson_concurrency
  )

  tasks = []
  total_segs = len(slide_pairs)
  for idx, pair in enumerate(slide_pairs):
    is_hero, is_dlg, cam_motion, actor_meta, media_src, manim_clip = False, False, "zoom_in", None, None, None
    if len(pair) >= 9:
      frames, aud_p, dur, is_hero, is_dlg, cam_motion, actor_meta, media_src, manim_clip = pair[:9]
    elif len(pair) >= 8:
      frames, aud_p, dur, is_hero, is_dlg, cam_motion, actor_meta, media_src = pair[:8]
    elif len(pair) >= 7:
      frames, aud_p, dur, is_hero, is_dlg, cam_motion, actor_meta = pair[:7]
    elif len(pair) >= 5:
      frames, aud_p, dur, is_hero, is_dlg = pair[:5]
    elif len(pair) == 3:
      frames, aud_p, dur = pair
    else:
      frames, aud_p = pair
      dur = get_audio_duration(aud_p)
    tail_pad = min(t_trans, dur * 0.40) if (use_xfade_merge and idx < total_segs - 1) else 0.0
    n_frames = max(6, round((dur + tail_pad) * fps))
    seg_dur = n_frames / fps
    cached_seg_path = segment_cache_hooks[idx][0] if (segment_cache_hooks and idx < len(segment_cache_hooks)) else None
    tasks.append((
        idx, frames, aud_p, dur, os.path.join(temp_dir, f"seg_{idx:03d}.mkv"),
        fps, seg_preset, seg_crf, seg_dur, rtl, is_hero, is_dlg,
        cam_motion, actor_meta, use_motion_pipe, ffmpeg_threads,
        media_src, canvas_size, cached_seg_path, manim_clip,
    ))

  with ThreadPoolExecutor(max_workers=max_seg_workers) as seg_pool:
    results = list(seg_pool.map(_encode_slide_segment, tasks))
  ordered = sorted(results, key=lambda x: x[0])
  segment_files = [seg_mkv for _, seg_mkv, _ in ordered]
  seg_durs = [sd for _, _, sd in ordered]

  if segment_cache_hooks:
    for idx, seg_mkv, seg_dur in ordered:
      if idx < len(segment_cache_hooks):
        cached_p, store_fn = segment_cache_hooks[idx]
        if store_fn is not None and not cached_p and os.path.exists(seg_mkv):
          store_fn(seg_mkv, seg_dur)

  speech_filter = (
      "highpass=f=80,acompressor=threshold=-20dB:ratio=3:attack=5:release=100,alimiter=limit=0.95"
  )
  has_music = bool(add_music and bg_wav_path and os.path.exists(bg_wav_path))

  if use_xfade_merge:
    merge_segments_hierarchical_xfade(
        segment_files=segment_files,
        seg_durs=seg_durs,
        output_mp4=output_mp4,
        temp_dir=temp_dir,
        fps=fps,
        preset=preset,
        crf=crf,
        rtl=rtl,
        t_trans=t_trans,
        has_music=has_music,
        bg_wav_path=bg_wav_path,
        speech_filter=speech_filter,
    )
    for seg in segment_files:
      if os.path.exists(seg):
        os.remove(seg)
    return

  concat_list_path = os.path.join(temp_dir, "concat_list.txt")
  with open(concat_list_path, "w", encoding="utf-8") as f:
    for seg in segment_files:
      f.write(f"file '{os.path.abspath(seg)}'\n")

  merged_raw = os.path.join(temp_dir, "merged_raw.mkv")
  _run_ffmpeg(
      ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", concat_list_path, "-c", "copy", merged_raw],
      context="final_concat_demux",
  )

  if has_music:
    cmd_final = [
        "ffmpeg", "-y", "-i", merged_raw, "-stream_loop", "-1", "-i", bg_wav_path,
        "-filter_complex",
        build_ducked_audio_mix_filter("[0:a]", 1, speech_filter, use_ducking=True),
        "-map", "0:v", "-map", "[aout]", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart",
        output_mp4,
    ]
  else:
    cmd_final = [
        "ffmpeg", "-y", "-i", merged_raw, "-af", speech_filter,
        "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart",
        output_mp4,
    ]

  _run_ffmpeg(cmd_final, context="final_audio_mux")
  os.remove(merged_raw)
  os.remove(concat_list_path)
  for seg in segment_files:
    if os.path.exists(seg):
      os.remove(seg)


def format_srt_time(seconds: float) -> str:
  hrs = int(seconds // 3600)
  mins = int((seconds % 3600) // 60)
  secs = int(seconds % 60)
  millis = int((seconds - int(seconds)) * 1000)
  return f"{hrs:02d}:{mins:02d}:{secs:02d},{millis:03d}"


def create_zip_archive(project_dir: str, include_srt: bool = False) -> str:
  zip_path = os.path.join(project_dir, "Full_Course_Playlist.zip")
  exts = (".mp4", ".srt", ".json") if include_srt else (".mp4", ".json")
  with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_STORED) as zipf:
    for file in sorted(os.listdir(project_dir)):
      full_path = os.path.join(project_dir, file)
      if os.path.isfile(full_path) and file.endswith(exts):
        zipf.write(full_path, arcname=file)
  return zip_path
