"""FFmpeg subprocess utilities: error capture, thread budgets, video clip normalization, hierarchical xfade & ducking."""

import os
import subprocess
from typing import List, Optional, Tuple

from config import get_logger
from ingest.media_probe import probe_media_file

_LOGGER = get_logger("video.ffmpeg_utils")
_DETECTED_HW_ENCODER: Optional[str] = None


_DEFAULT_FFMPEG_TIMEOUT_SEC = max(10, int(os.environ.get("COURSE_FFMPEG_TIMEOUT_SEC", "600")))


def detect_hardware_encoder(force_refresh: bool = False) -> str:
  """Probe optional GPU H.264 encoder when COURSE_USE_GPU=1|auto; default safely to libx264."""
  global _DETECTED_HW_ENCODER
  gpu_flag = os.environ.get("COURSE_USE_GPU", "0").strip().lower()
  if gpu_flag not in ("1", "true", "auto"):
    return "libx264"
  if _DETECTED_HW_ENCODER is not None and not force_refresh:
    return _DETECTED_HW_ENCODER

  try:
    proc = subprocess.run(
        ["ffmpeg", "-hide_banner", "-encoders"],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
        timeout=5,
    )
    listed = proc.stdout or ""
  except Exception:
    listed = ""

  for cand in ("h264_nvenc", "h264_qsv", "h264_vaapi"):
    if cand in listed:
      probe = subprocess.run(
          [
              "ffmpeg", "-y", "-f", "lavfi", "-i", "color=c=black:s=128x128:d=0.1",
              "-c:v", cand, "-f", "null", "-",
          ],
          stdout=subprocess.DEVNULL,
          stderr=subprocess.DEVNULL,
          timeout=10,
      )
      if probe.returncode == 0:
        _DETECTED_HW_ENCODER = cand
        _LOGGER.info("Using hardware H.264 encoder: %s", cand)
        return cand

  _DETECTED_HW_ENCODER = "libx264"
  return "libx264"


def get_video_encode_args(
    encoder: str,
    preset: str,
    crf: int,
    threads: Optional[int] = None,
    tune: Optional[str] = None,
) -> List[str]:
  """Return FFmpeg video codec flags tailored to libx264 or detected GPU encoder."""
  if encoder == "h264_nvenc":
    return ["-c:v", "h264_nvenc", "-preset", "p4", "-cq", str(crf)]
  if encoder == "h264_qsv":
    return ["-c:v", "h264_qsv", "-global_quality", str(crf)]
  if encoder == "h264_vaapi":
    return ["-c:v", "h264_vaapi", "-qp", str(crf)]
  args = ["-c:v", "libx264", "-preset", preset, "-crf", str(crf)]
  if tune in ("film", "animation", "grain", "stillimage"):
    args += ["-tune", tune]
  if threads is not None:
    args += ["-threads", str(max(1, int(threads)))]
  return args


def run_ffmpeg(
    cmd: List[str],
    context: str = "ffmpeg",
    timeout: Optional[int] = None,
) -> subprocess.CompletedProcess:
  """Run FFmpeg command with bounded timeout and stderr tail logging on failure."""
  eff_timeout = _DEFAULT_FFMPEG_TIMEOUT_SEC if timeout is None else max(1, int(timeout))
  try:
    proc = subprocess.run(
        cmd,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
        timeout=eff_timeout,
    )
  except subprocess.TimeoutExpired as exc:
    _LOGGER.error("%s timed out after %ds", context, eff_timeout)
    raise RuntimeError(f"{context} timed out after {eff_timeout}s") from exc
  if proc.returncode != 0:
    err_tail = (proc.stderr or "").strip()[-600:]
    _LOGGER.error("%s failed (code %d): %s", context, proc.returncode, err_tail)
    raise subprocess.CalledProcessError(proc.returncode, cmd, stderr=err_tail)
  return proc


def calc_segment_worker_budget(num_tasks: int, lesson_concurrency: int = 3) -> Tuple[int, int]:
  """Bound (segment_workers, ffmpeg_threads) so total encoder threads stay <= CPU count."""
  cpu_budget = max(2, os.cpu_count() or 4)
  if cpu_budget <= 4:
    # Keep dual-core/4-thread machines snappy by running max 2 segment encoders with 1 thread each
    max_seg_workers = min(max(1, num_tasks), 2 if lesson_concurrency <= 1 else 1)
    ffmpeg_threads = 2 if max_seg_workers == 1 else 1
    return max_seg_workers, ffmpeg_threads
  per_lesson_threads = max(1, cpu_budget // max(1, int(lesson_concurrency)))
  max_seg_workers = min(max(1, num_tasks), max(1, per_lesson_threads), 6)
  ffmpeg_threads = max(1, min(2, per_lesson_threads // max(1, max_seg_workers)))
  return max_seg_workers, ffmpeg_threads


def _build_aspect_filter(target_w: int, target_h: int, fit_mode: str = "blur_pad") -> str:
  """Build FFmpeg filter expression adapting any video aspect ratio to (target_w, target_h)."""
  w, h = int(target_w), int(target_h)
  if fit_mode == "cover":
    return (
        f"[0:v]scale={w}:{h}:force_original_aspect_ratio=increase,"
        f"crop={w}:{h},setsar=1"
    )
  if fit_mode == "contain":
    return (
        f"[0:v]scale={w}:{h}:force_original_aspect_ratio=decrease,"
        f"pad={w}:{h}:(ow-iw)/2:(oh-ih)/2:color=#0b1224,setsar=1"
    )
  # blur_pad default: blurred backdrop + crisp centered foreground
  return (
      f"[0:v]split=2[bg_src][fg_src];"
      f"[bg_src]scale={w}:{h}:force_original_aspect_ratio=increase,crop={w}:{h},boxblur=18:2,setsar=1[bg];"
      f"[fg_src]scale={w}:{h}:force_original_aspect_ratio=decrease,setsar=1[fg];"
      f"[bg][fg]overlay=(W-w)/2:(H-h)/2"
  )


def normalize_video_clip_segment(
    src_video: str,
    aud_p: str,
    out_mkv: str,
    target_w: int,
    target_h: int,
    fps: int,
    preset: str,
    crf: int,
    exact_dur: float,
    n_frames: int,
    pad_sec: float,
    trim_start: float = 0.0,
    trim_end: Optional[float] = None,
    audio_mode: str = "replace",
    fit_mode: str = "blur_pad",
    ffmpeg_threads: int = 2,
) -> None:
  """Normalize an uploaded video clip + narration audio into a standard segment MKV."""
  meta = probe_media_file(src_video)
  if meta.media_type != "video":
    raise ValueError(f"Expected video clip, got {meta.media_type}: {src_video}")

  t_start = max(0.0, float(trim_start or 0.0))
  avail_dur = max(0.2, meta.duration_sec - t_start) if meta.duration_sec > 0 else exact_dur
  if trim_end is not None and float(trim_end) > t_start:
    avail_dur = min(avail_dur, float(trim_end) - t_start)

  cmd = ["ffmpeg", "-y"]
  if t_start > 0.01:
    cmd += ["-ss", f"{t_start:.3f}"]
  cmd += ["-t", f"{max(avail_dur, 0.2):.3f}", "-i", src_video, "-i", aud_p]

  v_base = _build_aspect_filter(target_w, target_h, fit_mode=fit_mode)
  extra_pad = max(0.0, exact_dur - avail_dur)
  if extra_pad > 0.05:
    v_chain = f"{v_base},fps={fps},tpad=stop_mode=clone:stop_duration={extra_pad + 0.2:.3f},format=yuv420p[vout]"
  else:
    v_chain = f"{v_base},fps={fps},format=yuv420p[vout]"

  aud_pad = f"apad=pad_dur={pad_sec:.4f}," if pad_sec > 0.005 else ""
  if audio_mode == "mix" and meta.has_audio:
    a_chain = (
        f"[1:a]{aud_pad}aformat=sample_rates=44100:channel_layouts=mono[nar];"
        f"[0:a]aformat=sample_rates=44100:channel_layouts=mono,volume=0.22[clip_a];"
        f"[nar][clip_a]amix=inputs=2:duration=first:normalize=0[aout]"
    )
  else:
    a_chain = f"[1:a]{aud_pad}aformat=sample_rates=44100:channel_layouts=mono[aout]"

  cmd += [
      "-filter_complex", f"{v_chain};{a_chain}",
      "-map", "[vout]", "-map", "[aout]",
      "-r", str(fps), "-frames:v", str(n_frames),
      "-c:v", "libx264", "-preset", preset, "-crf", str(crf),
      "-threads", str(max(1, int(ffmpeg_threads))),
      "-c:a", "pcm_s16le", "-ar", "44100", "-ac", "1", "-pix_fmt", "yuv420p",
      "-t", f"{exact_dur:.4f}", out_mkv,
  ]
  run_ffmpeg(cmd, context=f"normalize_video_clip({os.path.basename(src_video)})")


def build_ducked_audio_mix_filter(
    voice_label: str,
    music_idx: int,
    speech_filter: str,
    use_ducking: bool = True,
    sfx_idx: Optional[int] = None,
) -> str:
  """Return FFmpeg filtergraph mixing speech with sidechain-ducked background music and optional SFX."""
  sfx_prep = (
      f"[{sfx_idx}:a]aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo[sfx_track];"
      if sfx_idx is not None
      else ""
  )
  sfx_mix = "[sfx_track]" if sfx_idx is not None else ""
  n_mix = 3 if sfx_idx is not None else 2
  if use_ducking:
    return (
        f"{voice_label}{speech_filter},aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo,volume=1.15,asplit=2[voice_main][voice_sc];"
        f"[{music_idx}:a]aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo,volume=0.25[bg_raw];"
        f"[bg_raw][voice_sc]sidechaincompress=threshold=0.02:ratio=5:attack=20:release=350[bg_duck];"
        f"{sfx_prep}"
        f"[voice_main][bg_duck]{sfx_mix}amix=inputs={n_mix}:duration=first:dropout_transition=2:normalize=0[aout]"
    )
  return (
      f"{voice_label}{speech_filter},aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo,volume=1.15[voice];"
      f"[{music_idx}:a]aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo,volume=0.22[bg];"
      f"{sfx_prep}"
      f"[voice][bg]{sfx_mix}amix=inputs={n_mix}:duration=first:dropout_transition=2:normalize=0[aout]"
  )


def _run_xfade_batch(
    seg_files: List[str],
    seg_durs: List[float],
    out_path: str,
    fps: int,
    preset: str,
    crf: int,
    rtl: bool,
    t_trans: float,
    final_mp4: bool,
    has_music: bool,
    bg_wav_path: Optional[str],
    speech_filter: str,
    tune: Optional[str] = None,
    sfx_wav_path: Optional[str] = None,
    ass_subtitles_path: Optional[str] = None,
) -> float:
  """Run xfade + acrossfade over <= 10 segments (burning ASS inline on final pass); returns duration."""
  cmd = ["ffmpeg", "-y"]
  for seg in seg_files:
    cmd += ["-i", seg]
  next_idx = len(seg_files)
  music_idx = None
  sfx_idx = None
  if final_mp4 and has_music and bg_wav_path:
    music_idx = next_idx
    cmd += ["-stream_loop", "-1", "-i", bg_wav_path]
    next_idx += 1
  if final_mp4 and sfx_wav_path and os.path.exists(sfx_wav_path):
    sfx_idx = next_idx
    cmd += ["-i", sfx_wav_path]
    next_idx += 1

  slide_trans = (
      ("fade", "smoothright", "dissolve")
      if rtl
      else ("fade", "smoothleft", "dissolve")
  )
  has_ass = bool(final_mp4 and ass_subtitles_path and os.path.isfile(ass_subtitles_path))
  fc = []
  # Ensure explicit audio channel layout on every input for FFmpeg 7 acrossfade compatibility
  for idx_a in range(len(seg_files)):
    fc.append(f"[{idx_a}:a]aformat=sample_fmts=fltp:sample_rates=44100:channel_layouts=mono[ia{idx_a}]")
  v_prev, a_prev = "[0:v]", "[ia0]"
  offset = 0.0
  total_overlap = 0.0
  for k in range(1, len(seg_files)):
    pair_trans = min(t_trans, seg_durs[k - 1] * 0.40, seg_durs[k] * 0.40)
    pair_trans = max(2 / fps, round(pair_trans * fps) / fps)
    offset += max(0.2, seg_durs[k - 1] - pair_trans)
    total_overlap += pair_trans
    is_last = (k == len(seg_files) - 1)
    v_out = ("[vx_fin]" if has_ass else "[vout]") if is_last else f"[vx{k}]"
    a_out = ("[araw]" if final_mp4 else "[aout]") if is_last else f"[ax{k}]"
    tr = slide_trans[(k - 1) % len(slide_trans)]
    fc.append(f"{v_prev}[{k}:v]xfade=transition={tr}:duration={pair_trans:.4f}:offset={offset:.4f}{v_out}")
    fc.append(f"{a_prev}[ia{k}]acrossfade=d={pair_trans:.4f}:c1=tri:c2=tri{a_out}")
    v_prev, a_prev = v_out, a_out

  if has_ass:
    escaped_ass = ass_subtitles_path.replace("\\", "/").replace(":", "\\:")
    fc.append(f"{v_prev}ass='{escaped_ass}'[vout]")
  elif len(seg_files) == 1:
    fc.append("[0:v]null[vout]")
    if final_mp4:
      fc.append("[ia0]anull[araw]")
    else:
      fc.append("[ia0]anull[aout]")

  if final_mp4:
    if music_idx is not None:
      fc.append(build_ducked_audio_mix_filter("[araw]", music_idx, speech_filter, use_ducking=True, sfx_idx=sfx_idx))
    elif sfx_idx is not None:
      fc.append(
          f"[araw]{speech_filter},aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo[sp_norm];"
          f"[{sfx_idx}:a]aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo[sfx_tr];"
          f"[sp_norm][sfx_tr]amix=inputs=2:duration=first:dropout_transition=0:normalize=0[aout]"
      )
    else:
      fc.append(f"[araw]{speech_filter},aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo[aout]")
    enc = detect_hardware_encoder()
    cpu_cnt = os.cpu_count() or 4
    final_threads = max(1, cpu_cnt - 1) if cpu_cnt <= 4 else 0
    v_args = get_video_encode_args(enc, preset, crf, threads=final_threads if enc == "libx264" else None, tune=tune)
    cmd += [
        "-filter_complex", ";".join(fc),
        "-map", "[vout]", "-map", "[aout]",
        "-r", str(fps), *v_args,
        "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2", "-movflags", "+faststart",
        out_path,
    ]
  else:
    cmd += [
        "-filter_complex", ";".join(fc),
        "-map", "[vout]", "-map", "[aout]",
        "-r", str(fps), "-c:v", "libx264", "-preset", "ultrafast", "-crf", "12",
        "-pix_fmt", "yuv420p", "-c:a", "pcm_s16le", "-ar", "44100", "-ac", "1",
        out_path,
    ]
  run_ffmpeg(cmd, context="hierarchical_xfade_final" if final_mp4 else "hierarchical_xfade_batch")
  return max(0.2, sum(seg_durs) - total_overlap)


def merge_segments_hierarchical_xfade(
    segment_files: List[str],
    seg_durs: List[float],
    output_mp4: str,
    temp_dir: str,
    fps: int,
    preset: str,
    crf: int,
    rtl: bool,
    t_trans: float,
    has_music: bool,
    bg_wav_path: Optional[str],
    speech_filter: str,
    max_batch: int = 8,
    tune: Optional[str] = None,
    sfx_wav_path: Optional[str] = None,
    ass_subtitles_path: Optional[str] = None,
) -> None:
  """Merge >= 2 segments with smooth xfade/acrossfade regardless of segment count."""
  cur_files = list(segment_files)
  cur_durs = list(seg_durs)
  round_idx = 0
  created_intermediates: List[str] = []

  try:
    while len(cur_files) > 10:
      next_files: List[str] = []
      next_durs: List[float] = []
      for b_idx in range(0, len(cur_files), max_batch):
        grp_f = cur_files[b_idx : b_idx + max_batch]
        grp_d = cur_durs[b_idx : b_idx + max_batch]
        if len(grp_f) == 1:
          next_files.append(grp_f[0])
          next_durs.append(grp_d[0])
          continue
        batch_out = os.path.join(temp_dir, f"_xfade_r{round_idx}_b{b_idx}.mkv")
        merged_dur = _run_xfade_batch(
            grp_f, grp_d, batch_out, fps, "ultrafast", 12, rtl, t_trans,
            final_mp4=False, has_music=False, bg_wav_path=None, speech_filter=speech_filter,
        )
        created_intermediates.append(batch_out)
        next_files.append(batch_out)
        next_durs.append(merged_dur)
      cur_files, cur_durs = next_files, next_durs
      round_idx += 1

    _run_xfade_batch(
        cur_files, cur_durs, output_mp4, fps, preset, crf, rtl, t_trans,
        final_mp4=True, has_music=has_music, bg_wav_path=bg_wav_path, speech_filter=speech_filter,
        tune=tune, sfx_wav_path=sfx_wav_path, ass_subtitles_path=ass_subtitles_path,
    )
  finally:
    for p in created_intermediates:
      if os.path.exists(p):
        try:
          os.remove(p)
        except OSError:
          pass
