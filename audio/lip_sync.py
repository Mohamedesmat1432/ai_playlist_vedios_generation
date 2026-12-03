"""Fast audio-driven lip-sync envelope extractor (zero ML models, ~5ms per clip)."""

import array
import math
import subprocess
from typing import List, Tuple

try:
  import numpy as np
  HAS_NUMPY = True
except ImportError:
  HAS_NUMPY = False


def extract_speech_envelope(audio_path: str, fps: int, total_frames: int) -> List[Tuple[int, float]]:
  """Return per-frame (mouth_state, norm_energy) from speech audio using FFmpeg PCM pipe.

  mouth_state: 0 = closed/rest, 1 = medium speech, 2 = wide vowel/emphasis.
  """
  if total_frames <= 0 or fps <= 0:
    return []
  sample_rate = 8000
  try:
    proc = subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            audio_path,
            "-f",
            "s16le",
            "-acodec",
            "pcm_s16le",
            "-ac",
            "1",
            "-ar",
            str(sample_rate),
            "-",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        check=True,
    )
    raw = proc.stdout
  except Exception:
    return [(1 if (i % 6) < 4 else 0, 0.5) for i in range(total_frames)]

  if not raw:
    return [(0, 0.0) for _ in range(total_frames)]

  samples_per_frame = max(1, int(sample_rate / fps))
  energies: List[float] = []

  if HAS_NUMPY:
    arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    for f_idx in range(total_frames):
      s0 = f_idx * samples_per_frame
      s1 = min(len(arr), s0 + samples_per_frame)
      if s0 >= len(arr):
        energies.append(0.0)
      else:
        seg = arr[s0:s1]
        energies.append(float(np.sqrt(np.mean(seg * seg))))
  else:
    arr = array.array("h")
    arr.frombytes(raw[: len(raw) - (len(raw) % 2)])
    n_samples = len(arr)
    for f_idx in range(total_frames):
      s0 = f_idx * samples_per_frame
      s1 = min(n_samples, s0 + samples_per_frame)
      if s0 >= n_samples:
        energies.append(0.0)
      else:
        sq = sum((arr[j] / 32768.0) ** 2 for j in range(s0, s1))
        energies.append(math.sqrt(sq / max(1, s1 - s0)))

  peak = max(energies) if energies else 0.0
  if peak < 1e-4:
    return [(0, 0.0) for _ in range(total_frames)]

  envelope: List[Tuple[int, float]] = []
  prev_state = 0
  smoothed = 0.0
  alpha = 0.55
  for e in energies:
    raw_norm = min(1.0, e / (peak * 0.75 + 1e-6))
    smoothed = (alpha * raw_norm) + ((1.0 - alpha) * smoothed)
    norm = smoothed
    if norm < 0.14:
      state = 0
    elif norm < 0.48:
      state = 1
    else:
      state = 2
    # Prevent single-frame jarring jump from 2 -> 0
    if prev_state == 2 and state == 0:
      state = 1
    prev_state = state
    envelope.append((state, norm))
  return envelope


def extract_active_speaker_envelope(
    audio_path: str,
    fps: int,
    total_frames: int,
    num_speakers: int = 1,
    speaker_turns: List[Tuple[int, float, float]] | None = None,
) -> List[Tuple[int, int, float]]:
  """Return per-frame (active_speaker_idx, mouth_state, norm_energy) for multi-actor scenes."""
  base_env = extract_speech_envelope(audio_path, fps, total_frames)
  if num_speakers <= 1 or not speaker_turns:
    return [(0, st, en) for st, en in base_env]

  out: List[Tuple[int, int, float]] = []
  for f_i, (st, en) in enumerate(base_env):
    t_sec = f_i / max(1, fps)
    active_sp = 0
    for sp_idx, t0, t1 in speaker_turns:
      if t0 <= t_sec <= t1:
        active_sp = int(sp_idx) % num_speakers
        break
    out.append((active_sp, st, en))
  return out
