"""Fast audio-driven lip-sync envelope extractor (zero ML models, ~5ms per clip)."""

import array
import math
import subprocess
from typing import Any, Dict, List, Optional, Sequence, Tuple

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


def extract_viseme_timeline(audio_path: str, fps: int, total_frames: int) -> List[Tuple[int, float]]:
  """Extract 6-viseme (0..5) + normalized energy timeline using fast NumPy FFT + ZCR.

  Viseme codes:
    0 = closed/rest (M/B/P/silence)
    1 = narrow front vowel (E/I)
    2 = wide open vowel (A)
    3 = rounded vowel (O/U)
    4 = labiodental (F/V)
    5 = sibilant/fricative (S/SH/Z)
  """
  if total_frames <= 0 or fps <= 0:
    return []
  sample_rate = 8000
  try:
    proc = subprocess.run(
        [
            "ffmpeg", "-v", "error", "-i", audio_path,
            "-f", "s16le", "-acodec", "pcm_s16le", "-ac", "1", "-ar", str(sample_rate), "-",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        check=True,
    )
    raw = proc.stdout
  except Exception:
    return [(1 if (i % 5) < 3 else 0, 0.45) for i in range(total_frames)]

  if not raw or not HAS_NUMPY:
    return [(min(2, st), en) for st, en in extract_speech_envelope(audio_path, fps, total_frames)]

  arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
  samples_per_frame = max(64, int(sample_rate / fps))
  energies = []
  zcr_vals = []
  centroid_vals = []
  freqs = np.fft.rfftfreq(samples_per_frame, d=1.0 / sample_rate)

  for f_idx in range(total_frames):
    s0 = f_idx * samples_per_frame
    s1 = min(len(arr), s0 + samples_per_frame)
    seg = arr[s0:s1]
    if len(seg) < 16:
      energies.append(0.0)
      zcr_vals.append(0.0)
      centroid_vals.append(0.0)
      continue
    rms = float(np.sqrt(np.mean(seg * seg)))
    energies.append(rms)
    zcr = float(np.mean(np.abs(np.diff(np.signbit(seg)))))
    zcr_vals.append(zcr)
    win = seg * np.hanning(len(seg))
    if len(win) != samples_per_frame:
      padded = np.zeros(samples_per_frame, dtype=np.float32)
      padded[: len(win)] = win
      win = padded
    mag = np.abs(np.fft.rfft(win))
    mag_sum = float(np.sum(mag))
    centroid = float(np.sum(freqs * mag) / mag_sum) if mag_sum > 1e-6 else 0.0
    centroid_vals.append(centroid)

  peak = max(energies) if energies else 0.0
  if peak < 1e-4:
    return [(0, 0.0) for _ in range(total_frames)]

  out: List[Tuple[int, float]] = []
  smoothed = 0.0
  for rms, zcr, cent in zip(energies, zcr_vals, centroid_vals):
    raw_norm = min(1.0, rms / (peak * 0.75 + 1e-6))
    smoothed = 0.55 * raw_norm + 0.45 * smoothed
    if smoothed < 0.13:
      vis = 0
    elif zcr > 0.28 and cent > 1900.0:
      vis = 5
    elif zcr > 0.19 and smoothed < 0.42:
      vis = 4
    elif smoothed >= 0.54 and cent >= 750.0:
      vis = 2
    elif cent < 680.0 and smoothed >= 0.25:
      vis = 3
    else:
      vis = 1
    out.append((vis, smoothed))
  return out


def _char_to_viseme(ch: str) -> int:
  """Map an Arabic or Latin character to one of 6 viseme IDs (0..5)."""
  c = ch.lower()
  if c in ("م", "ب", "m", "b", "p"):
    return 0
  if c in ("ف", "f", "v"):
    return 4
  if c in ("س", "ش", "ص", "ث", "ز", "ذ", "ظ", "s", "z", "c"):
    return 5
  if c in ("و", "ؤ", "\u064f", "o", "u", "w"):
    return 3
  if c in ("ا", "أ", "إ", "آ", "ى", "\u064e", "a", "h"):
    return 2
  return 1


def extract_word_visemes(
    word_timings: Optional[Sequence[Dict[str, Any]]],
    fps: int,
    total_frames: int,
    audio_path: Optional[str] = None,
) -> List[Tuple[int, float]]:
  """Fast 6-viseme timeline from Edge-TTS WordBoundary timings (0 extra subprocesses), with audio fallback."""
  if total_frames <= 0 or fps <= 0:
    return []
  if not word_timings:
    if audio_path:
      return extract_viseme_timeline(audio_path, fps, total_frames)
    return [(0, 0.0) for _ in range(total_frames)]

  spans: List[Tuple[float, float, str]] = []
  for w in word_timings:
    txt = str(w.get("text") or "").strip()
    if not txt:
      continue
    t0 = max(0.0, float(w.get("offset_sec", 0.0)))
    dur = max(0.06, float(w.get("duration_sec", 0.22)))
    spans.append((t0, t0 + dur, txt))
  if not spans:
    return extract_viseme_timeline(audio_path, fps, total_frames) if audio_path else [(0, 0.0) for _ in range(total_frames)]

  spans.sort(key=lambda x: x[0])
  out: List[Tuple[int, float]] = []
  sp_idx = 0
  n_spans = len(spans)
  for f_i in range(total_frames):
    t_sec = f_i / max(1, fps)
    while sp_idx < n_spans and spans[sp_idx][1] < t_sec:
      sp_idx += 1
    if sp_idx < n_spans and spans[sp_idx][0] <= t_sec <= spans[sp_idx][1]:
      t0, t1, txt = spans[sp_idx]
      rel = (t_sec - t0) / max(1e-4, t1 - t0)
      ch = txt[min(len(txt) - 1, max(0, int(rel * len(txt))))]
      vis = _char_to_viseme(ch)
      energy = 0.72 if vis in (2, 3) else (0.52 if vis in (1, 4, 5) else 0.35)
      out.append((vis, energy))
    else:
      out.append((0, 0.0))
  return out
