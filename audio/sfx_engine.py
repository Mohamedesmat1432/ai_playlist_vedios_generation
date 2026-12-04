"""Automated SFX track builder driven by timeline transitions and slide cues."""

from dataclasses import dataclass
import os
import subprocess
from typing import List, Optional, Sequence

from assets.repo import StudioRepository
from config import get_logger

_LOGGER = get_logger("audio.sfx_engine")


@dataclass(frozen=True)
class SfxEvent:
  timestamp_sec: float
  cue: str
  gain: float = 0.25


def plan_sfx_events(
    seg_durs: Sequence[float],
    slide_cues_per_seg: Optional[Sequence[Sequence[str]]] = None,
    t_trans: float = 0.4,
) -> List[SfxEvent]:
  """Generate transition whooshes and card/tip pop/chime cues aligned to segment durations."""
  events: List[SfxEvent] = []
  cursor = 0.0
  n = len(seg_durs)
  for idx, raw_dur in enumerate(seg_durs):
    d = max(0.2, float(raw_dur))
    cues = [str(c).strip().lower() for c in (slide_cues_per_seg[idx] if (slide_cues_per_seg and idx < len(slide_cues_per_seg)) else ())]

    if idx > 0:
      # Place transition whoosh right across the xfade overlap window
      t_whoosh = max(0.0, cursor - min(t_trans * 0.65, 0.28))
      events.append(SfxEvent(timestamp_sec=round(t_whoosh, 3), cue="whoosh", gain=0.22))

    if "pop" in cues:
      events.append(SfxEvent(timestamp_sec=round(cursor + min(0.20, d * 0.15), 3), cue="pop", gain=0.20))
    if "chime" in cues and d > 1.2:
      events.append(SfxEvent(timestamp_sec=round(cursor + max(0.3, d - 1.1), 3), cue="chime", gain=0.16))
    if "click" in cues:
      events.append(SfxEvent(timestamp_sec=round(cursor + min(0.12, d * 0.1), 3), cue="click", gain=0.18))

    overlap = min(t_trans, d * 0.40) if idx < n - 1 else 0.0
    cursor += max(0.1, d - overlap)
  return events


def render_sfx_track_wav(
    events: Sequence[SfxEvent],
    total_duration_sec: float,
    out_wav: str,
    repo: Optional[StudioRepository] = None,
    max_events: int = 28,
) -> Optional[str]:
  """Mix timed SFX cues into a single synchronized WAV track via FFmpeg adelay + amix."""
  if not events or total_duration_sec <= 0.2:
    return None
  r = repo or StudioRepository()
  resolved: List[tuple[SfxEvent, str]] = []
  for ev in events[:max_events]:
    p = r.resolve_sfx_path(ev.cue)
    if p and os.path.isfile(p):
      resolved.append((ev, p))
  if not resolved:
    return None

  cmd = ["ffmpeg", "-y", "-f", "lavfi", "-i", f"anullsrc=r=44100:cl=stereo:d={total_duration_sec:.3f}"]
  fc = ["[0:a]aformat=sample_fmts=fltp:sample_rates=44100:channel_layouts=stereo[base]"]
  mix_labels = ["[base]"]
  for i, (ev, sfx_path) in enumerate(resolved, 1):
    cmd += ["-i", sfx_path]
    delay_ms = max(0, int(round(ev.timestamp_sec * 1000)))
    fc.append(
        f"[{i}:a]aformat=sample_fmts=fltp:sample_rates=44100:channel_layouts=stereo,"
        f"volume={ev.gain:.3f},adelay={delay_ms}|{delay_ms}[s{i}]"
    )
    mix_labels.append(f"[s{i}]")

  n_inputs = len(mix_labels)
  fc.append(
      f"{''.join(mix_labels)}amix=inputs={n_inputs}:duration=first:dropout_transition=0:normalize=0,"
      f"alimiter=limit=0.90[sfx_out]"
  )
  cmd += [
      "-filter_complex", ";".join(fc),
      "-map", "[sfx_out]",
      "-t", f"{total_duration_sec:.3f}",
      "-c:a", "pcm_s16le", "-ar", "44100", "-ac", "2",
      out_wav,
  ]
  try:
    proc = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    if proc.returncode != 0:
      _LOGGER.warning("SFX track mix failed (code %d): %s", proc.returncode, (proc.stderr or "")[-300:])
      return None
    return out_wav if os.path.isfile(out_wav) else None
  except Exception as err:
    _LOGGER.warning("SFX track mix skipped: %s", err)
    return None
