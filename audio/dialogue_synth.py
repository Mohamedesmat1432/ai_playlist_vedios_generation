"""Multi-speaker dialogue audio synthesizer using CastRegistry voices and FFmpeg turn stitching."""

import asyncio
import os
import subprocess
from typing import Any, Dict, List, Optional, Tuple

from assets.cast import CastRegistry
from audio.tts_router import generate_tts, get_audio_duration
from config import get_logger

_LOGGER = get_logger("audio.dialogue_synth")


def _concat_dialogue_turns_ffmpeg(
    turn_paths: List[str], out_mp3: str, pause_sec: float = 0.22
) -> None:
  """Concatenate speaker turn MP3 files with consistent pause gaps and loudness."""
  if len(turn_paths) == 1:
    subprocess.run(
        [
            "ffmpeg", "-y", "-i", turn_paths[0],
            "-af", "aformat=sample_rates=44100:channel_layouts=mono,dynaudnorm=f=150:g=7",
            "-c:a", "libmp3lame", "-q:a", "2", out_mp3,
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=True,
    )
    return

  cmd = ["ffmpeg", "-y"]
  for p in turn_paths:
    cmd += ["-i", p]

  fc = []
  n = len(turn_paths)
  for i in range(n):
    pad = f",apad=pad_dur={pause_sec:.3f}" if i < n - 1 else ""
    fc.append(f"[{i}:a]aformat=sample_rates=44100:channel_layouts=mono{pad}[t{i}]")
  joined = "".join(f"[t{i}]" for i in range(n))
  fc.append(f"{joined}concat=n={n}:v=0:a=1,dynaudnorm=f=150:g=7[aout]")

  cmd += [
      "-filter_complex", ";".join(fc),
      "-map", "[aout]", "-c:a", "libmp3lame", "-q:a", "2", out_mp3,
  ]
  subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)


async def synthesize_dialogue_turns(
    turns: List[Dict[str, Any]],
    out_path: str,
    cast_registry: Optional[CastRegistry] = None,
    fallback_ar: str = "ar-SA-ZariyahNeural",
    fallback_en: str = "en-US-AriaNeural",
    rate: str = "+0%",
    dual_voice: bool = True,
    tts_engine: str = "edge",
    pause_sec: float = 0.22,
    tts_fn=None,
) -> Tuple[str, List[Tuple[int, float, float]]]:
  """Synthesize multi-speaker dialogue turns and return (out_path, speaker_turns).

  speaker_turns: list of (speaker_slot_idx, start_sec, end_sec) aligned to out_path.
  """
  if not turns:
    raise ValueError("Dialogue turns list cannot be empty.")

  reg = cast_registry or CastRegistry()
  synth = tts_fn or generate_tts
  work_dir = os.path.dirname(out_path) or "."
  base_id = os.path.splitext(os.path.basename(out_path))[0]
  turn_paths = [os.path.join(work_dir, f"_{base_id}_turn_{i}.mp3") for i in range(len(turns))]

  speaker_order: List[str] = []
  tasks = []
  for i, turn in enumerate(turns):
    sp_id = str(turn.get("speaker") or "teacher").strip().lower()
    if sp_id not in speaker_order:
      speaker_order.append(sp_id)
    v_override = turn.get("voice_override")
    ar_v, en_v = reg.get_voices_for_character(sp_id, fallback_ar=fallback_ar, fallback_en=fallback_en)
    if v_override:
      ar_v = v_override
      en_v = v_override
    elif not dual_voice or fallback_ar == fallback_en:
      en_v = ar_v
    tasks.append(
        synth(
            str(turn.get("text") or ""),
            turn_paths[i],
            ar_v,
            en_v,
            rate=rate,
            dual_voice=dual_voice,
            tts_engine=tts_engine,
        )
    )

  try:
    await asyncio.gather(*tasks)
    loop = asyncio.get_running_loop()
    turn_durs = await loop.run_in_executor(
        None, lambda: [get_audio_duration(p) for p in turn_paths]
    )
    await loop.run_in_executor(
        None, _concat_dialogue_turns_ffmpeg, turn_paths, out_path, pause_sec
    )

    speaker_turns: List[Tuple[int, float, float]] = []
    cursor = 0.0
    for i, (turn, dur) in enumerate(zip(turns, turn_durs)):
      sp_id = str(turn.get("speaker") or "teacher").strip().lower()
      sp_idx = speaker_order.index(sp_id)
      speaker_turns.append((sp_idx, round(cursor, 3), round(cursor + dur, 3)))
      cursor += dur + (pause_sec if i < len(turns) - 1 else 0.0)
    return out_path, speaker_turns
  finally:
    for p in turn_paths:
      if os.path.exists(p):
        try:
          os.remove(p)
        except OSError:
          pass
