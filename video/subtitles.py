"""Phrase/word-level SRT & ASS subtitle builder with optional FFmpeg burn-in for Shorts."""

import os
import re
from typing import Any, Dict, List, Optional, Tuple

from schemas.timeline import SubtitleCue
from video.ffmpeg_utils import run_ffmpeg
from visuals.text_bidi import RLM, is_arabic, isolate_ltr_in_rtl


def format_srt_timestamp(seconds: float) -> str:
  sec = max(0.0, float(seconds))
  hrs = int(sec // 3600)
  mins = int((sec % 3600) // 60)
  secs = int(sec % 60)
  millis = int(round((sec - int(sec)) * 1000)) % 1000
  return f"{hrs:02d}:{mins:02d}:{secs:02d},{millis:03d}"


def format_ass_timestamp(seconds: float) -> str:
  sec = max(0.0, float(seconds))
  hrs = int(sec // 3600)
  mins = int((sec % 3600) // 60)
  secs = int(sec % 60)
  centis = int(round((sec - int(sec)) * 100)) % 100
  return f"{hrs:d}:{mins:02d}:{secs:02d}.{centis:02d}"


def build_phrase_cues(
    text: str,
    start_sec: float,
    duration_sec: float,
    word_timings: Optional[List[Dict[str, Any]]] = None,
    max_words_per_cue: int = 6,
    start_index: int = 1,
    speaker: str = "",
) -> List[SubtitleCue]:
  """Split narration into phrase-level SubtitleCues using WordBoundary timings or proportional fallback."""
  clean = re.sub(r"\s+", " ", (text or "").strip())
  if not clean or duration_sec <= 0.0:
    return []

  is_rtl = is_arabic(clean)
  if word_timings:
    cues: List[SubtitleCue] = []
    idx = start_index
    for i in range(0, len(word_timings), max_words_per_cue):
      grp = word_timings[i : i + max_words_per_cue]
      phrase = " ".join(str(w.get("text") or "").strip() for w in grp if str(w.get("text") or "").strip())
      if not phrase:
        continue
      t0 = start_sec + max(0.0, float(grp[0].get("offset_sec", 0.0)))
      last = grp[-1]
      t1 = start_sec + max(t0 - start_sec + 0.25, float(last.get("offset_sec", 0.0)) + float(last.get("duration_sec", 0.3)))
      t1 = min(start_sec + duration_sec, t1)
      cues.append(SubtitleCue(index=idx, start_sec=t0, end_sec=max(t0 + 0.2, t1), text=phrase, speaker=speaker, is_rtl=is_rtl))
      idx += 1
    if cues:
      return cues

  words = clean.split()
  if len(words) <= max_words_per_cue:
    return [
        SubtitleCue(
            index=start_index,
            start_sec=start_sec,
            end_sec=start_sec + duration_sec,
            text=clean,
            speaker=speaker,
            is_rtl=is_rtl,
        )
    ]

  chunks = [" ".join(words[i : i + max_words_per_cue]) for i in range(0, len(words), max_words_per_cue)]
  total_chars = sum(max(1, len(c)) for c in chunks)
  cues = []
  cursor = start_sec
  for offset_i, ch in enumerate(chunks):
    share = duration_sec * (max(1, len(ch)) / total_chars)
    end_t = (start_sec + duration_sec) if offset_i == len(chunks) - 1 else (cursor + share)
    cues.append(
        SubtitleCue(
            index=start_index + offset_i,
            start_sec=cursor,
            end_sec=max(cursor + 0.2, end_t),
            text=ch,
            speaker=speaker,
            is_rtl=is_rtl,
        )
    )
    cursor = end_t
  return cues


def write_srt_from_cues(cues: List[SubtitleCue], srt_path: str) -> str:
  lines = []
  for idx, cue in enumerate(cues, 1):
    txt = f"{RLM}{isolate_ltr_in_rtl(cue.text)}" if cue.is_rtl else cue.text
    lines.append(
        f"{idx}\n{format_srt_timestamp(cue.start_sec)} --> {format_srt_timestamp(cue.end_sec)}\n{txt}\n"
    )
  with open(srt_path, "w", encoding="utf-8") as fh:
    fh.write("\n".join(lines))
  return srt_path


def write_ass_subtitles(
    cues: List[SubtitleCue],
    ass_path: str,
    canvas_size: Tuple[int, int] = (720, 1280),
) -> str:
  """Write styled ASS subtitles tuned for Shorts (9:16) and widescreen (16:9) burn-in."""
  W, H = int(canvas_size[0]), int(canvas_size[1])
  is_vertical = H > W
  font_sz = 42 if is_vertical else 32
  margin_v = int(H * 0.14) if is_vertical else 44
  header = (
      "[Script Info]\n"
      "ScriptType: v4.00+\n"
      f"PlayResX: {W}\n"
      f"PlayResY: {H}\n"
      "WrapStyle: 1\n\n"
      "[V4+ Styles]\n"
      "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, "
      "Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
      "Alignment, MarginL, MarginR, MarginV, Encoding\n"
      f"Style: Default,Cairo,{font_sz},&H00FFFFFF,&H0038BDF8,&H000A0F1C,&HAA0A0F1C,"
      f"-1,0,0,0,100,100,0,0,3,3,1,2,36,36,{margin_v},1\n\n"
      "[Events]\n"
      "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
  )
  events = []
  for cue in cues:
    txt = cue.text.replace("\n", "\\N")
    if cue.is_rtl:
      txt = f"{RLM}{isolate_ltr_in_rtl(txt)}"
    events.append(
        f"Dialogue: 0,{format_ass_timestamp(cue.start_sec)},{format_ass_timestamp(cue.end_sec)},"
        f"Default,{cue.speaker},0,0,0,,{txt}"
    )
  with open(ass_path, "w", encoding="utf-8") as fh:
    fh.write(header + "\n".join(events) + "\n")
  return ass_path


def burn_ass_subtitles_ffmpeg(input_mp4: str, ass_path: str, output_mp4: str) -> str:
  """Burn styled ASS captions onto an existing MP4 video stream."""
  escaped_ass = ass_path.replace("\\", "/").replace(":", "\\:")
  run_ffmpeg(
      [
          "ffmpeg", "-y", "-i", input_mp4,
          "-vf", f"ass='{escaped_ass}'",
          "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
          "-c:a", "copy", "-movflags", "+faststart",
          output_mp4,
      ],
      context="burn_ass_subtitles",
  )
  return output_mp4
