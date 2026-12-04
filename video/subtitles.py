"""Phrase/word-level SRT & ASS subtitle builder with optional FFmpeg burn-in for Shorts."""

import json
import os
import re
import subprocess
import tempfile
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
      cues.append(
          SubtitleCue(
              index=idx,
              start_sec=t0,
              end_sec=max(t0 + 0.2, t1),
              text=phrase,
              speaker=speaker,
              is_rtl=is_rtl,
              words=[dict(w) for w in grp],
          )
      )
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


def _format_karaoke_text(cue: SubtitleCue) -> str:
  """Build ASS karaoke-tagged text using captured WordBoundary timings or proportional fallback."""
  if cue.words:
    parts = []
    for idx, w in enumerate(cue.words):
      w_txt = str(w.get("text") or "").strip()
      if not w_txt:
        continue
      if idx + 1 < len(cue.words):
        next_off = float(cue.words[idx + 1].get("offset_sec", 0.0))
        cur_off = float(w.get("offset_sec", 0.0))
        dur_s = max(0.08, next_off - cur_off) if next_off > cur_off else float(w.get("duration_sec", 0.25))
      else:
        dur_s = max(0.10, float(w.get("duration_sec", 0.28)))
      cs = max(5, int(round(dur_s * 100)))
      parts.append(f"{{\\kf{cs}}}{w_txt}")
    if parts:
      joined = " ".join(parts)
      return f"{RLM}{isolate_ltr_in_rtl(joined)}" if cue.is_rtl else joined

  tokens = [t for t in cue.text.split() if t]
  if not tokens:
    return cue.text
  total_dur = max(0.2, cue.end_sec - cue.start_sec)
  total_chars = sum(max(1, len(t)) for t in tokens)
  parts = []
  for tok in tokens:
    cs = max(5, int(round((total_dur * (max(1, len(tok)) / total_chars)) * 100)))
    parts.append(f"{{\\kf{cs}}}{tok}")
  joined = " ".join(parts)
  return f"{RLM}{isolate_ltr_in_rtl(joined)}" if cue.is_rtl else joined


def write_ass_subtitles(
    cues: List[SubtitleCue],
    ass_path: str,
    canvas_size: Tuple[int, int] = (720, 1280),
    karaoke: bool = False,
) -> str:
  """Write styled ASS subtitles tuned for Shorts (9:16) and widescreen (16:9) burn-in."""
  W, H = int(canvas_size[0]), int(canvas_size[1])
  is_vertical = H > W
  scale_ref = min(W, H)
  font_sz = max(30, int(round(scale_ref * (0.056 if is_vertical else 0.044))))
  # Keep 9:16 captions above TikTok/IG Reels bottom UI bar and clear of right action buttons
  margin_v = max(140, int(H * 0.20)) if is_vertical else max(44, int(H * 0.06))
  margin_lr = max(48, int(W * 0.08)) if is_vertical else 36
  # For karaoke (\kf), ASS fills from SecondaryColour (unspoken) -> PrimaryColour (active spoken)
  primary_col = "&H0038BDF8" if karaoke else "&H00FFFFFF"
  secondary_col = "&H00FFFFFF" if karaoke else "&H0038BDF8"
  border_style = 1 if karaoke else 3
  outline_w = (5 if is_vertical else 4) if karaoke else 3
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
      f"Style: Default,Cairo,{font_sz},{primary_col},{secondary_col},&H000A0F1C,&HAA0A0F1C,"
      f"-1,0,0,0,100,100,0,0,{border_style},{outline_w},2,2,{margin_lr},{margin_lr},{margin_v},1\n\n"
      "[Events]\n"
      "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
  )
  events = []
  for cue in cues:
    if karaoke:
      txt = _format_karaoke_text(cue)
    else:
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


def _parse_srt_timecode(tc: str) -> float:
  m = re.match(r"^\s*(\d{1,2}):(\d{2}):(\d{2})[,.](\d{1,3})\s*$", tc or "")
  if not m:
    return 0.0
  hrs, mins, secs, ms = int(m.group(1)), int(m.group(2)), int(m.group(3)), int(m.group(4).ljust(3, "0")[:3])
  return hrs * 3600.0 + mins * 60.0 + secs + ms / 1000.0


def parse_srt_to_cues(srt_text_or_path: str) -> List[SubtitleCue]:
  """Parse an SRT file path or raw SRT text into normalized SubtitleCue entries."""
  raw = srt_text_or_path or ""
  if raw and os.path.isfile(raw):
    with open(raw, "r", encoding="utf-8") as fh:
      raw = fh.read()
  cues: List[SubtitleCue] = []
  blocks = re.split(r"\r?\n\s*\r?\n", raw.strip())
  for blk in blocks:
    lines = [ln.rstrip("\r") for ln in blk.splitlines() if ln.strip()]
    if len(lines) < 2:
      continue
    tc_idx = 1 if "-->" in lines[1] else (0 if "-->" in lines[0] else -1)
    if tc_idx < 0:
      continue
    parts = lines[tc_idx].split("-->")
    if len(parts) != 2:
      continue
    start_s = _parse_srt_timecode(parts[0])
    end_s = max(start_s + 0.2, _parse_srt_timecode(parts[1]))
    body = " ".join(lines[tc_idx + 1 :]).replace(RLM, "").strip()
    if not body:
      continue
    cues.append(
        SubtitleCue(
            index=len(cues) + 1,
            start_sec=round(start_s, 3),
            end_sec=round(end_s, 3),
            text=body,
            is_rtl=is_arabic(body),
        )
    )
  return cues


def _probe_mp4_size(mp4_path: str) -> Tuple[int, int]:
  try:
    res = subprocess.run(
        [
            "ffprobe", "-v", "error", "-select_streams", "v:0",
            "-show_entries", "stream=width,height", "-of", "json", mp4_path,
        ],
        capture_output=True, text=True, timeout=10,
    )
    if res.returncode == 0 and res.stdout:
      streams = json.loads(res.stdout).get("streams") or []
      if streams:
        w = int(streams[0].get("width") or 1280)
        h = int(streams[0].get("height") or 720)
        if w > 0 and h > 0:
          return w, h
  except Exception:
    pass
  return 1280, 720


def reburn_subtitles_from_cues(
    mp4_path: str,
    cues: List[SubtitleCue],
    canvas_size: Optional[Tuple[int, int]] = None,
    karaoke: bool = False,
) -> str:
  """Re-burn edited SubtitleCues directly onto an existing MP4 without re-rendering frames/TTS."""
  if not mp4_path or not os.path.isfile(mp4_path):
    raise FileNotFoundError(f"Video file not found for subtitle re-burn: {mp4_path}")
  size = tuple(canvas_size) if canvas_size else _probe_mp4_size(mp4_path)
  parent_dir = os.path.dirname(os.path.abspath(mp4_path))
  tmp_ass = ""
  tmp_mp4 = ""
  try:
    with tempfile.NamedTemporaryFile(suffix=".ass", dir=parent_dir, delete=False) as af:
      tmp_ass = af.name
    with tempfile.NamedTemporaryFile(suffix=".mp4", dir=parent_dir, delete=False) as vf:
      tmp_mp4 = vf.name
    write_ass_subtitles(cues, tmp_ass, canvas_size=size, karaoke=karaoke)
    burn_ass_subtitles_ffmpeg(mp4_path, tmp_ass, tmp_mp4)
    os.replace(tmp_mp4, mp4_path)
    tmp_mp4 = ""
    return mp4_path
  finally:
    for p in (tmp_ass, tmp_mp4):
      if p and os.path.exists(p):
        try:
          os.remove(p)
        except OSError:
          pass
