"""Deterministic EpisodeTimeline compiler converting episodes and probed durations to Timeline IR."""

from typing import Any, Dict, List, Optional, Tuple

from schemas.timeline import EpisodeTimeline, SubtitleCue, TimelineClip
from video.subtitles import build_phrase_cues


def build_episode_timeline(
    lesson: Dict[str, Any],
    slide_items: List[Tuple[Any, ...]],
    durations: List[float],
    canvas_size: Tuple[int, int] = (1280, 720),
    fps: int = 15,
    bgm_path: Optional[str] = None,
    word_timings_by_idx: Optional[Dict[int, List[Dict[str, Any]]]] = None,
    max_words_per_cue: int = 7,
) -> EpisodeTimeline:
  """Compile an EpisodeTimeline with synchronized video, audio, BGM, and subtitle tracks."""
  video_clips: List[TimelineClip] = []
  audio_clips: List[TimelineClip] = []
  subtitles: List[SubtitleCue] = []

  cursor = 0.0
  cue_idx = 1
  for idx, (item, dur) in enumerate(zip(slide_items, durations), 1):
    frames_list, aud_p, nar_txt, is_hero, is_dlg, cam, media_src = item[:7]
    d = max(0.2, float(dur))
    if is_hero:
      kind = "intro" if idx == 1 else "outro"
    elif isinstance(media_src, dict) and media_src.get("media_type") == "video":
      kind = "video_clip"
    else:
      kind = "slide"

    src_vis = (
        str(media_src.get("source_path") or "")
        if isinstance(media_src, dict) and media_src.get("source_path")
        else (frames_list[0] if frames_list else "")
    )
    video_clips.append(
        TimelineClip(
            clip_id=f"v_{idx:03d}",
            track="video",
            kind=kind,
            start_sec=round(cursor, 3),
            duration_sec=round(d, 3),
            source_path=src_vis,
            transition_in="xfade" if idx > 1 else "fade_in",
            metadata={"camera_motion": cam, "is_dialogue": bool(is_dlg)},
        )
    )
    audio_clips.append(
        TimelineClip(
            clip_id=f"a_{idx:03d}",
            track="audio",
            kind="narration",
            start_sec=round(cursor, 3),
            duration_sec=round(d, 3),
            source_path=str(aud_p),
        )
    )
    wt = (word_timings_by_idx or {}).get(idx)
    cues = build_phrase_cues(
        nar_txt,
        start_sec=cursor,
        duration_sec=d,
        word_timings=wt,
        max_words_per_cue=max_words_per_cue,
        start_index=cue_idx,
    )
    subtitles.extend(cues)
    cue_idx += len(cues)
    cursor += d

  bgm_clip = None
  if bgm_path:
    bgm_clip = TimelineClip(
        clip_id="bgm_main",
        track="bgm",
        kind="bgm",
        start_sec=0.0,
        duration_sec=round(cursor, 3),
        source_path=bgm_path,
        volume=0.35,
    )

  return EpisodeTimeline(
      episode_number=int(lesson.get("lesson_number") or 1),
      title=str(lesson.get("title") or "Untitled Episode"),
      canvas_w=int(canvas_size[0]),
      canvas_h=int(canvas_size[1]),
      fps=int(fps),
      total_duration_sec=round(cursor, 3),
      video_clips=video_clips,
      audio_clips=audio_clips,
      bgm_clip=bgm_clip,
      subtitles=subtitles,
  )
