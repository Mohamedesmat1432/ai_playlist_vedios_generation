"""Declarative Timeline IR models for inspectable, frame-accurate episode editing."""

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class TimelineClip:
  """Single video or audio segment placed on an episode timeline."""

  clip_id: str
  track: str  # "video" | "audio" | "bgm" | "overlay"
  kind: str  # "intro" | "slide" | "video_clip" | "outro" | "narration" | "bgm"
  start_sec: float
  duration_sec: float
  in_sec: float = 0.0
  out_sec: Optional[float] = None
  source_path: str = ""
  transition_in: str = "xfade"
  volume: float = 1.0
  metadata: Dict[str, Any] = field(default_factory=dict)

  def __post_init__(self) -> None:
    if self.duration_sec < 0.0:
      raise ValueError(f"TimelineClip {self.clip_id} duration_sec must be >= 0")
    if self.start_sec < 0.0:
      raise ValueError(f"TimelineClip {self.clip_id} start_sec must be >= 0")


@dataclass
class SubtitleCue:
  """Single timed caption cue (phrase or slide level)."""

  index: int
  start_sec: float
  end_sec: float
  text: str
  speaker: str = ""
  is_rtl: bool = False
  words: List[Dict[str, Any]] = field(default_factory=list)


@dataclass
class EpisodeTimeline:
  """Complete declarative timeline representation for one rendered episode."""

  episode_number: int
  title: str
  canvas_w: int
  canvas_h: int
  fps: int
  total_duration_sec: float
  video_clips: List[TimelineClip] = field(default_factory=list)
  audio_clips: List[TimelineClip] = field(default_factory=list)
  bgm_clip: Optional[TimelineClip] = None
  subtitles: List[SubtitleCue] = field(default_factory=list)

  def to_dict(self) -> Dict[str, Any]:
    return asdict(self)
