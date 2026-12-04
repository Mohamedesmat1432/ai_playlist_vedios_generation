"""Typed progress events and UI-agnostic observer adapters for the production engine."""

import json
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Optional


@dataclass(frozen=True)
class ProgressEvent:
  """Structured progress notification emitted by ingestion, planning, and rendering."""

  stage: str
  message: str
  progress: Optional[float] = None
  lesson_number: Optional[int] = None
  total_lessons: Optional[int] = None
  level: str = "info"
  details: Dict[str, Any] = field(default_factory=dict)


ProgressCallback = Callable[[ProgressEvent], None]


class StreamlitProgressAdapter:
  """Bridge ProgressEvent notifications onto Streamlit status_box, progress_bar, and optional live telemetry."""

  def __init__(
      self,
      progress_bar=None,
      status_box=None,
      telemetry_box=None,
      telemetry_renderer: Optional[Callable[[Dict[str, Any], float, str], None]] = None,
  ):
    self.progress_bar = progress_bar
    self.status_box = status_box
    self.telemetry_box = telemetry_box
    self.telemetry_renderer = telemetry_renderer
    self.telemetry: Dict[str, Any] = {
        "started_at": time.time(),
        "updated_at": time.time(),
        "phase": "prepare",
        "episodes": {},
        "stats": {},
        "recent_events": [],
    }

  def _record_event(self, event: ProgressEvent, clamped: float) -> None:
    from db.store import StudioStore

    det = dict(event.details or {})
    det.setdefault("stage", event.stage)
    if event.lesson_number is not None:
      det.setdefault("lesson_number", event.lesson_number)
    if event.total_lessons is not None:
      det.setdefault("total_lessons", event.total_lessons)
    merged_json = StudioStore._merge_telemetry(
        json.dumps(self.telemetry, ensure_ascii=False),
        clamped,
        event.message,
        det,
        time.time(),
    )
    self.telemetry = json.loads(merged_json)

  def __call__(self, event: ProgressEvent) -> None:
    if self.status_box is not None and event.message:
      if event.level == "warning" and hasattr(self.status_box, "warning"):
        self.status_box.warning(event.message)
      elif event.level == "error" and hasattr(self.status_box, "error"):
        self.status_box.error(event.message)
      elif event.level == "success" and hasattr(self.status_box, "success"):
        self.status_box.success(event.message)
      elif hasattr(self.status_box, "info"):
        self.status_box.info(event.message)
    clamped = float(self.telemetry.get("progress") or 0.0)
    if event.progress is not None:
      clamped = max(0.0, min(1.0, float(event.progress)))
      if self.progress_bar is not None:
        self.progress_bar.progress(clamped)
    self._record_event(event, clamped)
    if self.telemetry_renderer is not None and self.telemetry_box is not None:
      try:
        with self.telemetry_box.container():
          self.telemetry_renderer(self.telemetry, clamped, event.message)
      except Exception:
        pass
