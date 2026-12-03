"""Typed progress events and UI-agnostic observer adapters for the production engine."""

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
  """Bridge ProgressEvent notifications onto Streamlit status_box and progress_bar widgets."""

  def __init__(self, progress_bar=None, status_box=None):
    self.progress_bar = progress_bar
    self.status_box = status_box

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
    if self.progress_bar is not None and event.progress is not None:
      clamped = max(0.0, min(1.0, float(event.progress)))
      self.progress_bar.progress(clamped)
