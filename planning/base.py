"""Pluggable planner protocol and request contract."""

from dataclasses import dataclass
from typing import Any, Dict, Optional, Protocol

from engine.events import ProgressCallback
from ingest.document_parser import ParsedDocument


@dataclass
class PlanRequest:
  """Inputs required by any playlist planner (deterministic or LLM-backed)."""

  source_text: str = ""
  document: Optional[ParsedDocument] = None
  user_idea: str = ""
  content_mode: str = "كورس احترافي (Course)"
  output_language: str = "العربية (شرح عربي كامل)"
  target_videos: int = 5
  trial_mode: bool = False
  title: str = "AI_Playlist"
  tts_rate: str = "+0%"
  source_type: str = "text"


class BasePlanner(Protocol):
  """Protocol implemented by deterministic and AI planners."""

  name: str

  def plan(
      self,
      request: PlanRequest,
      on_progress: Optional[ProgressCallback] = None,
  ) -> Dict[str, Any]:
    ...
