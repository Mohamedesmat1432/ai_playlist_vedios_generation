"""Cast registry ensuring consistent character identity, roles, and voices across episodes."""

from dataclasses import dataclass
from typing import Dict, Optional, Tuple


@dataclass(frozen=True)
class CastMember:
  """Persistent character profile binding visual rig and voice identity."""

  character_id: str
  display_name_ar: str
  display_name_en: str
  ar_voice: str
  en_voice: str
  role: str = "presenter"
  default_mood: str = "explaining"


DEFAULT_CAST: Dict[str, CastMember] = {
    "teacher": CastMember(
        character_id="teacher",
        display_name_ar="المعلّم",
        display_name_en="Instructor",
        ar_voice="ar-SA-HamedNeural",
        en_voice="en-US-GuyNeural",
        role="instructor",
        default_mood="explaining",
    ),
    "robot": CastMember(
        character_id="robot",
        display_name_ar="المساعد الذكي",
        display_name_en="AI Guide",
        ar_voice="ar-EG-ShakirNeural",
        en_voice="en-GB-RyanNeural",
        role="assistant",
        default_mood="explaining",
    ),
    "student": CastMember(
        character_id="student",
        display_name_ar="المتعلّم",
        display_name_en="Learner",
        ar_voice="ar-EG-SalmaNeural",
        en_voice="en-US-AriaNeural",
        role="learner",
        default_mood="thinking",
    ),
    "hero": CastMember(
        character_id="hero",
        display_name_ar="الراوي",
        display_name_en="Story Host",
        ar_voice="ar-AE-HamdanNeural",
        en_voice="en-GB-SoniaNeural",
        role="narrator",
        default_mood="happy",
    ),
}


class CastRegistry:
  """Manages project/episode character consistency and speaker-to-voice mappings."""

  def __init__(self, overrides: Optional[Dict[str, CastMember]] = None):
    self._members: Dict[str, CastMember] = dict(DEFAULT_CAST)
    if overrides:
      self._members.update(overrides)

  def get_member(self, character_id: str) -> CastMember:
    key = str(character_id or "teacher").strip().lower()
    return self._members.get(key, self._members["teacher"])

  def resolve_episode_cast(self, mode_key: str, episode_num: int = 1) -> Tuple[CastMember, CastMember]:
    """Return consistent (primary, partner) cast members for an episode."""
    if mode_key == "cartoon":
      return self.get_member("hero"), self.get_member("student")
    if mode_key == "tips":
      return self.get_member("robot"), self.get_member("teacher")
    if mode_key == "shorts":
      primary = "hero" if episode_num % 2 == 1 else "robot"
      return self.get_member(primary), self.get_member("student")
    return self.get_member("teacher"), self.get_member("student")

  def get_voices_for_character(
      self,
      character_id: str,
      fallback_ar: str = "ar-SA-ZariyahNeural",
      fallback_en: str = "en-US-AriaNeural",
  ) -> Tuple[str, str]:
    key = str(character_id or "").strip().lower()
    if key in self._members:
      m = self._members[key]
      return m.ar_voice, m.en_voice
    return fallback_ar, fallback_en
