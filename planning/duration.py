"""Calibrated speaking-rate duration estimation (zero AI required)."""

import re
from typing import Any, Dict, List, Optional

_AR_CHAR_RE = re.compile(r"[\u0600-\u06FF]")
_RATE_PCT_RE = re.compile(r"^\s*([+-]?\d+(?:\.\d+)?)\s*%?\s*$")


def parse_rate_multiplier(tts_rate: str = "+0%") -> float:
  """Convert Edge-TTS rate string like '+15%' or '-10%' into speed multiplier."""
  m = _RATE_PCT_RE.match(str(tts_rate or "+0%"))
  if not m:
    return 1.0
  pct = float(m.group(1))
  return max(0.5, min(2.0, 1.0 + pct / 100.0))


def estimate_narration_seconds(
    text: str, tts_rate: str = "+0%", is_ar: Optional[bool] = None
) -> float:
  """Estimate spoken duration in seconds using language-calibrated WPM."""
  words = re.findall(r"\S+", text or "")
  if not words:
    return 4.0
  if is_ar is None:
    ar_chars = len(_AR_CHAR_RE.findall(text or ""))
    has_ar = ar_chars > 0
    has_en = bool(re.search(r"[A-Za-z]", text or ""))
    if has_ar and has_en:
      base_wpm = 132.0
    elif has_ar:
      base_wpm = 125.0
    else:
      base_wpm = 145.0
  else:
    base_wpm = 125.0 if is_ar else 145.0

  rate_mult = parse_rate_multiplier(tts_rate)
  wps = (base_wpm / 60.0) * rate_mult
  return max(4.0, round((len(words) / wps) + 0.8, 1))


def estimate_episode_seconds(
    slides: List[Dict[str, Any]], use_intro_outro: bool = True, tts_rate: str = "+0%"
) -> int:
  """Estimate total episode duration across all slides, transitions, and intro/outro."""
  if not slides:
    return 15
  nar_total = sum(
      estimate_narration_seconds(str(s.get("narration") or ""), tts_rate=tts_rate)
      for s in slides
  )
  overhead = (7.5 if use_intro_outro else 0.0) + (0.4 * max(0, len(slides) - 1))
  return max(15, int(round(nar_total + overhead)))
