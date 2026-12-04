"""Calibrated speaking-rate duration estimation (zero AI required)."""

import re
from typing import Any, Dict, List, Optional, Tuple

_AR_CHAR_RE = re.compile(r"[\u0600-\u06FF]")
_RATE_PCT_RE = re.compile(r"^\s*([+-]?\d+(?:\.\d+)?)\s*%?\s*$")


def normalize_duration_bounds(
    min_duration_sec: Optional[int] = None,
    max_duration_sec: Optional[int] = None,
) -> Tuple[Optional[int], Optional[int]]:
  """Normalize optional (min, max) seconds bounds cleanly."""
  min_d: Optional[int] = None
  max_d: Optional[int] = None
  if min_duration_sec is not None and int(min_duration_sec) > 0:
    min_d = max(5, int(min_duration_sec))
  if max_duration_sec is not None and int(max_duration_sec) > 0:
    max_d = max(8, int(max_duration_sec))
  if min_d is not None and max_d is not None and min_d > max_d:
    min_d, max_d = max_d, min_d
  return min_d, max_d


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


def _trim_words(text: str, max_words: int) -> str:
  words = (text or "").split()
  if len(words) <= max_words:
    return text.strip()
  trimmed = " ".join(words[: max(4, max_words)]).rstrip(".,;،؛")
  return f"{trimmed}."


def fit_episodes_to_duration_bounds(
    lessons: List[Dict[str, Any]],
    min_duration_sec: Optional[int] = None,
    max_duration_sec: Optional[int] = None,
    tts_rate: str = "+0%",
    use_intro_outro: bool = True,
    is_ar: bool = True,
) -> List[Dict[str, Any]]:
  """Adjust episode slides/narrations so estimated episode durations respect [min, max] seconds."""
  min_d, max_d = normalize_duration_bounds(min_duration_sec, max_duration_sec)
  for ep in lessons or []:
    slides = list(ep.get("slides") or [])
    if not slides:
      continue

    est = estimate_episode_seconds(slides, use_intro_outro=use_intro_outro, tts_rate=tts_rate)

    # 1. Expand if shorter than min_duration_sec
    if min_d is not None and est < min_d:
      for sl in slides:
        if est >= min_d:
          break
        nar = str(sl.get("narration") or "").strip()
        extra_bits: List[str] = []
        tip = str(sl.get("pro_tip") or "").strip()
        if tip and tip[:18] not in nar:
          extra_bits.append(f"الخلاصة العملية: {tip}" if is_ar else f"Practical takeaway: {tip}")
        for bp in (sl.get("bullet_points") or []):
          bp_s = str(bp).strip()
          if bp_s and bp_s[:18] not in nar:
            extra_bits.append(bp_s)
        if extra_bits:
          sl["narration"] = f"{nar.rstrip('.')}، {' '.join(extra_bits)}.".strip()
          est = estimate_episode_seconds(slides, use_intro_outro=use_intro_outro, tts_rate=tts_rate)

      recap_idx = 1
      while est < min_d and len(slides) < 8:
        base_title = str(ep.get("title") or "Recap")
        recap_nar = (
            f"لنراجع معاً أهم التطبيقات العملية حول {base_title} وكيف نستخدم هذه الخطوات بفعالية في الواقع اليومي لتحقيق أفضل نتيجة ممكنة."
            if is_ar
            else f"Let us review the key practical applications of {base_title} and how to apply these steps effectively in real-world scenarios for maximum impact."
        )
        slides.append({
            "slide_title": (f"تطبيق عملي ({recap_idx})" if is_ar else f"Practical Recap ({recap_idx})"),
            "bullet_points": [
                ("مراجعة الخطوات الأساسية وتطبيقها عملياً" if is_ar else "Review core steps in practice"),
                ("تجنب الأخطاء الشائعة أثناء التنفيذ" if is_ar else "Avoid common execution pitfalls"),
            ],
            "pro_tip": str(slides[-1].get("pro_tip") or base_title),
            "narration": recap_nar,
            "visual_query": str(slides[-1].get("visual_query") or "modern workspace planning"),
            "layout": "steps",
            "character": slides[-1].get("character", "auto"),
            "mood": "happy",
            "camera_motion": "zoom_in",
        })
        recap_idx += 1
        est = estimate_episode_seconds(slides, use_intro_outro=use_intro_outro, tts_rate=tts_rate)

    # 2. Trim if longer than max_duration_sec
    if max_d is not None and est > max_d:
      min_keep = 1 if max_d < 35 else 2
      while len(slides) > min_keep and est > max_d:
        slides.pop()
        est = estimate_episode_seconds(slides, use_intro_outro=use_intro_outro, tts_rate=tts_rate)

      if est > max_d:
        overhead = (7.5 if use_intro_outro else 0.0) + (0.4 * max(0, len(slides) - 1))
        avail_nar = max(4.0, max_d - overhead)
        cur_nar = max(1.0, sum(estimate_narration_seconds(str(s.get("narration") or ""), tts_rate=tts_rate) for s in slides))
        ratio = max(0.25, min(0.95, avail_nar / cur_nar))
        for sl in slides:
          words = str(sl.get("narration") or "").split()
          target_w = max(5, int(len(words) * ratio))
          sl["narration"] = _trim_words(str(sl.get("narration") or ""), target_w)
        est = estimate_episode_seconds(slides, use_intro_outro=use_intro_outro, tts_rate=tts_rate)

    if min_d is not None:
      est = max(min_d, est)
    if max_d is not None:
      est = min(max_d, est)
    ep["slides"] = slides
    ep["estimated_duration_seconds"] = int(est)
  return lessons
