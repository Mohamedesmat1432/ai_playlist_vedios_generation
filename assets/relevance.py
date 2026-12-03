"""Deterministic visual relevance, aspect-fit, license-trust, and deduplication scoring."""

from dataclasses import dataclass
import math
import re
from typing import Iterable, List, Optional, Set, Tuple

_TOK_RE = re.compile(r"[A-Za-z][A-Za-z0-9]{1,}|[\u0600-\u06FF]{2,}")
_STOP = {
    "the", "and", "for", "with", "this", "that", "from", "into", "about",
    "image", "photo", "picture", "diagram", "illustration", "file", "jpg", "png",
    "من", "في", "على", "عن", "مع", "صورة",
}

_SOURCE_TRUST = {
    "upload": 1.8,
    "pdf_figure": 1.6,
    "bundled": 1.4,
    "wikimedia": 1.1,
    "cache": 0.7,
    "web": 0.0,
}

_OPEN_LICENSES = ("cc0", "cc-by", "cc by", "public domain", "pd", "mit", "gpl", "apache")


@dataclass(frozen=True)
class VisualCandidate:
  """Candidate image/media item evaluated for slide visual relevance."""

  path_or_url: str
  source_kind: str = "web"  # upload | pdf_figure | bundled | cache | wikimedia | web
  width: int = 0
  height: int = 0
  title: str = ""
  tags: str = ""
  license_name: str = "unknown"
  is_local: bool = False


def tokenize_visual_text(text: str) -> Set[str]:
  return {
      t.lower()
      for t in _TOK_RE.findall(text or "")
      if t.lower() not in _STOP
  }


def compute_text_overlap(query: str, metadata_text: str) -> float:
  """Return deterministic keyword overlap + length-normalized salience in [0.0, 5.0]."""
  q_toks = tokenize_visual_text(query)
  m_toks = tokenize_visual_text(metadata_text)
  if not q_toks or not m_toks:
    return 0.0
  hits = q_toks & m_toks
  if not hits:
    # Partial prefix match for stemmed words (e.g. cell/cells, program/programming)
    partial = sum(
        0.5 for qt in q_toks if any((mt.startswith(qt) or qt.startswith(mt)) for mt in m_toks if len(mt) >= 4 and len(qt) >= 4)
    )
    return min(2.0, partial / max(1.0, math.sqrt(len(q_toks))))
  recall = len(hits) / len(q_toks)
  precision = len(hits) / max(1, min(len(m_toks), 12))
  return min(5.0, (3.2 * recall) + (1.8 * precision))


def score_candidate(
    cand: VisualCandidate,
    query: str,
    target_aspect: Tuple[int, int] = (1280, 720),
    used_assets: Optional[Set[str]] = None,
) -> float:
  """Score a visual candidate by relevance, aspect fit, resolution, license trust, and uniqueness."""
  if used_assets and cand.path_or_url in used_assets:
    return -10.0

  text_score = compute_text_overlap(query, f"{cand.title} {cand.tags}")
  score = text_score

  # Aspect ratio compatibility
  tw, th = max(1, int(target_aspect[0])), max(1, int(target_aspect[1]))
  target_ratio = tw / th
  if cand.width > 0 and cand.height > 0:
    cand_ratio = cand.width / cand.height
    same_orient = (cand_ratio >= 1.0 and target_ratio >= 1.0) or (cand_ratio < 1.0 and target_ratio < 1.0)
    if same_orient:
      score += 0.6
    ratio_diff = abs(math.log(max(0.1, cand_ratio) / max(0.1, target_ratio)))
    score += max(-0.8, 0.8 - ratio_diff)

    min_side = min(cand.width, cand.height)
    if min_side >= 500:
      score += 0.6
    elif min_side >= 260:
      score += 0.3
    elif min_side < 160:
      score -= 1.5

  score += _SOURCE_TRUST.get(cand.source_kind, 0.0)

  lic = (cand.license_name or "").lower()
  if any(ok in lic for ok in _OPEN_LICENSES):
    score += 0.5

  return round(score, 4)


def rank_candidates(
    candidates: Iterable[VisualCandidate],
    query: str,
    target_aspect: Tuple[int, int] = (1280, 720),
    used_assets: Optional[Set[str]] = None,
) -> List[Tuple[float, VisualCandidate]]:
  """Return candidates sorted descending by relevance score."""
  scored = [
      (score_candidate(c, query, target_aspect=target_aspect, used_assets=used_assets), c)
      for c in candidates
  ]
  scored.sort(key=lambda item: item[0], reverse=True)
  return scored
