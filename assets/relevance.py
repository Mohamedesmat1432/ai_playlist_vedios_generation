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
    "tiddybub": 1.45,
    "kenney": 1.45,
    "bundled": 1.4,
    "polyhaven": 0.40,
    "broll": 1.3,
    "wikimedia_video": 0.95,
    "nasa_video": 0.95,
    "archive_video": 0.90,
    "pixabay_video": 0.9,
    "pexels_video": 0.95,
    "pexels": 0.9,
    "pixabay": 0.85,
    "openverse": 0.85,
    "openverse_audio": 0.85,
    "wikimedia_audio": 0.80,
    "cache": 0.7,
    "wikipedia": 0.85,
    "wikimedia": 0.55,
    "web": 0.35,
    "ai_gen": 0.25,
}

_OPEN_LICENSES = ("cc0", "cc-by", "cc by", "public domain", "pd", "mit", "gpl", "apache", "pdm")

_STOCK_WATERMARK_HINTS = (
    "shutterstock", "gettyimages", "alamy", "istockphoto", "dreamstime",
    "123rf", "depositphotos", "vecteezy", "watermark", "stock-photo",
    "stockphoto", "pond5", "bigstock", "canstock", "fotolia", "agefotostock",
    "superstock", "megapixl", "colourbox", "panthermedia", "stockfresh",
    "vectorstock", "ftcdn.net", "stock.adobe", "wm_",
)
_CARTOON_CLIPART_HINTS = ("clipart", "clip-art", "cartoon", "vector-art", "stick-figure")


def is_watermarked_candidate(cand: "VisualCandidate") -> bool:
  """Return True if candidate URL or title matches known watermarked stock preview domains."""
  meta_lower = f"{cand.path_or_url} {cand.title} {cand.attribution_url}".lower()
  return any(wm in meta_lower for wm in _STOCK_WATERMARK_HINTS)


@dataclass(frozen=True)
class VisualCandidate:
  """Candidate image/media item evaluated for slide visual relevance."""

  path_or_url: str
  source_kind: str = "web"  # upload | pdf_figure | bundled | tiddybub | kenney | polyhaven | openverse | wikimedia | web
  width: int = 0
  height: int = 0
  title: str = ""
  tags: str = ""
  license_name: str = "unknown"
  is_local: bool = False
  author: str = ""
  attribution_url: str = ""
  media_kind: str = "image"  # image | video | audio | sfx | texture | hdri | model_3d | sprite


def tokenize_visual_text(text: str) -> Set[str]:
  return {
      t.lower()
      for t in _TOK_RE.findall(text or "")
      if t.lower() not in _STOP
  }


def expand_query_tokens(query: str) -> Set[str]:
  """Tokenize query and expand Arabic queries with English visual search keywords."""
  raw_q = str(query or "").strip()
  toks = tokenize_visual_text(raw_q)
  if any("\u0600" <= ch <= "\u06FF" for ch in raw_q):
    from planning.rule_planner import _derive_visual_query

    toks = toks | tokenize_visual_text(_derive_visual_query(raw_q, raw_q, "course"))
  return toks


def compute_text_overlap(query: str, metadata_text: str) -> float:
  """Return deterministic keyword overlap + length-normalized salience in [0.0, 5.0]."""
  q_toks = expand_query_tokens(query) if any("\u0600" <= ch <= "\u06FF" for ch in (query or "")) else tokenize_visual_text(query)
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

  q_toks = tokenize_visual_text(query)
  text_score = compute_text_overlap(query, f"{cand.title} {cand.tags}")
  score = text_score
  if q_toks and text_score == 0.0:
    score -= 1.5

  meta_lower = f"{cand.path_or_url} {cand.title}".lower()
  if is_watermarked_candidate(cand):
    score -= 6.0
  q_lower = (query or "").lower()
  if not any(k in q_lower for k in ("cartoon", "vector", "clipart", "illustration", "diagram")):
    if any(ch in meta_lower for ch in _CARTOON_CLIPART_HINTS):
      score -= 1.2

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
    if min_side >= 600:
      score += 0.7
    elif min_side >= 320:
      score += 0.3
    elif min_side < 220:
      score -= 2.2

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
