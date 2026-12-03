"""Unified Asset Library indexing uploads, PDF figures, bundled packs, and cached assets."""

import os
from typing import List, Optional, Set, Tuple

from PIL import Image

from assets.relevance import VisualCandidate, compute_text_overlap, rank_candidates
from config import ASSETS_DIR, get_logger

_LOGGER = get_logger("assets.library")
_IMG_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


def _read_image_dims(path: str) -> Tuple[int, int]:
  try:
    with Image.open(path) as im:
      return im.size
  except Exception:
    return 0, 0


class AssetLibrary:
  """Indexes reusable visual assets across project uploads, PDF figures, packs, and SQLite cache."""

  def __init__(
      self,
      store=None,
      project_dir: Optional[str] = None,
      assets_dir: str = ASSETS_DIR,
  ):
    self.store = store
    self.project_dir = project_dir
    self.assets_dir = assets_dir
    self._pdf_figure_captions: dict[str, str] = {}

  def register_pdf_figures(self, figures: List[dict]) -> None:
    for fig in figures or []:
      p = fig.get("path")
      if p:
        self._pdf_figure_captions[os.path.abspath(p)] = str(fig.get("caption_text") or "")

  def list_local_candidates(self) -> List[VisualCandidate]:
    candidates: List[VisualCandidate] = []
    seen = set()

    def _scan_dir(folder: Optional[str], source_kind: str, license_name: str):
      if not folder or not os.path.isdir(folder):
        return
      for root, _, files in os.walk(folder):
        for fname in sorted(files):
          if os.path.splitext(fname)[1].lower() not in _IMG_EXTS:
            continue
          full_p = os.path.abspath(os.path.join(root, fname))
          if full_p in seen or not os.path.exists(full_p):
            continue
          seen.add(full_p)
          w, h = _read_image_dims(full_p)
          caption = self._pdf_figure_captions.get(full_p, "")
          stem = os.path.splitext(fname)[0].replace("_", " ").replace("-", " ")
          candidates.append(
              VisualCandidate(
                  path_or_url=full_p,
                  source_kind=source_kind,
                  width=w,
                  height=h,
                  title=stem,
                  tags=caption,
                  license_name=license_name,
                  is_local=True,
              )
          )

    if self.project_dir:
      _scan_dir(os.path.join(self.project_dir, "_uploaded_media"), "upload", "user-provided")
      _scan_dir(os.path.join(self.project_dir, "_pdf_figures"), "pdf_figure", "source-document")
    _scan_dir(os.path.join(self.assets_dir, "packs"), "bundled", "CC0")

    if self.store is not None:
      for row in self.store.list_assets_oldest_first():
        if row.get("asset_type") != "image":
          continue
        fp = os.path.abspath(str(row.get("file_path") or ""))
        if not fp or fp in seen or not os.path.exists(fp):
          continue
        seen.add(fp)
        w, h = _read_image_dims(fp)
        candidates.append(
            VisualCandidate(
                path_or_url=fp,
                source_kind="cache",
                width=w,
                height=h,
                title=str(row.get("query_text") or ""),
                tags="",
                license_name="cached",
                is_local=True,
            )
        )
    return candidates

  def find_best_local_asset(
      self,
      query: str,
      target_aspect: Tuple[int, int] = (1280, 720),
      used_assets: Optional[Set[str]] = None,
      min_text_overlap: float = 0.8,
  ) -> Optional[str]:
    """Return the highest-scoring local/PDF/cached asset with genuine semantic overlap."""
    cands = self.list_local_candidates()
    if not cands:
      return None
    ranked = rank_candidates(cands, query, target_aspect=target_aspect, used_assets=used_assets)
    for score, cand in ranked:
      if score <= 0:
        break
      overlap = compute_text_overlap(query, f"{cand.title} {cand.tags}")
      if overlap >= min_text_overlap:
        _LOGGER.debug("Matched local asset %s (score=%.2f, overlap=%.2f)", cand.path_or_url, score, overlap)
        return cand.path_or_url
    return None
