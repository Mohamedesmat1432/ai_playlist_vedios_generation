"""Unified Asset Library indexing uploads, PDF figures, bundled packs, and cached assets."""

import json
import os
from typing import List, Optional, Set, Tuple

from PIL import Image

from assets.relevance import VisualCandidate, compute_text_overlap, rank_candidates
from config import ASSETS_DIR, REPO_PACKS_DIR, get_logger

_LOGGER = get_logger("assets.library")
_IMG_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
_VID_EXTS = {".mp4", ".mov", ".webm", ".mkv"}
_AUDIO_EXTS = {".wav", ".mp3", ".ogg", ".m4a"}


_DIM_CACHE: dict[str, Tuple[int, float, int, int]] = {}
_STATIC_PACK_CACHE: dict[Tuple[str, str, float], List[VisualCandidate]] = {}


def _read_image_dims(path: str) -> Tuple[int, int]:
  try:
    st = os.stat(path)
    cached = _DIM_CACHE.get(path)
    if cached and cached[0] == st.st_size and cached[1] == st.st_mtime:
      return cached[2], cached[3]
    with Image.open(path) as im:
      sz = (int(im.width), int(im.height))
    _DIM_CACHE[path] = (st.st_size, st.st_mtime, sz[0], sz[1])
    return sz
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
    if project_dir:
      manifest_p = os.path.join(project_dir, "_pdf_figures", "figures_manifest.json")
      if os.path.isfile(manifest_p):
        try:
          with open(manifest_p, "r", encoding="utf-8") as mf:
            self.register_pdf_figures(json.load(mf))
        except Exception:
          pass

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
      use_pack_cache = source_kind in ("bundled", "tiddybub", "kenney", "polyhaven", "openverse", "local")
      cache_key = None
      if use_pack_cache:
        try:
          cache_key = (os.path.abspath(folder), source_kind, os.path.getmtime(folder))
          cached_list = _STATIC_PACK_CACHE.get(cache_key)
          if cached_list is not None:
            for item in cached_list:
              if item.path_or_url not in seen:
                seen.add(item.path_or_url)
                candidates.append(item)
            return
        except OSError:
          cache_key = None

      found_items: List[VisualCandidate] = []
      for root, _, files in os.walk(folder):
        for fname in sorted(files):
          if os.path.splitext(fname)[1].lower() not in _IMG_EXTS:
            continue
          full_p = os.path.abspath(os.path.join(root, fname))
          if full_p in seen:
            continue
          low_fp = full_p.replace("\\", "/").lower()
          is_pack_src = source_kind in ("tiddybub", "kenney") or "/tiddybub/" in low_fp or "/kenney/" in low_fp
          if is_pack_src and any(sk in low_fp for sk in ("spritesheet", "tilesheet", "_sheet", "atlas", "tilemap", "/tiles/")):
            continue
          if not os.path.exists(full_p):
            continue
          seen.add(full_p)
          w, h = _read_image_dims(full_p)
          if is_pack_src and max(w, h) < 128:
            continue
          caption = self._pdf_figure_captions.get(full_p, "")
          stem = os.path.splitext(fname)[0].replace("_", " ").replace("-", " ")
          vc = VisualCandidate(
              path_or_url=full_p,
              source_kind=source_kind,
              width=w,
              height=h,
              title=stem,
              tags=caption,
              license_name=license_name,
              is_local=True,
          )
          found_items.append(vc)
          candidates.append(vc)
      if use_pack_cache and cache_key is not None:
        _STATIC_PACK_CACHE[cache_key] = found_items

    if self.project_dir:
      _scan_dir(os.path.join(self.project_dir, "_uploaded_media"), "upload", "user-provided")
      _scan_dir(os.path.join(self.project_dir, "_pdf_figures"), "pdf_figure", "source-document")
    _scan_dir(os.path.join(self.assets_dir, "packs"), "bundled", "CC0")
    _scan_dir(os.path.join(self.assets_dir, "repo", "backgrounds"), "bundled", "CC0")
    _scan_dir(os.path.join(self.assets_dir, "repo", "local_packs", "backgrounds"), "bundled", "CC0")
    _scan_dir(os.path.join(self.assets_dir, "repo", "local_packs", "tiddybub"), "tiddybub", "CC0 1.0")
    _scan_dir(os.path.join(self.assets_dir, "repo", "local_packs", "kenney"), "kenney", "CC0 1.0")
    _scan_dir(os.path.join(REPO_PACKS_DIR, "backgrounds"), "bundled", "CC0")
    _scan_dir(os.path.join(REPO_PACKS_DIR, "tiddybub"), "tiddybub", "CC0 1.0")
    _scan_dir(os.path.join(REPO_PACKS_DIR, "kenney"), "kenney", "CC0 1.0")
    _scan_dir(os.path.join(REPO_PACKS_DIR, "polyhaven"), "polyhaven", "CC0 1.0")
    _scan_dir(os.path.join(REPO_PACKS_DIR, "openverse"), "openverse", "CC-BY")
    _scan_dir(os.path.join(REPO_PACKS_DIR, "custom"), "local", "CC0 1.0")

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

  def list_video_broll_candidates(self) -> List[VisualCandidate]:
    """Index reusable local/repo/downloaded B-Roll MP4/WebM clips."""
    candidates: List[VisualCandidate] = []
    seen = set()
    roots = [
        os.path.join(self.assets_dir, "repo", "backgrounds"),
        os.path.join(self.assets_dir, "repo", "broll"),
        os.path.join(REPO_PACKS_DIR, "broll"),
    ]
    if self.project_dir:
      roots.insert(0, os.path.join(self.project_dir, "_uploaded_media"))
    for folder in roots:
      if not os.path.isdir(folder):
        continue
      for root, _, files in os.walk(folder):
        for fname in sorted(files):
          if os.path.splitext(fname)[1].lower() not in _VID_EXTS:
            continue
          fp = os.path.abspath(os.path.join(root, fname))
          if fp in seen or not os.path.exists(fp):
            continue
          seen.add(fp)
          stem = os.path.splitext(fname)[0].replace("_", " ").replace("-", " ")
          candidates.append(
              VisualCandidate(
                  path_or_url=fp,
                  source_kind="broll",
                  width=1280,
                  height=720,
                  title=stem,
                  tags=os.path.basename(root),
                  license_name="CC0",
                  is_local=True,
              )
          )
    return candidates

  def list_audio_sfx_candidates(self) -> List[VisualCandidate]:
    """Index local SFX and BGM audio files across bundled packs, Kenney, Openverse, and uploads."""
    candidates: List[VisualCandidate] = []
    seen = set()
    roots = [
        (os.path.join(self.assets_dir, "repo", "audio_packs"), "bundled", "CC0"),
        (os.path.join(self.assets_dir, "repo", "local_packs", "kenney"), "kenney", "CC0 1.0"),
        (os.path.join(REPO_PACKS_DIR, "kenney"), "kenney", "CC0 1.0"),
        (os.path.join(REPO_PACKS_DIR, "openverse"), "openverse_audio", "CC-BY"),
        (os.path.join(REPO_PACKS_DIR, "audio"), "local", "CC0 1.0"),
    ]
    if self.project_dir:
      roots.insert(0, (os.path.join(self.project_dir, "_uploaded_media"), "upload", "user-provided"))
    for folder, src_kind, lic in roots:
      if not folder or not os.path.isdir(folder):
        continue
      for root, _, files in os.walk(folder):
        for fname in sorted(files):
          if os.path.splitext(fname)[1].lower() not in _AUDIO_EXTS:
            continue
          fp = os.path.abspath(os.path.join(root, fname))
          if fp in seen or not os.path.exists(fp):
            continue
          seen.add(fp)
          stem = os.path.splitext(fname)[0].replace("_", " ").replace("-", " ")
          candidates.append(
              VisualCandidate(
                  path_or_url=fp,
                  source_kind=src_kind,
                  width=0,
                  height=0,
                  title=stem,
                  tags=os.path.basename(root),
                  license_name=lic,
                  is_local=True,
                  media_kind="audio",
              )
          )
    return candidates

  def find_best_local_asset(
      self,
      query: str,
      target_aspect: Tuple[int, int] = (1280, 720),
      used_assets: Optional[Set[str]] = None,
      min_text_overlap: float = 0.8,
      allow_sprites: bool = True,
  ) -> Optional[str]:
    """Return the highest-scoring local/PDF/cached asset with genuine semantic overlap."""
    cands = self.list_local_candidates()
    if not cands:
      return None
    if not allow_sprites:
      cands = [
          c for c in cands
          if c.source_kind not in ("kenney", "tiddybub")
          and "/kenney/" not in c.path_or_url.replace("\\", "/").lower()
          and "/tiddybub/" not in c.path_or_url.replace("\\", "/").lower()
      ]
      if not cands:
        return None
    if min_text_overlap > 0.0 and query.strip():
      filtered: List[VisualCandidate] = []
      for c in cands:
        ov = compute_text_overlap(query, f"{c.title} {c.tags}")
        req_ov = max(min_text_overlap, 1.5) if c.source_kind == "cache" else min_text_overlap
        if ov >= req_ov:
          filtered.append(c)
      cands = filtered
      if not cands:
        return None
    ranked = rank_candidates(cands, query, target_aspect=target_aspect, used_assets=used_assets)
    for score, cand in ranked:
      if score <= 0:
        break
      _LOGGER.debug("Matched local asset %s (score=%.2f)", cand.path_or_url, score)
      return cand.path_or_url
    return None
