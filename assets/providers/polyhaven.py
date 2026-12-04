"""Zero-key Poly Haven CC0 API provider (HDRIs, PBR Textures, 3D Models) with 24h index cache."""

import json
import os
import time
from typing import Any, Dict, List, Optional

import requests

from assets.providers.base import AssetSearchQuery
from assets.relevance import VisualCandidate, tokenize_visual_text
from config import REPO_PACKS_DIR, get_logger

_LOGGER = get_logger("assets.providers.polyhaven")
_HEADERS = {"User-Agent": "AIPlaylistStudio/1.0 (https://github.com; free CC0 studio)"}
_INDEX_TTL_SEC = 86400.0
_TYPE_CODE_TO_KIND = {0: "hdri", 1: "texture", 2: "model_3d"}


class PolyHavenProvider:
  name = "polyhaven"

  def __init__(self, cache_dir: str = REPO_PACKS_DIR):
    self.cache_dir = cache_dir
    self.index_path = os.path.join(cache_dir, "_polyhaven_index.json")

  def load_assets_index(self, force_refresh: bool = False) -> Dict[str, Any]:
    if not force_refresh and os.path.isfile(self.index_path):
      try:
        if (time.time() - os.path.getmtime(self.index_path)) < _INDEX_TTL_SEC:
          with open(self.index_path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
            if isinstance(data, dict) and data:
              return data
      except Exception:
        pass
    try:
      with requests.get("https://api.polyhaven.com/assets", headers=_HEADERS, timeout=8.0) as resp:
        if resp.status_code == 200:
          data = resp.json()
          if isinstance(data, dict) and data:
            os.makedirs(self.cache_dir, exist_ok=True)
            tmp_p = f"{self.index_path}.{os.getpid()}.tmp"
            with open(tmp_p, "w", encoding="utf-8") as fh:
              json.dump(data, fh)
            os.replace(tmp_p, self.index_path)
            return data
    except Exception as err:
      _LOGGER.debug("Poly Haven index fetch skipped: %s", err)
    if os.path.isfile(self.index_path):
      try:
        with open(self.index_path, "r", encoding="utf-8") as fh:
          return json.load(fh)
      except Exception:
        pass
    return {}

  def resolve_download_url(self, asset_id: str, media_kind: str = "texture") -> Optional[str]:
    """Fetch direct 1k/2k CC0 download link from /files/{asset_id}."""
    try:
      with requests.get(f"https://api.polyhaven.com/files/{asset_id}", headers=_HEADERS, timeout=6.0) as resp:
        if resp.status_code != 200:
          return None
        files = resp.json() or {}
        if media_kind == "hdri":
          # Prefer compact 1k/2k tonemapped/jpg over 40MB+ 16k tonemapped master files
          hdri_map = files.get("hdri") or {}
          for res in ("2k", "1k", "4k"):
            slot = hdri_map.get(res) or {}
            for fmt in ("jpg", "hdr", "exr"):
              entry = slot.get(fmt)
              if isinstance(entry, dict) and entry.get("url") and int(entry.get("size") or 0) <= 12 * 1024 * 1024:
                return str(entry["url"])
          tonemap = files.get("tonemapped") or {}
          if isinstance(tonemap, dict) and tonemap.get("url") and int(tonemap.get("size") or 0) <= 12 * 1024 * 1024:
            return str(tonemap["url"])
        elif media_kind == "model_3d":
          m_map = files.get("gltf") or files.get("blend") or {}
          for res in ("1k", "2k", "4k"):
            slot = m_map.get(res) or {}
            for fmt in ("gltf", "blend"):
              if isinstance(slot.get(fmt), dict) and slot[fmt].get("url"):
                return str(slot[fmt]["url"])
        else:  # texture / image backdrop
          tex_map = files.get("Diffuse") or files.get("diffuse") or files.get("col") or {}
          for res in ("1k", "2k", "4k"):
            slot = tex_map.get(res) or {}
            for fmt in ("jpg", "png"):
              if isinstance(slot.get(fmt), dict) and slot[fmt].get("url"):
                return str(slot[fmt]["url"])
    except Exception as err:
      _LOGGER.debug("Poly Haven files lookup failed (%s): %s", asset_id, err)
    return None

  def search(self, query: AssetSearchQuery) -> List[VisualCandidate]:
    index = self.load_assets_index()
    if not index:
      return []
    q_toks = tokenize_visual_text(query.query)
    allowed_kinds = (
        {"hdri", "texture"}
        if query.media_kind in ("image", "all")
        else ({query.media_kind} if query.media_kind in ("hdri", "texture", "model_3d") else set())
    )
    if not allowed_kinds:
      return []

    scored = []
    for asset_id, meta in index.items():
      if not isinstance(meta, dict):
        continue
      kind = _TYPE_CODE_TO_KIND.get(meta.get("type"), "texture")
      if kind not in allowed_kinds:
        continue
      name = str(meta.get("name") or asset_id)
      cats = " ".join(meta.get("categories") or []) if isinstance(meta.get("categories"), list) else str(meta.get("category") or "")
      tags = " ".join(meta.get("tags") or []) if isinstance(meta.get("tags"), list) else str(meta.get("tags") or "")
      hay = f"{asset_id} {name} {cats} {tags}"
      m_toks = tokenize_visual_text(hay)
      hits = len(q_toks & m_toks) if q_toks else 1
      if q_toks and hits == 0:
        continue
      scored.append((hits, asset_id, meta, kind, cats, tags))

    scored.sort(key=lambda x: x[0], reverse=True)
    results: List[VisualCandidate] = []
    for _, asset_id, meta, kind, cats, tags in scored[: max(1, query.limit)]:
      thumb = str(meta.get("thumbnail_url") or f"https://cdn.polyhaven.com/asset_img/thumbs/{asset_id}.png?width=512")
      # Resolve direct URL for textures/HDRIs when requested, else fallback to high-res thumb
      dl_url = self.resolve_download_url(asset_id, kind) if len(results) < 3 else None
      results.append(
          VisualCandidate(
              path_or_url=dl_url or thumb,
              source_kind="polyhaven",
              width=1024,
              height=512 if kind == "hdri" else 1024,
              title=str(meta.get("name") or asset_id),
              tags=f"{cats} {tags}".strip(),
              license_name="CC0 1.0",
              is_local=False,
              author="Poly Haven",
              attribution_url=f"https://polyhaven.com/a/{asset_id}",
              media_kind=kind,
          )
      )
    return results
