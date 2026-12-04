"""Unified Asset Hub Service coordinating local catalog, Tiddybub, Kenney, Poly Haven, Openverse, and Wikimedia."""

import hashlib
import os
from typing import Dict, List, Optional, Tuple

from assets.providers.base import AssetSearchQuery, is_license_allowed
from assets.providers.kenney import KenneyProvider
from assets.providers.openverse import OpenverseProvider
from assets.providers.polyhaven import PolyHavenProvider
from assets.providers.tiddybub import TiddybubProvider
from assets.relevance import VisualCandidate, rank_candidates
from config import REPO_PACKS_DIR, get_logger

_LOGGER = get_logger("assets.providers.hub")


def get_default_license_policy() -> str:
  raw = os.environ.get("COURSE_ASSET_LICENSE_POLICY", "cc0_only").strip().lower()
  return raw if raw in ("cc0_only", "commercial_ok", "all") else "cc0_only"


class AssetHubService:
  """Central search and catalog coordinator across CC0 packs and zero-key public APIs."""

  def __init__(self, store=None, packs_dir: str = REPO_PACKS_DIR):
    self.store = store
    self.packs_dir = packs_dir
    self.tiddybub = TiddybubProvider(cache_dir=packs_dir)
    self.kenney = KenneyProvider(cache_dir=packs_dir)
    self.polyhaven = PolyHavenProvider(cache_dir=packs_dir)
    self.openverse = OpenverseProvider()

  def search(
      self,
      query: str,
      provider: str = "all",
      media_kind: str = "image",
      license_policy: Optional[str] = None,
      target_aspect: Tuple[int, int] = (1280, 720),
      limit: int = 12,
  ) -> List[VisualCandidate]:
    policy = license_policy or get_default_license_policy()
    aq = AssetSearchQuery(
        query=query,
        media_kind=media_kind,
        license_policy=policy,
        target_aspect=target_aspect,
        limit=limit,
    )
    results: List[VisualCandidate] = []

    if self.store is not None and provider in ("all", "local"):
      rows = self.store.search_catalog(
          query=query,
          media_kind=media_kind if media_kind != "all" else None,
          cc0_only=(policy == "cc0_only"),
          limit=limit,
      )
      for r in rows:
        fp = str(r.get("local_path") or "")
        if fp and os.path.exists(fp):
          results.append(
              VisualCandidate(
                  path_or_url=fp,
                  source_kind=str(r.get("source_provider") or "bundled"),
                  width=int(r.get("width") or 0),
                  height=int(r.get("height") or 0),
                  title=str(r.get("title") or ""),
                  tags=str(r.get("tags") or ""),
                  license_name=str(r.get("license_name") or "CC0"),
                  is_local=True,
                  author=str(r.get("author") or ""),
                  attribution_url=str(r.get("source_url") or ""),
                  media_kind=str(r.get("media_kind") or "image"),
              )
          )

    prov_map = {
        "tiddybub": self.tiddybub,
        "kenney": self.kenney,
        "polyhaven": self.polyhaven,
        "openverse": self.openverse,
    }
    requested = [p.strip().lower() for p in str(provider or "all").split(",") if p.strip()]
    if not requested or "all" in requested:
      for p_inst in prov_map.values():
        try:
          results.extend(p_inst.search(aq))
        except Exception as err:
          _LOGGER.debug("Hub provider %s failed: %s", p_inst.name, err)
    else:
      for prov_key in requested:
        if prov_key in prov_map:
          try:
            results.extend(prov_map[prov_key].search(aq))
          except Exception as err:
            _LOGGER.debug("Hub provider %s failed: %s", prov_key, err)
        elif prov_key == "wikimedia":
          try:
            if media_kind in ("audio", "sfx"):
              from visuals.media_providers import collect_wikimedia_audio_candidates

              results.extend(collect_wikimedia_audio_candidates(query, license_policy=policy, per_page=limit))
            else:
              from visuals.image_fetcher import _collect_wikimedia_candidates

              results.extend(_collect_wikimedia_candidates(query))
          except Exception as err:
            _LOGGER.debug("Hub wikimedia search failed: %s", err)

    # Filter by active license policy & deduplicate
    filtered: List[VisualCandidate] = []
    seen = set()
    for c in results:
      if c.path_or_url in seen:
        continue
      if not is_license_allowed(c.license_name, policy):
        continue
      seen.add(c.path_or_url)
      filtered.append(c)

    if query.strip():
      ranked = rank_candidates(filtered, query, target_aspect=target_aspect)
      return [cand for _, cand in ranked[:limit]]
    return filtered[:limit]

  def record_downloaded_candidate(self, cand: VisualCandidate, local_path: str) -> None:
    if self.store is None or not local_path:
      return
    aid = hashlib.sha256(f"{cand.source_kind}:{local_path}".encode("utf-8")).hexdigest()[:20]
    self.store.upsert_catalog_item(
        asset_id=aid,
        source_provider=cand.source_kind,
        media_kind=cand.media_kind or "image",
        category=cand.tags.split()[0] if cand.tags else "general",
        title=cand.title or os.path.basename(local_path),
        local_path=os.path.abspath(local_path),
        tags=cand.tags,
        license_name=cand.license_name,
        author=cand.author,
        source_url=cand.attribution_url or cand.path_or_url,
        width=cand.width,
        height=cand.height,
    )
