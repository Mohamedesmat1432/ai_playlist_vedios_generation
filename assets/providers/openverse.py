"""Zero-key Openverse API v1 provider for licensed Images and Audio (SFX / BGM)."""

from typing import List

import requests

from assets.providers.base import AssetSearchQuery, is_license_allowed
from assets.relevance import VisualCandidate
from config import get_logger

_LOGGER = get_logger("assets.providers.openverse")
_HEADERS = {"User-Agent": "AIPlaylistStudio/1.0 (https://github.com; free educational studio)"}


class OpenverseProvider:
  name = "openverse"

  def _aspect_param(self, w: int, h: int) -> str:
    if w > h * 1.15:
      return "wide"
    if h > w * 1.15:
      return "tall"
    return "square"

  def search(self, query: AssetSearchQuery) -> List[VisualCandidate]:
    q_text = " ".join((query.query or "").split())
    if not q_text:
      return []
    out: List[VisualCandidate] = []
    if query.media_kind in ("audio", "sfx", "all"):
      out.extend(self._search_endpoint("audio", q_text, query))
    if query.media_kind in ("image", "texture", "sprite", "all"):
      out.extend(self._search_endpoint("images", q_text, query))
    return out[: max(1, query.limit)]

  def _search_endpoint(self, kind: str, q_text: str, query: AssetSearchQuery) -> List[VisualCandidate]:
    params = {
        "q": q_text,
        "page_size": min(20, max(5, query.limit * 2)),
    }
    if query.license_policy == "cc0_only":
      params["license"] = "cc0,pdm"
    elif query.license_policy == "commercial_ok":
      params["license_type"] = "commercial"
    if kind == "images":
      params["aspect_ratio"] = self._aspect_param(*query.target_aspect)

    out: List[VisualCandidate] = []
    try:
      with requests.get(
          f"https://api.openverse.org/v1/{kind}/",
          params=params,
          headers=_HEADERS,
          timeout=5.0,
      ) as resp:
        if resp.status_code != 200:
          return []
        for item in (resp.json().get("results") or []):
          url = str(item.get("url") or "").strip()
          if not url or not url.startswith(("http://", "https://")):
            continue
          lic_raw = str(item.get("license") or "unknown").upper()
          lic_ver = str(item.get("license_version") or "").strip()
          lic_full = f"CC-{lic_raw} {lic_ver}".strip() if lic_raw not in ("CC0", "PDM") else lic_raw
          if not is_license_allowed(lic_full, query.license_policy):
            continue
          tags_list = [str(t.get("name") or "") for t in (item.get("tags") or []) if isinstance(t, dict)]
          out.append(
              VisualCandidate(
                  path_or_url=url,
                  source_kind="openverse_audio" if kind == "audio" else "openverse",
                  width=int(item.get("width") or (query.target_aspect[0] if kind == "images" else 0)),
                  height=int(item.get("height") or (query.target_aspect[1] if kind == "images" else 0)),
                  title=str(item.get("title") or q_text),
                  tags=" ".join(tags_list) or q_text,
                  license_name=lic_full,
                  is_local=False,
                  author=str(item.get("creator") or ""),
                  attribution_url=str(item.get("foreign_landing_url") or url),
                  media_kind="audio" if kind == "audio" else "image",
              )
          )
    except Exception as err:
      _LOGGER.debug("Openverse %s search skipped: %s", kind, err)
    return out
