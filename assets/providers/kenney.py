"""Kenney.nl CC0 Asset Pack Resolver & Local Catalog Scanner (Sprites, UI, Audio/SFX, 3D)."""

import os
import re
from typing import Dict, List, Optional, Tuple

from PIL import Image
import requests

from assets.providers.base import AssetSearchQuery
from assets.relevance import VisualCandidate, expand_query_tokens, tokenize_visual_text
from config import BUNDLED_REPO_PACKS_DIR, REPO_PACKS_DIR, get_logger

_LOGGER = get_logger("assets.providers.kenney")
_HEADERS = {"User-Agent": "AIPlaylistStudio/1.0 (https://github.com; free CC0 studio)"}
_ZIP_LINK_RE = re.compile(r'https://kenney\.nl/media/pages/assets/[^"\'\s<>]+?\.zip', re.IGNORECASE)
_IMG_EXTS = (".png", ".svg", ".jpg", ".jpeg", ".webp")
_AUD_EXTS = (".wav", ".ogg", ".mp3")

KENNEY_CURATED_PACKS: List[Dict[str, str]] = [
    {
        "slug": "interface-sounds",
        "pack_id": "kenney_interface_sounds",
        "kind": "sfx",
        "title_ar": "مؤثرات صوتية للواجهات والانتقالات (Kenney Interface Sounds CC0)",
        "title_en": "Kenney Interface Sounds (CC0 WAV/OGG)",
        "page_url": "https://kenney.nl/assets/interface-sounds",
    },
    {
        "slug": "ui-pack",
        "pack_id": "kenney_ui_pack",
        "kind": "sprites",
        "title_ar": "عناصر وأيقونات واجهات كرتونية (Kenney UI Pack CC0)",
        "title_en": "Kenney UI Pack (CC0 Sprites/Panels)",
        "page_url": "https://kenney.nl/assets/ui-pack",
    },
    {
        "slug": "particle-pack",
        "pack_id": "kenney_particle_pack",
        "kind": "overlays",
        "title_ar": "مؤثرات جزيئات وإضاءة شفافة (Kenney Particle Pack CC0)",
        "title_en": "Kenney Particle Pack (CC0 Overlays)",
        "page_url": "https://kenney.nl/assets/particle-pack",
    },
    {
        "slug": "toon-characters-1",
        "pack_id": "kenney_toon_characters",
        "kind": "sprites",
        "title_ar": "شخصيات كرتونية جاهزة (Kenney Toon Characters CC0)",
        "title_en": "Kenney Toon Characters (CC0 Sprites)",
        "page_url": "https://kenney.nl/assets/toon-characters-1",
    },
]


def resolve_kenney_zip_url(page_url: str, timeout: float = 8.0) -> Optional[str]:
  """Scrape the current direct .zip archive URL from an official kenney.nl/assets/<slug> page."""
  if not page_url or not page_url.startswith("https://kenney.nl/"):
    return None
  try:
    with requests.get(page_url, headers=_HEADERS, timeout=timeout) as resp:
      if resp.status_code != 200:
        return None
      m = _ZIP_LINK_RE.search(resp.text or "")
      return m.group(0) if m else None
  except Exception as err:
    _LOGGER.debug("Kenney page zip lookup failed (%s): %s", page_url, err)
    return None


class KenneyProvider:
  name = "kenney"

  def __init__(self, cache_dir: str = REPO_PACKS_DIR):
    self.cache_dir = cache_dir
    self.local_root = os.path.join(cache_dir, "kenney")

  def _read_img_size(self, path: str, low_name: str) -> Tuple[int, int]:
    if low_name.endswith(".svg"):
      return 512, 512
    try:
      with Image.open(path) as im:
        return int(im.width), int(im.height)
    except Exception:
      return 256, 256

  def _classify_image_kind(self, rel_posix: str) -> str:
    low = rel_posix.lower()
    if any(k in low for k in ("toon", "character", "hero", "avatar")):
      return "sprite"
    return "image"

  def list_local_candidates(self, media_kind: str = "all") -> List[VisualCandidate]:
    out: List[VisualCandidate] = []
    roots = [self.local_root]
    if os.path.abspath(self.cache_dir) == os.path.abspath(REPO_PACKS_DIR):
      extra_root = os.path.join(BUNDLED_REPO_PACKS_DIR, "kenney")
      if os.path.abspath(extra_root) != os.path.abspath(self.local_root):
        roots.append(extra_root)
    want_img = media_kind in ("all", "image", "sprite", "ui", "overlay")
    want_aud = media_kind in ("all", "audio", "sfx")
    seen = set()
    for scan_root in roots:
      if not os.path.isdir(scan_root):
        continue
      for root, _, files in os.walk(scan_root):
        for fname in sorted(files):
          low = fname.lower()
          is_img = low.endswith(_IMG_EXTS)
          is_aud = low.endswith(_AUD_EXTS)
          if not ((want_img and is_img) or (want_aud and is_aud)):
            continue
          fp = os.path.abspath(os.path.join(root, fname))
          if fp in seen:
            continue
          seen.add(fp)
          rel = os.path.relpath(fp, scan_root).replace("\\", "/")
          stem = os.path.splitext(fname)[0].replace("_", " ").replace("-", " ")
          mkind = "sfx" if is_aud else self._classify_image_kind(rel)
          w, h = (0, 0) if is_aud else self._read_img_size(fp, low)
          out.append(
              VisualCandidate(
                  path_or_url=fp,
                  source_kind="kenney",
                  width=w,
                  height=h,
                  title=stem,
                  tags=rel.replace("/", " "),
                  license_name="CC0 1.0",
                  is_local=True,
                  author="Kenney",
                  attribution_url="https://kenney.nl/assets",
                  media_kind=mkind,
              )
          )
    return out

  def search(self, query: AssetSearchQuery) -> List[VisualCandidate]:
    cands = self.list_local_candidates(media_kind=query.media_kind)
    q_toks = expand_query_tokens(query.query)
    if not q_toks:
      return cands[: max(1, query.limit)]
    scored = []
    for c in cands:
      m_toks = tokenize_visual_text(f"{c.title} {c.tags}")
      hits = len(q_toks & m_toks)
      if hits > 0:
        scored.append((hits, c))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [c for _, c in scored[: max(1, query.limit)]]
