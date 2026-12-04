"""Zero-key GitHub CC0 provider for Tiddybub/2d-assets (characters, sprites, tilesets, UI)."""

from dataclasses import replace
import json
import os
import time
from typing import Any, Dict, List, Tuple

from PIL import Image
import requests

from assets.providers.base import AssetSearchQuery
from assets.relevance import VisualCandidate, expand_query_tokens, tokenize_visual_text
from config import BUNDLED_REPO_PACKS_DIR, REPO_PACKS_DIR, get_logger

_LOGGER = get_logger("assets.providers.tiddybub")
_HEADERS = {"User-Agent": "AIPlaylistStudio/1.0 (https://github.com; free CC0 studio)"}
_TREE_URL = "https://api.github.com/repos/Tiddybub/2d-assets/git/trees/main?recursive=1"
_CATALOG_URL = "https://raw.githubusercontent.com/Tiddybub/2d-assets/main/catalog.json"
_RAW_BASE = "https://raw.githubusercontent.com/Tiddybub/2d-assets/main/"
_ARCHIVE_ZIP_URL = "https://github.com/Tiddybub/2d-assets/archive/refs/heads/main.zip"
_IMG_EXTS = (".png", ".jpg", ".jpeg", ".webp", ".svg")
_SHEET_SKIP_TOKENS = ("spritesheet", "tilesheet", "_sheet", "atlas", "tilemap", "bitmapfont")
_TTL_SEC = 86400.0


class TiddybubProvider:
  name = "tiddybub"
  archive_zip_url = _ARCHIVE_ZIP_URL

  def __init__(self, cache_dir: str = REPO_PACKS_DIR):
    self.cache_dir = cache_dir
    self.tree_cache_path = os.path.join(cache_dir, "_tiddybub_tree.json")
    self.catalog_cache_path = os.path.join(cache_dir, "_tiddybub_catalog.json")
    self.local_root = os.path.join(cache_dir, "tiddybub")
    self._tree_truncated = False

  def load_catalog(self, force_refresh: bool = False) -> List[Dict[str, Any]]:
    """Fetch and cache Tiddybub/2d-assets catalog.json (all 1,101 packs, no API rate limit)."""
    cache_cands = [self.catalog_cache_path]
    if os.path.abspath(self.cache_dir) == os.path.abspath(REPO_PACKS_DIR):
      cache_cands.append(os.path.join(BUNDLED_REPO_PACKS_DIR, "_tiddybub_catalog.json"))
    if not force_refresh:
      for cp in cache_cands:
        if os.path.isfile(cp):
          try:
            if (time.time() - os.path.getmtime(cp)) < _TTL_SEC:
              with open(cp, "r", encoding="utf-8") as fh:
                data = json.load(fh)
                if isinstance(data, list):
                  return data
          except Exception:
            pass
    try:
      with requests.get(_CATALOG_URL, headers=_HEADERS, timeout=10.0) as resp:
        if resp.status_code == 200:
          payload = resp.json()
          assets = payload.get("assets") if isinstance(payload, dict) else payload
          if isinstance(assets, list):
            os.makedirs(self.cache_dir, exist_ok=True)
            tmp_p = f"{self.catalog_cache_path}.{os.getpid()}.tmp"
            with open(tmp_p, "w", encoding="utf-8") as fh:
              json.dump(assets, fh)
            os.replace(tmp_p, self.catalog_cache_path)
            return assets
    except Exception as err:
      _LOGGER.debug("Tiddybub catalog fetch skipped: %s", err)
    return []

  def load_tree(self, force_refresh: bool = False) -> List[Dict[str, Any]]:
    if not force_refresh and os.path.isfile(self.tree_cache_path):
      try:
        if (time.time() - os.path.getmtime(self.tree_cache_path)) < _TTL_SEC:
          with open(self.tree_cache_path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
            if isinstance(data, list):
              return data
      except Exception:
        pass
    try:
      with requests.get(_TREE_URL, headers=_HEADERS, timeout=8.0) as resp:
        if resp.status_code == 200:
          body = resp.json()
          self._tree_truncated = bool(body.get("truncated", False))
          tree = body.get("tree") or []
          os.makedirs(self.cache_dir, exist_ok=True)
          tmp_p = f"{self.tree_cache_path}.{os.getpid()}.tmp"
          with open(tmp_p, "w", encoding="utf-8") as fh:
            json.dump(tree, fh)
          os.replace(tmp_p, self.tree_cache_path)
          return tree
    except Exception as err:
      _LOGGER.debug("Tiddybub GitHub tree fetch skipped: %s", err)
    if os.path.isfile(self.tree_cache_path):
      try:
        with open(self.tree_cache_path, "r", encoding="utf-8") as fh:
          return json.load(fh)
      except Exception:
        pass
    return []

  def _read_local_size(self, fp: str, fname: str) -> Tuple[int, int]:
    if fname.lower().endswith(".svg"):
      return 512, 512
    try:
      with Image.open(fp) as im:
        return int(im.width), int(im.height)
    except Exception:
      return 256, 256

  def _list_local_candidates(self, read_dims: bool = True) -> List[VisualCandidate]:
    out: List[VisualCandidate] = []
    roots = [self.local_root]
    if os.path.abspath(self.cache_dir) == os.path.abspath(REPO_PACKS_DIR):
      extra_root = os.path.join(BUNDLED_REPO_PACKS_DIR, "tiddybub")
      if os.path.abspath(extra_root) != os.path.abspath(self.local_root):
        roots.append(extra_root)
    seen = set()
    for scan_root in roots:
      if not os.path.isdir(scan_root):
        continue
      for root, _, files in os.walk(scan_root):
        for fname in sorted(files):
          low = fname.lower()
          if not low.endswith(_IMG_EXTS):
            continue
          fp = os.path.abspath(os.path.join(root, fname))
          if fp in seen:
            continue
          seen.add(fp)
          rel = os.path.relpath(fp, scan_root).replace("\\", "/")
          stem = os.path.splitext(fname)[0].replace("_", " ").replace("-", " ")
          is_char = "characters/" in rel.lower() or "character" in rel.lower()
          w, h = self._read_local_size(fp, fname) if read_dims else (256, 256)
          out.append(
              VisualCandidate(
                  path_or_url=fp,
                  source_kind="tiddybub",
                  width=w,
                  height=h,
                  title=stem,
                  tags=rel.replace("/", " "),
                  license_name="CC0 1.0",
                  is_local=True,
                  author="Tiddybub",
                  attribution_url="https://github.com/Tiddybub/2d-assets",
                  media_kind="sprite" if is_char else "image",
              )
          )
    return out

  def _catalog_to_candidates(self) -> List[VisualCandidate]:
    out: List[VisualCandidate] = []
    for pack in self.load_catalog():
      p_path = str(pack.get("path") or "").strip("/")
      if not p_path:
        continue
      lic = str(pack.get("license") or "CC0-1.0").replace("-", " ")
      genre = str(pack.get("genre") or "").lower()
      is_char = "character" in genre or "characters/" in p_path.lower()
      tags_txt = " ".join([p_path.replace("/", " "), genre] + [str(t) for t in (pack.get("tags") or [])])
      out.append(
          VisualCandidate(
              path_or_url=f"{_RAW_BASE}{p_path}/Preview.png",
              source_kind="tiddybub",
              width=512,
              height=512,
              title=str(pack.get("title") or pack.get("id") or p_path),
              tags=tags_txt,
              license_name=lic if "cc" in lic.lower() else "CC0 1.0",
              is_local=False,
              author=str(pack.get("credit") or "Tiddybub"),
              attribution_url=str(pack.get("source_page") or f"https://github.com/Tiddybub/2d-assets/tree/main/{p_path}"),
              media_kind="sprite" if is_char else "image",
          )
      )
    return out

  def search(self, query: AssetSearchQuery) -> List[VisualCandidate]:
    if query.media_kind not in ("sprite", "image", "all"):
      return []
    q_toks = expand_query_tokens(query.query)
    allow_sheets = any(k in q_toks for k in ("sheet", "spritesheet", "tilesheet", "atlas", "tile"))

    # 1. Prefer locally installed pack files first (defer Image.open until top-N slice)
    cands = self._list_local_candidates(read_dims=False)
    is_local_scan = bool(cands)
    if not cands:
      tree = self.load_tree()
      for node in tree:
        if node.get("type") != "blob":
          continue
        rel = str(node.get("path") or "")
        low_rel = rel.lower()
        if not low_rel.endswith(_IMG_EXTS):
          continue
        if (not allow_sheets) and any(sk in low_rel for sk in _SHEET_SKIP_TOKENS):
          continue
        stem = os.path.splitext(os.path.basename(rel))[0].replace("_", " ").replace("-", " ")
        is_char = low_rel.startswith("characters/")
        cands.append(
            VisualCandidate(
                path_or_url=f"{_RAW_BASE}{rel}",
                source_kind="tiddybub",
                width=256,
                height=256,
                title=stem,
                tags=rel.replace("/", " "),
                license_name="CC0 1.0",
                is_local=False,
                author="Tiddybub",
                attribution_url=f"https://github.com/Tiddybub/2d-assets/blob/main/{rel}",
                media_kind="sprite" if is_char else "image",
            )
        )
      # If recursive tree was truncated or empty, merge catalog.json pack previews so all 1,101 packs stay searchable
      if (not cands) or self._tree_truncated:
        seen_urls = {c.path_or_url for c in cands}
        for cc in self._catalog_to_candidates():
          if cc.path_or_url not in seen_urls:
            seen_urls.add(cc.path_or_url)
            cands.append(cc)

    if query.media_kind == "sprite":
      cands = [c for c in cands if c.media_kind == "sprite" or "character" in c.tags.lower()]
    if not q_toks:
      top = cands[: max(1, query.limit)]
    else:
      scored = []
      for c in cands:
        if (not allow_sheets) and any(sk in c.title.lower() or sk in c.tags.lower() for sk in _SHEET_SKIP_TOKENS):
          continue
        m_toks = tokenize_visual_text(f"{c.title} {c.tags}")
        hits = len(q_toks & m_toks)
        if hits > 0:
          scored.append((hits, c))
      scored.sort(key=lambda x: x[0], reverse=True)
      top = [c for _, c in scored[: max(1, query.limit)]]

    if is_local_scan:
      sized = []
      for c in top:
        w, h = self._read_local_size(c.path_or_url, os.path.basename(c.path_or_url))
        sized.append(replace(c, width=w, height=h))
      return sized
    return top
