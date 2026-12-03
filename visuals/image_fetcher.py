"""Free image fetcher (DuckDuckGo + Wikimedia fallback) with disk + SQLite cache."""

from functools import lru_cache
import hashlib
from io import BytesIO
import os
import random
import re
import threading
import time
import warnings

try:
  from ddgs import DDGS
except ImportError:
  with warnings.catch_warnings():
    warnings.simplefilter("ignore", RuntimeWarning)
    from duckduckgo_search import DDGS
from PIL import Image, ImageDraw, ImageFilter, ImageOps
import requests

from assets.relevance import VisualCandidate, rank_candidates
from config import IMAGE_CACHE_DIR, get_logger

_LOGGER = get_logger("visuals.image_fetcher")
Image.MAX_IMAGE_PIXELS = 40_000_000

_MAX_IMAGE_BYTES = 15 * 1024 * 1024
_FAILED_QUERY_TTL_SEC = 600.0
_MAX_FAILED_CACHE = 1024

_QUERY_CACHE_LOCK = threading.Lock()
_FAILED_QUERIES: dict[str, float] = {}
_INFLIGHT_LOCKS = {}


def _is_failed_query_cached(q_hash: str) -> bool:
  with _QUERY_CACHE_LOCK:
    ts = _FAILED_QUERIES.get(q_hash)
    if ts is None:
      return False
    if (time.monotonic() - ts) > _FAILED_QUERY_TTL_SEC:
      _FAILED_QUERIES.pop(q_hash, None)
      return False
    return True


def _mark_failed_query(q_hash: str) -> None:
  with _QUERY_CACHE_LOCK:
    if len(_FAILED_QUERIES) >= _MAX_FAILED_CACHE:
      oldest_key = min(_FAILED_QUERIES, key=_FAILED_QUERIES.get)
      _FAILED_QUERIES.pop(oldest_key, None)
    _FAILED_QUERIES[q_hash] = time.monotonic()


def save_validated_cache_image(raw_bytes, cache_path):
  """Validate image bytes, downscale oversized originals, and write atomically to cache."""
  im = Image.open(BytesIO(raw_bytes)).convert("RGB")
  if min(im.size) < 160:
    return False
  max_side = 1280
  if max(im.size) > max_side:
    resample_lanczos = getattr(Image, "Resampling", Image).LANCZOS
    im.thumbnail((max_side, max_side), resample_lanczos)
  os.makedirs(os.path.dirname(cache_path), exist_ok=True)
  tmp_path = f"{cache_path}.{os.getpid()}_{random.randint(1000, 9999)}.tmp"
  im.save(tmp_path, format="JPEG", quality=90)
  os.replace(tmp_path, cache_path)
  return True


def download_candidate_image(url, cache_path, timeout=2.2):
  if not url or not str(url).startswith(("http://", "https://")):
    return False
  headers = {"User-Agent": "Mozilla/5.0 (compatible; AIPlaylistStudio/1.0)"}
  with requests.get(url, headers=headers, timeout=timeout, stream=True) as r:
    ctype = (r.headers.get("content-type") or "").lower()
    if r.status_code != 200 or not ("image" in ctype or not ctype):
      return False
    content_len = r.headers.get("content-length")
    if content_len and content_len.isdigit() and int(content_len) > _MAX_IMAGE_BYTES:
      _LOGGER.warning("Skipping oversized image (%s bytes): %s", content_len, url)
      return False
    chunks = []
    total = 0
    for chunk in r.iter_content(chunk_size=65536):
      if not chunk:
        continue
      total += len(chunk)
      if total > _MAX_IMAGE_BYTES:
        _LOGGER.warning("Aborted image download exceeding %d bytes: %s", _MAX_IMAGE_BYTES, url)
        return False
      chunks.append(chunk)
    return save_validated_cache_image(b"".join(chunks), cache_path)


def _get_query_lock(q_hash: str) -> threading.Lock:
  with _QUERY_CACHE_LOCK:
    lock = _INFLIGHT_LOCKS.get(q_hash)
    if lock is None:
      lock = threading.Lock()
      _INFLIGHT_LOCKS[q_hash] = lock
    return lock


def _collect_wikimedia_candidates(norm_q: str):
  candidates = []
  try:
    with requests.get(
        "https://commons.wikimedia.org/w/api.php",
        params={
            "action": "query",
            "generator": "search",
            "gsrsearch": norm_q,
            "gsrnamespace": 6,
            "gsrlimit": 6,
            "prop": "imageinfo",
            "iiprop": "url|size|extmetadata",
            "iiurlwidth": 1000,
            "format": "json",
        },
        headers={"User-Agent": "AIPlaylistStudio/1.0 (free educational renderer)"},
        timeout=2.2,
    ) as wiki_res:
      if wiki_res.status_code != 200:
        return candidates
      pages = (wiki_res.json().get("query") or {}).get("pages", {})
      for page in pages.values():
        infos = page.get("imageinfo") or []
        if not infos:
          continue
        info = infos[0]
        img_url = info.get("thumburl") or info.get("url")
        if not img_url:
          continue
        ext_meta = info.get("extmetadata") or {}
        lic_name = (ext_meta.get("LicenseShortName") or {}).get("value") or "CC"
        title = str(page.get("title") or "").replace("File:", "")
        candidates.append(
            VisualCandidate(
                path_or_url=img_url,
                source_kind="wikimedia",
                width=int(info.get("thumbwidth") or info.get("width") or 0),
                height=int(info.get("thumbheight") or info.get("height") or 0),
                title=title,
                tags=norm_q,
                license_name=str(lic_name),
                is_local=False,
            )
        )
  except Exception:
    pass
  return candidates


def _collect_ddgs_candidates(norm_q: str):
  candidates = []
  try:
    with warnings.catch_warnings():
      warnings.simplefilter("ignore", RuntimeWarning)
      with DDGS() as ddgs:
        for res in ddgs.images(norm_q, max_results=6):
          img_url = res.get("image") or res.get("thumbnail")
          if not img_url:
            continue
          candidates.append(
              VisualCandidate(
                  path_or_url=img_url,
                  source_kind="web",
                  width=int(res.get("width") or 0),
                  height=int(res.get("height") or 0),
                  title=str(res.get("title") or ""),
                  tags=norm_q,
                  license_name="web",
                  is_local=False,
              )
          )
  except Exception:
    pass
  return candidates


def fetch_illustration_sync(
    query,
    save_path=None,
    store=None,
    target_aspect=(1280, 720),
    used_assets=None,
    asset_library=None,
):
  """Resolve best visual asset: local/PDF library -> scored Wikimedia/DDG -> cached JPEG."""
  norm_q = re.sub(r"\s+", " ", (query or "").strip())
  if not norm_q:
    return None

  # 1. Prefer project-local PDF figures, user uploads, bundled packs, or cached local matches
  if asset_library is not None:
    local_hit = asset_library.find_best_local_asset(
        norm_q, target_aspect=target_aspect, used_assets=used_assets
    )
    if local_hit:
      if used_assets is not None:
        with _QUERY_CACHE_LOCK:
          used_assets.add(local_hit)
      return local_hit

  q_key = norm_q.lower()
  q_hash = hashlib.md5(q_key.encode("utf-8")).hexdigest()[:16]
  cache_path = save_path or os.path.join(IMAGE_CACHE_DIR, f"{q_hash}.jpg")

  if os.path.exists(cache_path) and os.path.getsize(cache_path) > 1500:
    if not (used_assets and cache_path in used_assets):
      if used_assets is not None:
        with _QUERY_CACHE_LOCK:
          used_assets.add(cache_path)
      return cache_path
  if _is_failed_query_cached(q_hash):
    return None

  with _get_query_lock(q_hash):
    if os.path.exists(cache_path) and os.path.getsize(cache_path) > 1500:
      if not (used_assets and cache_path in used_assets):
        if used_assets is not None:
          used_assets.add(cache_path)
        return cache_path
    if _is_failed_query_cached(q_hash):
      return None

    # 2. Collect open-licensed Wikimedia Commons first, then DDG web fallback only if needed
    candidates = _collect_wikimedia_candidates(norm_q)
    if not candidates:
      candidates.extend(_collect_ddgs_candidates(norm_q))

    ranked = rank_candidates(
        candidates, norm_q, target_aspect=target_aspect, used_assets=used_assets
    )
    for alt_idx, (_, cand) in enumerate(ranked[:3]):
      target_cache = (
          cache_path
          if not (used_assets and cache_path in used_assets)
          else os.path.join(IMAGE_CACHE_DIR, f"{q_hash}_{alt_idx}.jpg")
      )
      try:
        if download_candidate_image(cand.path_or_url, target_cache, timeout=2.2):
          if store is not None:
            store.record_asset(
                f"img:{hashlib.md5(cand.path_or_url.encode('utf-8')).hexdigest()[:16]}",
                "image",
                target_cache,
                norm_q,
            )
          if used_assets is not None:
            used_assets.add(target_cache)
          return target_cache
      except Exception:
        continue

    _mark_failed_query(q_hash)
  return None


@lru_cache(maxsize=64)
def prepare_framed_image(img_path, target_w, target_h, accent_rgb):
  """Smart-crop, apply rounded corners + border + shadow, and cache RGBA frame."""
  resample_lanczos = getattr(Image, "Resampling", Image).LANCZOS
  raw = Image.open(img_path).convert("RGBA")
  fitted = ImageOps.fit(raw, (target_w, target_h), method=resample_lanczos)

  mask = Image.new("L", (target_w, target_h), 0)
  ImageDraw.Draw(mask).rounded_rectangle([(0, 0), (target_w, target_h)], radius=18, fill=255)
  rounded = Image.new("RGBA", (target_w, target_h), (0, 0, 0, 0))
  rounded.paste(fitted, (0, 0), mask)

  pad = 8
  framed = Image.new("RGBA", (target_w + pad * 2, target_h + pad * 2), (0, 0, 0, 0))
  fd = ImageDraw.Draw(framed)
  fd.rounded_rectangle(
      [(pad + 3, pad + 4), (pad + target_w + 3, pad + target_h + 4)],
      radius=20,
      fill=(6, 10, 20, 175),
  )
  framed.paste(rounded, (pad, pad), rounded)
  fd.rounded_rectangle(
      [(pad, pad), (pad + target_w, pad + target_h)],
      radius=18,
      outline=accent_rgb + (235,),
      width=3,
  )
  return framed


@lru_cache(maxsize=32)
def prepare_cinema_backdrop(img_path, W, H):
  """Prepare a full-bleed atmospheric cinema backdrop with subtle vignette gradient."""
  resample_lanczos = getattr(Image, "Resampling", Image).LANCZOS
  raw = Image.open(img_path).convert("RGB")
  bg = ImageOps.fit(raw, (W, H), method=resample_lanczos).filter(ImageFilter.GaussianBlur(radius=1.0))
  rgba = bg.convert("RGBA")
  # Subtle cinematic darkening gradient at bottom & top so subtitles & bars pop cleanly
  overlay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
  od = ImageDraw.Draw(overlay)
  for y in range(H):
    ratio = y / max(1, H - 1)
    if ratio < 0.28:
      alpha = max(35, int(35 + 135 * (1.0 - ratio / 0.28)))
    elif ratio > 0.52:
      alpha = min(220, int(35 + 185 * ((ratio - 0.52) / 0.48)))
    else:
      alpha = 35
    od.line([(0, y), (W, y)], fill=(8, 12, 24, alpha))
  return Image.alpha_composite(rgba, overlay).convert("RGB")
