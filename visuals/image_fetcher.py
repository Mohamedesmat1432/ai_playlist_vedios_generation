"""Free image fetcher (DuckDuckGo + Wikimedia fallback) with disk + SQLite cache."""

from functools import lru_cache
import hashlib
from io import BytesIO
import os
import random
import re
import threading
import time
from typing import List, Optional
import warnings

try:
  from ddgs import DDGS
except ImportError:
  with warnings.catch_warnings():
    warnings.simplefilter("ignore", RuntimeWarning)
    from duckduckgo_search import DDGS
from PIL import Image, ImageDraw, ImageFilter, ImageOps
import requests

from assets.providers.base import is_license_allowed
from assets.providers.hub import AssetHubService, get_default_license_policy
from assets.relevance import VisualCandidate, is_watermarked_candidate, rank_candidates
from config import IMAGE_CACHE_DIR, get_logger
from visuals.media_providers import (
    build_pollinations_image_url,
    collect_pexels_image_candidates,
    collect_pixabay_image_candidates,
)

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


def download_candidate_image(url, cache_path, timeout=4.5):
  if not url or not str(url).startswith(("http://", "https://")):
    return False
  clean_url = str(url).split("?", 1)[0].lower()
  if clean_url.endswith((".svg", ".gif", ".ico")):
    return False
  headers = {"User-Agent": "Mozilla/5.0 (compatible; AIPlaylistStudio/1.0)"}
  with requests.get(url, headers=headers, timeout=timeout, stream=True) as r:
    ctype = (r.headers.get("content-type") or "").lower()
    if r.status_code != 200 or not ("image" in ctype or not ctype):
      return False
    if "svg" in ctype or "gif" in ctype:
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
  q_parts = [norm_q]
  words = [w for w in norm_q.split() if len(w) >= 3]
  if len(words) > 2:
    q_parts.append(" ".join(words[:2]))
  seen_urls = set()
  for q_try in q_parts:
    try:
      with requests.get(
          "https://commons.wikimedia.org/w/api.php",
          params={
              "action": "query",
              "generator": "search",
              "gsrsearch": q_try,
              "gsrnamespace": 6,
              "gsrlimit": 6,
              "prop": "imageinfo",
              "iiprop": "url|size|extmetadata",
              "iiurlwidth": 1000,
              "format": "json",
          },
          headers={"User-Agent": "AIPlaylistStudio/1.0 (free educational renderer)"},
          timeout=3.5,
      ) as wiki_res:
        if wiki_res.status_code != 200:
          continue
        pages = (wiki_res.json().get("query") or {}).get("pages", {})
        for page in pages.values():
          infos = page.get("imageinfo") or []
          if not infos:
            continue
          info = infos[0]
          img_url = info.get("thumburl") or info.get("url")
          if not img_url or img_url in seen_urls:
            continue
          low_u = img_url.split("?", 1)[0].lower()
          if low_u.endswith((".svg", ".pdf", ".ogg", ".ogv", ".webm")):
            continue
          seen_urls.add(img_url)
          ext_meta = info.get("extmetadata") or {}
          lic_name = (ext_meta.get("LicenseShortName") or {}).get("value") or "CC"
          artist = re.sub(r"<[^>]+>", "", str((ext_meta.get("Artist") or {}).get("value") or "")).strip()
          desc_url = str(info.get("descriptionurl") or img_url)
          title = str(page.get("title") or "").replace("File:", "")
          candidates.append(
              VisualCandidate(
                  path_or_url=img_url,
                  source_kind="wikimedia",
                  width=int(info.get("thumbwidth") or info.get("width") or 0),
                  height=int(info.get("thumbheight") or info.get("height") or 0),
                  title=title,
                  tags=q_try,
                  license_name=str(lic_name),
                  is_local=False,
                  author=artist,
                  attribution_url=desc_url,
                  media_kind="image",
              )
          )
      if candidates:
        break
    except Exception:
      pass
  return candidates


def _collect_wikipedia_candidates(norm_q: str):
  """Zero-key curated article lead photography via Wikipedia PageImages API."""
  candidates = []
  try:
    with requests.get(
        "https://en.wikipedia.org/w/api.php",
        params={
            "action": "query",
            "generator": "search",
            "gsrsearch": norm_q,
            "gsrlimit": 5,
            "prop": "pageimages",
            "piprop": "thumbnail|name",
            "pithumbsize": 1200,
            "format": "json",
        },
        headers={"User-Agent": "AIPlaylistStudio/1.0 (free educational renderer)"},
        timeout=3.0,
    ) as resp:
      if resp.status_code != 200:
        return []
      pages = (resp.json().get("query") or {}).get("pages", {})
      for page in pages.values():
        thumb = page.get("thumbnail") or {}
        img_url = str(thumb.get("source") or "").strip()
        if not img_url or img_url.lower().endswith((".svg", ".gif", ".ico")):
          continue
        w = int(thumb.get("width") or 0)
        h = int(thumb.get("height") or 0)
        if min(w, h) < 260:
          continue
        candidates.append(
            VisualCandidate(
                path_or_url=img_url,
                source_kind="wikipedia",
                width=w,
                height=h,
                title=f"{page.get('title', '')} {page.get('pageimage', '')}".strip(),
                tags=norm_q,
                license_name="CC-BY-SA",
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
    allow_ai_fallback: Optional[bool] = None,
    ai_seed: Optional[int] = None,
    style_hint: str = "",
    license_policy: Optional[str] = None,
    preferred_providers: Optional[List[str]] = None,
):
  """Resolve best visual asset: local/PDF/Kenney/Tiddybub -> scored Hub/Wikimedia/Pexels/Pixabay/DDG -> AI."""
  norm_q = re.sub(r"\s+", " ", (query or "").strip())
  if not norm_q:
    return None
  hub_policy = license_policy or get_default_license_policy()

  q_lower = norm_q.lower()
  _sprite_tokens = ("cartoon", "sprite", "pixel", "game", "icon", "ui", "2d", "avatar", "sticker", "knight", "wizard")
  allow_sprites = (str(style_hint or "").strip().lower() == "cartoon") or any(tok in q_lower for tok in _sprite_tokens)

  # 1. Prefer project-local PDF figures, user uploads, bundled packs, or cached local matches
  if asset_library is not None:
    try:
      local_hit = asset_library.find_best_local_asset(
          norm_q, target_aspect=target_aspect, used_assets=used_assets, allow_sprites=allow_sprites
      )
    except TypeError:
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
  cache_path = save_path or os.path.join(IMAGE_CACHE_DIR, f"{q_hash}_v2.jpg")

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

    # 2. Collect from both DuckDuckGo Images (real photos) and Wikimedia Commons, then rank together
    queries_to_try = [norm_q]
    q_words = [w for w in norm_q.split() if len(w) >= 3]
    if len(q_words) > 3:
      core_q = " ".join(sorted(q_words, key=len, reverse=True)[:3])
      if core_q.lower() != norm_q.lower():
        queries_to_try.append(core_q)

    hub_service = AssetHubService(store=store)
    if preferred_providers:
      provider_filter = ",".join(preferred_providers)
    else:
      _tex_tokens = ("texture", "hdri", "backdrop", "wood", "marble", "brick", "metal")
      use_polyhaven = any(tok in q_lower for tok in _tex_tokens)
      provider_filter = "all" if allow_sprites else ("local,polyhaven,openverse" if use_polyhaven else "local,openverse")
    for attempt_q in queries_to_try:
      candidates = _collect_ddgs_candidates(attempt_q)
      wiki_cands = _collect_wikimedia_candidates(attempt_q)
      wp_cands = _collect_wikipedia_candidates(attempt_q)
      if license_policy is not None:
        wiki_cands = [c for c in wiki_cands if is_license_allowed(c.license_name, policy=license_policy)]
        wp_cands = [c for c in wp_cands if is_license_allowed(c.license_name, policy=license_policy)]
        if license_policy in ("cc0_only", "commercial_ok"):
          candidates = []
      candidates.extend(wp_cands)
      candidates.extend(wiki_cands)
      candidates.extend(collect_pexels_image_candidates(attempt_q, target_aspect=target_aspect))
      candidates.extend(collect_pixabay_image_candidates(attempt_q))
      try:
        hub_cands = hub_service.search(
            attempt_q,
            provider=provider_filter,
            media_kind="image",
            license_policy=hub_policy,
            target_aspect=target_aspect,
            limit=8,
        )
        candidates.extend(hub_cands)
      except Exception as err:
        _LOGGER.debug("AssetHub search skipped: %s", err)
      # Hard-filter watermarked stock previews before ranking/downloading
      candidates = [c for c in candidates if not is_watermarked_candidate(c)]
      if not candidates:
        continue

      ranked = rank_candidates(
          candidates, attempt_q, target_aspect=target_aspect, used_assets=used_assets
      )
      for alt_idx, (cand_score, cand) in enumerate(ranked[:5]):
        if cand_score < 0.0:
          continue
        if cand.is_local and os.path.isfile(cand.path_or_url):
          if used_assets is not None:
            used_assets.add(cand.path_or_url)
          return cand.path_or_url
        target_cache = (
            cache_path
            if not (used_assets and cache_path in used_assets)
            else os.path.join(IMAGE_CACHE_DIR, f"{q_hash}_{alt_idx}.jpg")
        )
        try:
          if download_candidate_image(cand.path_or_url, target_cache, timeout=4.5):
            if store is not None:
              store.record_asset(
                  f"img:{hashlib.md5(cand.path_or_url.encode('utf-8')).hexdigest()[:16]}",
                  "image",
                  target_cache,
                  norm_q,
              )
              hub_service.record_downloaded_candidate(cand, target_cache)
            if used_assets is not None:
              used_assets.add(target_cache)
            return target_cache
        except Exception:
          continue

    use_ai = (
        allow_ai_fallback
        if allow_ai_fallback is not None
        else os.environ.get("COURSE_ENABLE_AI_IMAGES", "1").strip() == "1"
    )
    if use_ai:
      seed_val = ai_seed if ai_seed is not None else (int(q_hash[:8], 16) % 100000)
      ai_url = build_pollinations_image_url(
          norm_q, target_aspect=target_aspect, seed=seed_val, style_hint=style_hint
      )
      try:
        if download_candidate_image(ai_url, cache_path, timeout=12.0):
          if store is not None:
            store.record_asset(
                f"ai:{hashlib.md5(ai_url.encode('utf-8')).hexdigest()[:16]}",
                "image",
                cache_path,
                norm_q,
            )
          if used_assets is not None:
            used_assets.add(cache_path)
          return cache_path
      except Exception:
        pass

    _mark_failed_query(q_hash)
  return None


@lru_cache(maxsize=64)
def prepare_framed_image(img_path, target_w, target_h, accent_rgb):
  """Preserve diagrams/aspect mismatches via blur-pad contain; crop only well-matched photos."""
  resample_lanczos = getattr(Image, "Resampling", Image).LANCZOS
  raw = Image.open(img_path).convert("RGBA")
  src_w, src_h = max(1, raw.width), max(1, raw.height)
  src_ar = src_w / src_h
  tgt_ar = max(1, target_w) / max(1, target_h)
  ar_ratio = max(src_ar / tgt_ar, tgt_ar / src_ar)

  # Detect bright/diagram borders or noticeable aspect mismatch so labels & edges never get sliced off
  corners = [
      raw.getpixel((2, 2))[:3],
      raw.getpixel((max(0, src_w - 3), 2))[:3],
      raw.getpixel((2, max(0, src_h - 3)))[:3],
      raw.getpixel((max(0, src_w - 3), max(0, src_h - 3)))[:3],
  ]
  looks_like_diagram = sum(1 for r, g, b in corners if (r + g + b) >= 590) >= 2

  if looks_like_diagram or ar_ratio > 1.08:
    bg_blur = ImageOps.fit(raw, (target_w, target_h), method=resample_lanczos).filter(
        ImageFilter.GaussianBlur(radius=14)
    )
    if looks_like_diagram:
      # Keep clean bright/neutral card backing for crisp white-background scientific diagrams
      fitted = Image.new("RGBA", (target_w, target_h), (244, 247, 252, 255))
    else:
      darken = Image.new("RGBA", (target_w, target_h), (8, 12, 24, 115))
      fitted = Image.alpha_composite(bg_blur, darken)
    contained = ImageOps.contain(raw, (target_w - 8, target_h - 8), method=resample_lanczos)
    px = (target_w - contained.width) // 2
    py = (target_h - contained.height) // 2
    fitted.paste(contained, (px, py), contained)
  else:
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
