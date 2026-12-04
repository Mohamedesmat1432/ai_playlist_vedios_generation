"""Free media & B-Roll providers: Pexels, Pixabay, and deterministic Pollinations AI scenes."""

import hashlib
import os
import random
import re
from typing import List, Optional, Tuple
from urllib.parse import quote

import requests

from assets.providers.base import is_license_allowed
from assets.relevance import VisualCandidate, rank_candidates
from config import IMAGE_CACHE_DIR, get_logger

_LOGGER = get_logger("visuals.media_providers")
_MAX_VIDEO_BYTES = 28 * 1024 * 1024


def _orientation_for_aspect(target_aspect: Tuple[int, int]) -> str:
  w, h = int(target_aspect[0]), int(target_aspect[1])
  if h > w:
    return "portrait"
  if w > h:
    return "landscape"
  return "square"


def collect_pexels_video_candidates(
    query: str,
    target_aspect: Tuple[int, int] = (1280, 720),
    api_key: Optional[str] = None,
    per_page: int = 5,
) -> List[VisualCandidate]:
  key = (api_key or os.environ.get("PEXELS_API_KEY", "")).strip()
  if not key or not query.strip():
    return []
  orient = _orientation_for_aspect(target_aspect)
  out: List[VisualCandidate] = []
  try:
    with requests.get(
        "https://api.pexels.com/videos/search",
        params={"query": query, "per_page": per_page, "orientation": orient},
        headers={"Authorization": key},
        timeout=5.0,
    ) as resp:
      if resp.status_code != 200:
        return []
      for vid in (resp.json().get("videos") or []):
        files = vid.get("video_files") or []
        mp4s = [f for f in files if f.get("file_type") == "video/mp4" and f.get("link")]
        if not mp4s:
          continue
        # Prefer HD 720p-1080p stream without downloading 4K bloat
        mp4s.sort(key=lambda f: abs(int(f.get("width") or 1280) - target_aspect[0]))
        best = mp4s[0]
        out.append(
            VisualCandidate(
                path_or_url=best["link"],
                source_kind="pexels_video",
                width=int(best.get("width") or target_aspect[0]),
                height=int(best.get("height") or target_aspect[1]),
                title=query,
                tags=str(vid.get("url") or ""),
                license_name="Pexels Free",
                is_local=False,
            )
        )
  except Exception as err:
    _LOGGER.debug("Pexels video search skipped: %s", err)
  return out


def collect_pexels_image_candidates(
    query: str,
    target_aspect: Tuple[int, int] = (1280, 720),
    api_key: Optional[str] = None,
    per_page: int = 6,
) -> List[VisualCandidate]:
  key = (api_key or os.environ.get("PEXELS_API_KEY", "")).strip()
  if not key or not query.strip():
    return []
  orient = _orientation_for_aspect(target_aspect)
  out: List[VisualCandidate] = []
  try:
    with requests.get(
        "https://api.pexels.com/v1/search",
        params={"query": query, "per_page": per_page, "orientation": orient},
        headers={"Authorization": key},
        timeout=4.5,
    ) as resp:
      if resp.status_code != 200:
        return []
      for ph in (resp.json().get("photos") or []):
        src = ph.get("src") or {}
        url = src.get("large2x") or src.get("large") or src.get("original")
        if not url:
          continue
        out.append(
            VisualCandidate(
                path_or_url=url,
                source_kind="pexels",
                width=int(ph.get("width") or 1280),
                height=int(ph.get("height") or 720),
                title=str(ph.get("alt") or query),
                tags=query,
                license_name="Pexels Free",
                is_local=False,
            )
        )
  except Exception as err:
    _LOGGER.debug("Pexels image search skipped: %s", err)
  return out


def collect_pixabay_video_candidates(
    query: str,
    target_aspect: Tuple[int, int] = (1280, 720),
    api_key: Optional[str] = None,
    per_page: int = 5,
) -> List[VisualCandidate]:
  key = (api_key or os.environ.get("PIXABAY_API_KEY", "")).strip()
  if not key or not query.strip():
    return []
  out: List[VisualCandidate] = []
  try:
    with requests.get(
        "https://pixabay.com/api/videos/",
        params={"key": key, "q": query, "per_page": per_page, "safesearch": "true"},
        timeout=5.0,
    ) as resp:
      if resp.status_code != 200:
        return []
      for hit in (resp.json().get("hits") or []):
        vids = hit.get("videos") or {}
        chosen = vids.get("medium") or vids.get("large") or vids.get("small") or {}
        url = chosen.get("url")
        if not url:
          continue
        out.append(
            VisualCandidate(
                path_or_url=url,
                source_kind="pixabay_video",
                width=int(chosen.get("width") or target_aspect[0]),
                height=int(chosen.get("height") or target_aspect[1]),
                title=str(hit.get("tags") or query),
                tags=str(hit.get("tags") or ""),
                license_name="Pixabay Free",
                is_local=False,
            )
        )
  except Exception as err:
    _LOGGER.debug("Pixabay video search skipped: %s", err)
  return out


def collect_pixabay_image_candidates(
    query: str,
    api_key: Optional[str] = None,
    per_page: int = 6,
) -> List[VisualCandidate]:
  key = (api_key or os.environ.get("PIXABAY_API_KEY", "")).strip()
  if not key or not query.strip():
    return []
  out: List[VisualCandidate] = []
  try:
    with requests.get(
        "https://pixabay.com/api/",
        params={"key": key, "q": query, "per_page": per_page, "image_type": "photo", "safesearch": "true"},
        timeout=4.5,
    ) as resp:
      if resp.status_code != 200:
        return []
      for hit in (resp.json().get("hits") or []):
        url = hit.get("largeImageURL") or hit.get("webformatURL")
        if not url:
          continue
        out.append(
            VisualCandidate(
                path_or_url=url,
                source_kind="pixabay",
                width=int(hit.get("imageWidth") or 1280),
                height=int(hit.get("imageHeight") or 720),
                title=str(hit.get("tags") or query),
                tags=str(hit.get("tags") or ""),
                license_name="Pixabay Free",
                is_local=False,
            )
        )
  except Exception as err:
    _LOGGER.debug("Pixabay image search skipped: %s", err)
  return out


def collect_wikimedia_video_candidates(
    query: str,
    target_aspect: Tuple[int, int] = (1280, 720),
    per_page: int = 5,
) -> List[VisualCandidate]:
  """Zero-key CC0/CC-BY video B-Roll search via Wikimedia Commons API."""
  if not query.strip():
    return []
  out: List[VisualCandidate] = []
  try:
    with requests.get(
        "https://commons.wikimedia.org/w/api.php",
        params={
            "action": "query",
            "generator": "search",
            "gsrsearch": f"{query.strip()} filetype:video",
            "gsrnamespace": 6,
            "gsrlimit": per_page,
            "prop": "imageinfo",
            "iiprop": "url|size|mime|extmetadata",
            "format": "json",
        },
        headers={"User-Agent": "AIPlaylistStudio/1.0 (free educational renderer)"},
        timeout=4.5,
    ) as resp:
      if resp.status_code != 200:
        return []
      pages = (resp.json().get("query") or {}).get("pages", {})
      for page in pages.values():
        infos = page.get("imageinfo") or []
        if not infos:
          continue
        info = infos[0]
        url = info.get("url") or ""
        mime = (info.get("mime") or "").lower()
        size_bytes = int(info.get("size") or 0)
        if not url or ("video" not in mime and not url.lower().endswith((".webm", ".mp4", ".ogv"))):
          continue
        if size_bytes > _MAX_VIDEO_BYTES:
          continue
        ext_meta = info.get("extmetadata") or {}
        lic = (ext_meta.get("LicenseShortName") or {}).get("value") or "CC"
        artist = re.sub(r"<[^>]+>", "", str((ext_meta.get("Artist") or {}).get("value") or "")).strip()
        desc_url = str(info.get("descriptionurl") or url)
        title = str(page.get("title") or "").replace("File:", "")
        out.append(
            VisualCandidate(
                path_or_url=url,
                source_kind="wikimedia_video",
                width=int(info.get("width") or target_aspect[0]),
                height=int(info.get("height") or target_aspect[1]),
                title=title,
                tags=query,
                license_name=str(lic),
                is_local=False,
                author=artist,
                attribution_url=desc_url,
                media_kind="video",
            )
        )
  except Exception as err:
    _LOGGER.debug("Wikimedia video search skipped: %s", err)
  return out


def collect_wikimedia_audio_candidates(
    query: str,
    license_policy: str = "cc0_only",
    per_page: int = 5,
) -> List[VisualCandidate]:
  """Zero-key CC0/CC-BY audio & SFX search via Wikimedia Commons API with license filtering."""
  if not query.strip():
    return []
  out: List[VisualCandidate] = []
  try:
    with requests.get(
        "https://commons.wikimedia.org/w/api.php",
        params={
            "action": "query",
            "generator": "search",
            "gsrsearch": f"{query.strip()} filetype:audio",
            "gsrnamespace": 6,
            "gsrlimit": max(per_page * 2, per_page),
            "prop": "imageinfo",
            "iiprop": "url|size|mime|extmetadata",
            "format": "json",
        },
        headers={"User-Agent": "AIPlaylistStudio/1.0 (free educational renderer)"},
        timeout=4.5,
    ) as resp:
      if resp.status_code != 200:
        return []
      pages = (resp.json().get("query") or {}).get("pages", {})
      for page in pages.values():
        infos = page.get("imageinfo") or []
        if not infos:
          continue
        info = infos[0]
        url = str(info.get("url") or "")
        mime = str(info.get("mime") or "").lower()
        size_bytes = int(info.get("size") or 0)
        if not url or ("audio" not in mime and not url.lower().endswith((".ogg", ".mp3", ".wav", ".flac"))):
          continue
        if size_bytes > _MAX_VIDEO_BYTES:
          continue
        ext_meta = info.get("extmetadata") or {}
        lic = str((ext_meta.get("LicenseShortName") or {}).get("value") or "CC")
        if not is_license_allowed(lic, policy=license_policy):
          continue
        artist = re.sub(r"<[^>]+>", "", str((ext_meta.get("Artist") or {}).get("value") or "")).strip()
        desc_url = str(info.get("descriptionurl") or url)
        title = str(page.get("title") or "").replace("File:", "")
        out.append(
            VisualCandidate(
                path_or_url=url,
                source_kind="wikimedia_audio",
                width=0,
                height=0,
                title=title,
                tags=query,
                license_name=lic,
                is_local=False,
                author=artist,
                attribution_url=desc_url,
                media_kind="audio",
            )
        )
        if len(out) >= per_page:
          break
  except Exception as err:
    _LOGGER.debug("Wikimedia audio search skipped: %s", err)
  return out


def collect_nasa_video_candidates(
    query: str,
    target_aspect: Tuple[int, int] = (1280, 720),
    per_page: int = 3,
) -> List[VisualCandidate]:
  """Zero-key Public Domain HD video search via NASA Image & Video Library API."""
  if not query.strip():
    return []
  out: List[VisualCandidate] = []
  try:
    with requests.get(
        "https://images-api.nasa.gov/search",
        params={"q": query.strip(), "media_type": "video", "page_size": per_page},
        timeout=4.5,
    ) as resp:
      if resp.status_code != 200:
        return []
      items = ((resp.json().get("collection") or {}).get("items") or [])[:per_page]
      for it in items:
        data = (it.get("data") or [{}])[0]
        manifest_url = it.get("href")
        if not manifest_url:
          continue
        try:
          with requests.get(manifest_url, timeout=3.5) as mresp:
            if mresp.status_code != 200:
              continue
            urls = mresp.json() if isinstance(mresp.json(), list) else []
            mp4s = [u for u in urls if isinstance(u, str) and u.lower().endswith(".mp4")]
            chosen = next((u for u in mp4s if "~medium" in u or "~small" in u), mp4s[0] if mp4s else "")
            if not chosen:
              continue
            out.append(
                VisualCandidate(
                    path_or_url=chosen,
                    source_kind="nasa_video",
                    width=int(target_aspect[0]),
                    height=int(target_aspect[1]),
                    title=str(data.get("title") or query),
                    tags=" ".join(data.get("keywords") or []) or query,
                    license_name="Public Domain (NASA)",
                    is_local=False,
                )
            )
        except Exception:
          continue
  except Exception as err:
    _LOGGER.debug("NASA video search skipped: %s", err)
  return out


def collect_archive_video_candidates(
    query: str,
    target_aspect: Tuple[int, int] = (1280, 720),
    per_page: int = 3,
) -> List[VisualCandidate]:
  """Zero-key Public Domain / CC0 stock video search via Internet Archive."""
  if not query.strip():
    return []
  out: List[VisualCandidate] = []
  try:
    q_expr = f"({query.strip()}) AND mediatype:movies AND (licenseurl:*publicdomain* OR licenseurl:*zero*)"
    with requests.get(
        "https://archive.org/advancedsearch.php",
        params={"q": q_expr, "fl[]": ["identifier", "title"], "rows": per_page, "output": "json"},
        timeout=4.5,
    ) as resp:
      if resp.status_code != 200:
        return []
      docs = ((resp.json().get("response") or {}).get("docs") or [])[:per_page]
      for doc in docs:
        ident = str(doc.get("identifier") or "").strip()
        if not ident:
          continue
        try:
          with requests.get(f"https://archive.org/metadata/{ident}/files", timeout=3.5) as fresp:
            if fresp.status_code != 200:
              continue
            files = fresp.json().get("result") or []
            mp4 = next(
                (
                    f for f in files
                    if str(f.get("name") or "").lower().endswith(".mp4")
                    and int(f.get("size") or 0) <= _MAX_VIDEO_BYTES
                ),
                None,
            )
            if not mp4:
              continue
            out.append(
                VisualCandidate(
                    path_or_url=f"https://archive.org/download/{ident}/{mp4['name']}",
                    source_kind="archive_video",
                    width=int(target_aspect[0]),
                    height=int(target_aspect[1]),
                    title=str(doc.get("title") or query),
                    tags=query,
                    license_name="CC0 / Public Domain",
                    is_local=False,
                )
            )
        except Exception:
          continue
  except Exception as err:
    _LOGGER.debug("Archive.org video search skipped: %s", err)
  return out


def build_pollinations_image_url(
    prompt: str,
    target_aspect: Tuple[int, int] = (1280, 720),
    seed: Optional[int] = None,
    style_hint: str = "",
) -> str:
  """Build a zero-key deterministic Pollinations AI image generation URL."""
  w, h = int(target_aspect[0]), int(target_aspect[1])
  style_clean = str(style_hint or "").strip().lower()
  if style_clean == "cartoon":
    qual_suffix = "clean colorful storybook illustration, expressive lighting, no text, no watermark"
  elif style_clean in ("cinema", "shorts", "educational", "course", "tips", ""):
    qual_suffix = "photorealistic editorial photography, natural lighting, sharp focus, no text, no watermark"
  else:
    qual_suffix = f"{style_clean}, sharp focus, no text, no watermark"
  full_prompt = f"{prompt.strip()}, {qual_suffix}".strip(", ")
  seed_val = int(seed if seed is not None else 42)
  return (
      f"https://image.pollinations.ai/prompt/{quote(full_prompt)}"
      f"?width={w}&height={h}&seed={seed_val}&nologo=true"
  )


def download_candidate_video(url: str, cache_path: str, timeout: float = 10.0) -> bool:
  """Safely download and cache a free B-Roll MP4 clip under size limits."""
  if not url or not str(url).startswith(("http://", "https://")):
    return False
  headers = {"User-Agent": "Mozilla/5.0 (compatible; AIPlaylistStudio/1.0)"}
  try:
    with requests.get(url, headers=headers, timeout=timeout, stream=True) as r:
      if r.status_code != 200:
        return False
      clen = r.headers.get("content-length")
      if clen and clen.isdigit() and int(clen) > _MAX_VIDEO_BYTES:
        _LOGGER.warning("Skipping oversized B-Roll video (%s bytes): %s", clen, url)
        return False
      os.makedirs(os.path.dirname(cache_path), exist_ok=True)
      tmp_p = f"{cache_path}.{os.getpid()}_{random.randint(1000, 9999)}.tmp.mp4"
      total = 0
      with open(tmp_p, "wb") as fh:
        for chunk in r.iter_content(chunk_size=65536):
          if not chunk:
            continue
          total += len(chunk)
          if total > _MAX_VIDEO_BYTES:
            fh.close()
            os.remove(tmp_p)
            return False
          fh.write(chunk)
      if total < 4096:
        os.remove(tmp_p)
        return False
      os.replace(tmp_p, cache_path)
      return True
  except Exception as err:
    _LOGGER.debug("Video download failed (%s): %s", url, err)
    return False


def fetch_broll_video_sync(
    query: str,
    target_aspect: Tuple[int, int] = (1280, 720),
    used_assets: Optional[set] = None,
    asset_library=None,
    store=None,
    license_policy: Optional[str] = None,
) -> Optional[str]:
  """Resolve a local or free-API MP4 B-Roll clip matching query and aspect ratio."""
  norm_q = " ".join((query or "").split())
  if not norm_q:
    return None

  if asset_library is not None:
    local_vids = asset_library.list_video_broll_candidates()
    if local_vids:
      ranked = rank_candidates(local_vids, norm_q, target_aspect=target_aspect, used_assets=used_assets)
      for sc, cand in ranked:
        if sc > 0.5 and os.path.isfile(cand.path_or_url):
          if used_assets is not None:
            used_assets.add(cand.path_or_url)
          return cand.path_or_url

  q_hash = hashlib.md5(f"vid:{target_aspect[0]}x{target_aspect[1]}:{norm_q.lower()}".encode("utf-8")).hexdigest()[:16]
  cache_mp4 = os.path.join(IMAGE_CACHE_DIR, f"broll_{q_hash}.mp4")
  if os.path.exists(cache_mp4) and os.path.getsize(cache_mp4) > 4096:
    if not (used_assets and cache_mp4 in used_assets):
      if used_assets is not None:
        used_assets.add(cache_mp4)
      return cache_mp4

  cands = collect_wikimedia_video_candidates(norm_q, target_aspect=target_aspect)
  if license_policy:
    cands = [c for c in cands if is_license_allowed(c.license_name, policy=license_policy)]
  cands.extend(collect_pixabay_video_candidates(norm_q, target_aspect=target_aspect))
  cands.extend(collect_pexels_video_candidates(norm_q, target_aspect=target_aspect))
  if not cands:
    cands.extend(collect_nasa_video_candidates(norm_q, target_aspect=target_aspect))
    cands.extend(collect_archive_video_candidates(norm_q, target_aspect=target_aspect))
  if not cands:
    return None

  ranked = rank_candidates(cands, norm_q, target_aspect=target_aspect, used_assets=used_assets)
  for _, cand in ranked[:3]:
    if download_candidate_video(cand.path_or_url, cache_mp4):
      if store is not None:
        asset_id = f"vid:{q_hash}"
        store.record_asset(asset_id, "video", cache_mp4, norm_q)
        if hasattr(store, "upsert_catalog_item"):
          store.upsert_catalog_item(
              asset_id=asset_id,
              source_provider=cand.source_kind,
              media_kind="video",
              category="broll",
              title=cand.title or norm_q,
              tags=cand.tags or norm_q,
              license_name=cand.license_name,
              author=getattr(cand, "author", ""),
              source_url=getattr(cand, "attribution_url", "") or cand.path_or_url,
              local_path=cache_mp4,
              width=cand.width,
              height=cand.height,
          )
      if used_assets is not None:
        used_assets.add(cache_mp4)
      return cache_mp4
  return None
