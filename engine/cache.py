"""Incremental segment-level caching and bounded LRU disk cache pruning."""

import hashlib
import json
import os
import random
import shutil
from typing import Any, Dict, List, Optional, Tuple

from config import (
    IMAGE_CACHE_DIR,
    MANIM_CACHE_DIR,
    MAX_CACHE_MB,
    SEGMENT_CACHE_DIR,
    TTS_CACHE_DIR,
    get_logger,
)

_LOGGER = get_logger("engine.cache")


def _file_sig(path: Optional[str]) -> str:
  if not path or not os.path.exists(path):
    return ""
  try:
    st = os.stat(path)
    return f"{os.path.basename(path)}:{st.st_size}:{int(st.st_mtime)}"
  except OSError:
    return ""


def compute_segment_fingerprint(
    slide: Dict[str, Any],
    tts_cfg: Dict[str, Any],
    render_cfg: Dict[str, Any],
    illus_path: Optional[str] = None,
) -> str:
  """Compute deterministic SHA-256 fingerprint for a single slide or video-clip segment."""
  media_src = slide.get("media_source")
  media_sig = ""
  if isinstance(media_src, dict) and media_src.get("source_path"):
    media_sig = _file_sig(media_src["source_path"])

  payload = {
      "slide_title": slide.get("slide_title", ""),
      "bullet_points": slide.get("bullet_points", []),
      "pro_tip": slide.get("pro_tip", ""),
      "narration": slide.get("narration", ""),
      "layout": slide.get("layout", "cards"),
      "character": slide.get("character", "auto"),
      "mood": slide.get("mood", "explaining"),
      "camera_motion": slide.get("camera_motion", "auto"),
      "shot_type": slide.get("shot_type", "auto"),
      "post_fx": slide.get("post_fx", []),
      "sfx_cues": slide.get("sfx_cues", []),
      "broll_query": slide.get("broll_query", ""),
      "diagram": slide.get("diagram"),
      "background_theme": slide.get("background_theme", "auto"),
      "media_source": media_src,
      "media_file_sig": media_sig,
      "illus_sig": _file_sig(illus_path),
      "tts": tts_cfg,
      "render": render_cfg,
  }
  encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
  return hashlib.sha256(encoded).hexdigest()[:24]


def get_cached_segment(fingerprint: str, store=None, cache_dir: Optional[str] = None) -> Optional[str]:
  """Return path to a valid cached segment MKV if present on disk."""
  if not fingerprint:
    return None
  resolved_dir = cache_dir or SEGMENT_CACHE_DIR
  if store is not None:
    row = store.get_segment_cache(fingerprint)
    if row and row.get("file_path") and os.path.exists(row["file_path"]) and os.path.getsize(row["file_path"]) > 1000:
      return row["file_path"]
  candidate = os.path.join(resolved_dir, f"seg_{fingerprint}.mkv")
  if os.path.exists(candidate) and os.path.getsize(candidate) > 1000:
    return candidate
  return None


def store_cached_segment(
    fingerprint: str,
    project_key: str,
    episode_num: int,
    seg_mkv: str,
    duration_sec: float,
    store=None,
    cache_dir: Optional[str] = None,
) -> Optional[str]:
  """Atomically persist a rendered segment MKV into the segment cache."""
  if not fingerprint or not seg_mkv or not os.path.exists(seg_mkv):
    return None
  resolved_dir = cache_dir or SEGMENT_CACHE_DIR
  os.makedirs(resolved_dir, exist_ok=True)
  dst = os.path.join(resolved_dir, f"seg_{fingerprint}.mkv")
  tmp = f"{dst}.{os.getpid()}_{random.randint(1000, 9999)}.tmp"
  try:
    shutil.copy2(seg_mkv, tmp)
    os.replace(tmp, dst)
    if store is not None:
      store.record_segment_cache(fingerprint, project_key, episode_num, dst, duration_sec)
    return dst
  except OSError as err:
    _LOGGER.warning("Could not store segment cache %s: %s", fingerprint, err)
    if os.path.exists(tmp):
      os.remove(tmp)
    return None


def prune_disk_caches(
    store=None,
    max_cache_mb: int = MAX_CACHE_MB,
    cache_dirs: Optional[List[str]] = None,
) -> int:
  """Evict oldest cached files across cache dirs when total size exceeds max_cache_mb."""
  max_bytes = max(1, int(max_cache_mb)) * 1024 * 1024
  dirs = cache_dirs or [IMAGE_CACHE_DIR, TTS_CACHE_DIR, SEGMENT_CACHE_DIR, MANIM_CACHE_DIR]

  entries: List[Tuple[float, int, str]] = []
  total_bytes = 0
  for d in dirs:
    if not d or not os.path.isdir(d):
      continue
    for fname in os.listdir(d):
      fp = os.path.join(d, fname)
      if not os.path.isfile(fp):
        continue
      try:
        st = os.stat(fp)
        entries.append((st.st_atime or st.st_mtime, st.st_size, fp))
        total_bytes += st.st_size
      except OSError:
        continue

  if total_bytes <= max_bytes:
    return 0

  entries.sort(key=lambda item: item[0])  # oldest first
  freed = 0
  for _, sz, fp in entries:
    if total_bytes - freed <= max_bytes:
      break
    try:
      os.remove(fp)
      freed += sz
    except OSError:
      continue

  if store is not None and freed > 0:
    for row in store.list_assets_oldest_first():
      if row.get("file_path") and not os.path.exists(row["file_path"]):
        store.delete_asset_record(row["cache_key"])

  if freed > 0:
    _LOGGER.info("Pruned %.2f MB from disk caches.", freed / (1024 * 1024))
  return freed
