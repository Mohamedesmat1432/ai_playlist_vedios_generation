"""Media probing, validation, and safe upload storage for videos, images, and audio."""

from dataclasses import dataclass
import hashlib
import json
import os
import re
import subprocess
from typing import Optional

from PIL import Image

SUPPORTED_VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".webm", ".avi"}
SUPPORTED_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
SUPPORTED_AUDIO_EXTS = {".mp3", ".wav", ".m4a", ".ogg", ".aac"}
MAX_UPLOAD_MEDIA_BYTES = 250 * 1024 * 1024


@dataclass(frozen=True)
class MediaMetadata:
  """Validated metadata for an uploaded or local media clip."""

  path: str
  media_type: str  # "video" | "image" | "audio"
  width: int = 0
  height: int = 0
  duration_sec: float = 0.0
  has_audio: bool = False
  fps: float = 0.0
  codec: str = ""
  file_size_bytes: int = 0


def _parse_fps(rate_str: str) -> float:
  if not rate_str or rate_str == "0/0":
    return 0.0
  if "/" in rate_str:
    num, den = rate_str.split("/", 1)
    try:
      d = float(den)
      return round(float(num) / d, 3) if d > 0 else 0.0
    except ValueError:
      return 0.0
  try:
    return round(float(rate_str), 3)
  except ValueError:
    return 0.0


def classify_media_extension(path: str) -> str:
  ext = os.path.splitext(path)[1].lower()
  if ext in SUPPORTED_VIDEO_EXTS:
    return "video"
  if ext in SUPPORTED_IMAGE_EXTS:
    return "image"
  if ext in SUPPORTED_AUDIO_EXTS:
    return "audio"
  raise ValueError(f"Unsupported media file extension: {ext or '(none)'}")


def probe_media_file(path: str) -> MediaMetadata:
  """Validate and inspect video/image/audio metadata via ffprobe and Pillow."""
  if not path or not os.path.isfile(path):
    raise FileNotFoundError(f"Media file not found: {path}")
  size = os.path.getsize(path)
  if size <= 0:
    raise ValueError(f"Media file is empty: {path}")
  if size > MAX_UPLOAD_MEDIA_BYTES:
    raise ValueError(f"Media file exceeds max allowed size ({MAX_UPLOAD_MEDIA_BYTES} bytes): {path}")

  media_type = classify_media_extension(path)
  if media_type == "image":
    with Image.open(path) as im:
      w, h = im.size
      fmt = (im.format or "").lower()
    if w < 32 or h < 32:
      raise ValueError(f"Image dimensions too small ({w}x{h}): {path}")
    return MediaMetadata(
        path=os.path.abspath(path),
        media_type="image",
        width=w,
        height=h,
        codec=fmt,
        file_size_bytes=size,
    )

  proc = subprocess.run(
      [
          "ffprobe", "-v", "error",
          "-show_entries", "format=duration:stream=codec_type,codec_name,width,height,r_frame_rate",
          "-of", "json",
          path,
      ],
      stdout=subprocess.PIPE,
      stderr=subprocess.PIPE,
      text=True,
  )
  if proc.returncode != 0:
    raise ValueError(f"ffprobe failed for {path}: {(proc.stderr or '').strip()}")
  info = json.loads(proc.stdout or "{}")
  fmt_info = info.get("format") or {}
  streams = info.get("streams") or []

  try:
    duration = max(0.0, float(fmt_info.get("duration") or 0.0))
  except (TypeError, ValueError):
    duration = 0.0

  v_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
  a_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)

  if media_type == "video" and v_stream is None:
    raise ValueError(f"Video file has no valid video stream: {path}")
  if media_type == "audio" and a_stream is None:
    raise ValueError(f"Audio file has no valid audio stream: {path}")

  w = int(v_stream.get("width") or 0) if v_stream else 0
  h = int(v_stream.get("height") or 0) if v_stream else 0
  fps = _parse_fps(str(v_stream.get("r_frame_rate") or "")) if v_stream else 0.0
  codec = str((v_stream or a_stream or {}).get("codec_name") or "")

  return MediaMetadata(
      path=os.path.abspath(path),
      media_type=media_type,
      width=w,
      height=h,
      duration_sec=duration,
      has_audio=a_stream is not None,
      fps=fps,
      codec=codec,
      file_size_bytes=size,
  )


def save_uploaded_media(
    file_bytes: bytes,
    filename: str,
    dest_dir: str,
    max_bytes: int = MAX_UPLOAD_MEDIA_BYTES,
) -> MediaMetadata:
  """Safely persist uploaded media bytes under dest_dir and validate via probe_media_file."""
  if not file_bytes:
    raise ValueError("Uploaded media payload is empty.")
  if len(file_bytes) > max_bytes:
    raise ValueError(f"Uploaded media exceeds max allowed size ({max_bytes} bytes).")
  ext = os.path.splitext(filename or "")[1].lower()
  classify_media_extension(f"dummy{ext}")

  os.makedirs(dest_dir, exist_ok=True)
  stem = os.path.splitext(os.path.basename(filename or "clip"))[0]
  safe_stem = re.sub(r"[^a-zA-Z0-9_\u0600-\u06FF-]", "_", stem)[:32].strip("_") or "media"
  digest = hashlib.sha256(file_bytes).hexdigest()[:10]
  out_path = os.path.join(dest_dir, f"{safe_stem}_{digest}{ext}")
  if not os.path.exists(out_path):
    tmp_path = f"{out_path}.{os.getpid()}.tmp"
    with open(tmp_path, "wb") as fh:
      fh.write(file_bytes)
    os.replace(tmp_path, out_path)
  try:
    return probe_media_file(out_path)
  except Exception:
    if os.path.exists(out_path):
      os.remove(out_path)
    raise
