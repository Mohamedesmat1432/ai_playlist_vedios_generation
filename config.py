"""Shared workspace paths, safe directory resolution, and logging setup."""

import json as _json
import logging
import os
import tempfile

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def load_local_env(base_dir: str = BASE_DIR) -> None:
  """Load gitignored .env defaults into os.environ without overwriting existing env vars."""
  env_path = os.path.join(base_dir, ".env")
  if not os.path.isfile(env_path):
    return
  try:
    with open(env_path, "r", encoding="utf-8") as fh:
      for raw_line in fh:
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
          continue
        if line.startswith("export "):
          line = line[len("export "):].strip()
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in ('"', "'"):
          val = val[1:-1]
        if key and not os.environ.get(key, "").strip():
          os.environ[key] = val
  except OSError:
    pass


load_local_env()

ASSETS_DIR = os.path.join(BASE_DIR, "assets")
REPO_DIR = os.path.join(ASSETS_DIR, "repo")
BUNDLED_REPO_PACKS_DIR = os.path.join(REPO_DIR, "local_packs")
FONTS_DIR = "/app/fonts" if os.path.exists("/app/fonts") else os.path.join(BASE_DIR, "fonts")

_ENV_OUTPUT_DIR = os.environ.get("COURSE_OUTPUT_DIR", "").strip()
_PREFERRED_OUTPUT_DIR = _ENV_OUTPUT_DIR or (
    "/app/output_courses"
    if os.path.exists("/app/output_courses")
    else os.path.join(BASE_DIR, "output_courses")
)

FONT_BOLD_OVERRIDE = os.environ.get("COURSE_FONT_BOLD", "").strip() or None
FONT_REG_OVERRIDE = os.environ.get("COURSE_FONT_REGULAR", "").strip() or None


class _JsonLogFormatter(logging.Formatter):
  def format(self, record: logging.LogRecord) -> str:
    payload = {
        "ts": self.formatTime(record, "%Y-%m-%dT%H:%M:%S"),
        "level": record.levelname,
        "logger": record.name,
        "msg": record.getMessage(),
    }
    if record.exc_info:
      payload["exc"] = self.formatException(record.exc_info)
    return _json.dumps(payload, ensure_ascii=False)


def configure_logging() -> logging.Logger:
  """Configure package logging honoring LOG_LEVEL and LOG_FORMAT (text|json)."""
  level_name = os.environ.get("LOG_LEVEL", "INFO").strip().upper()
  level = getattr(logging, level_name, logging.INFO)
  pkg_logger = logging.getLogger("course_studio")
  pkg_logger.setLevel(level)
  if not pkg_logger.handlers:
    handler = logging.StreamHandler()
    if os.environ.get("LOG_FORMAT", "text").strip().lower() == "json":
      handler.setFormatter(_JsonLogFormatter())
    else:
      handler.setFormatter(
          logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
      )
    pkg_logger.addHandler(handler)
  return pkg_logger


def get_logger(name: str) -> logging.Logger:
  """Return a child logger under the configured course_studio namespace."""
  configure_logging()
  return logging.getLogger(f"course_studio.{name}")


def ensure_writable_dir(preferred_path, fallback_name):
  """Create directory at preferred_path, falling back cleanly to system temp if unwritable."""
  try:
    os.makedirs(preferred_path, exist_ok=True)
    probe = os.path.join(preferred_path, f".write_probe_{os.getpid()}")
    with open(probe, "w", encoding="utf-8") as fh:
      fh.write("ok")
    os.remove(probe)
    return preferred_path
  except (PermissionError, OSError):
    fb = os.path.join(tempfile.gettempdir(), fallback_name)
    os.makedirs(fb, exist_ok=True)
    return fb


os.makedirs(FONTS_DIR, exist_ok=True)
OUTPUT_BASE_DIR = ensure_writable_dir(_PREFERRED_OUTPUT_DIR, "ai_playlist_output")
IMAGE_CACHE_DIR = ensure_writable_dir(
    os.path.join(OUTPUT_BASE_DIR, "_image_cache"), "ai_playlist_image_cache"
)
TTS_CACHE_DIR = ensure_writable_dir(
    os.path.join(OUTPUT_BASE_DIR, "_tts_cache"), "ai_playlist_tts_cache"
)
MANIM_CACHE_DIR = ensure_writable_dir(
    os.path.join(OUTPUT_BASE_DIR, "_manim_cache"), "ai_playlist_manim_cache"
)
SEGMENT_CACHE_DIR = ensure_writable_dir(
    os.path.join(OUTPUT_BASE_DIR, "_segment_cache"), "ai_playlist_segment_cache"
)
_PREFERRED_REPO_PACKS = os.environ.get("COURSE_REPO_PACKS_DIR", "").strip() or os.path.join(OUTPUT_BASE_DIR, "_repo_packs")
REPO_PACKS_DIR = ensure_writable_dir(_PREFERRED_REPO_PACKS, "ai_playlist_repo_packs")
MAX_CACHE_MB = max(64, int(os.environ.get("COURSE_MAX_CACHE_MB", "1024")))
DB_PATH = os.path.join(OUTPUT_BASE_DIR, "studio.db")

configure_logging()
