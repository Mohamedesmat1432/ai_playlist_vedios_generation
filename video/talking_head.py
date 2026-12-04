"""Pluggable Free Talking-Head Adapter (LivePortrait / SadTalker / MuseTalk / Colab Worker)."""

import hashlib
import os
import shlex
import shutil
import subprocess
from typing import Optional

import requests

from config import SEGMENT_CACHE_DIR, get_logger

_LOGGER = get_logger("video.talking_head")


def is_talking_head_configured() -> bool:
  """Return True if either a local talking-head backend or remote worker URL is configured."""
  return bool(
      os.environ.get("TALKING_HEAD_WORKER_URL", "").strip()
      or os.environ.get("TALKING_HEAD_LOCAL_CMD", "").strip()
  )


def synthesize_talking_head_clip(
    portrait_path: str,
    audio_path: str,
    out_mp4: Optional[str] = None,
    timeout: float = 60.0,
) -> Optional[str]:
  """Generate a cached lip-synced realistic talking-head MP4 if a free backend is configured.

  Supports:
    1) TALKING_HEAD_WORKER_URL: Free Colab/Kaggle/HuggingFace Space HTTP endpoint
       accepting multipart files ('image', 'audio') and returning MP4 bytes.
    2) TALKING_HEAD_LOCAL_CMD: Local CLI template with {image}, {audio}, {output} placeholders
       (e.g., LivePortrait / SadTalker / MuseTalk local script).
  Returns None cleanly if unconfigured or unavailable so callers fall back to Puppet/Rig.
  """
  if not (portrait_path and audio_path and os.path.isfile(portrait_path) and os.path.isfile(audio_path)):
    return None

  worker_url = os.environ.get("TALKING_HEAD_WORKER_URL", "").strip()
  local_cmd = os.environ.get("TALKING_HEAD_LOCAL_CMD", "").strip()
  if not worker_url and not local_cmd:
    return None

  with open(portrait_path, "rb") as pf:
    p_hash = hashlib.sha256(pf.read()).hexdigest()[:12]
  with open(audio_path, "rb") as af:
    a_hash = hashlib.sha256(af.read()).hexdigest()[:12]

  cached_mp4 = out_mp4 or os.path.join(SEGMENT_CACHE_DIR, f"th_{p_hash}_{a_hash}.mp4")
  if os.path.isfile(cached_mp4) and os.path.getsize(cached_mp4) > 2000:
    return cached_mp4

  if worker_url:
    try:
      with open(portrait_path, "rb") as img_fh, open(audio_path, "rb") as aud_fh:
        resp = requests.post(
            worker_url,
            files={"image": img_fh, "audio": aud_fh},
            timeout=timeout,
        )
      if resp.status_code == 200 and len(resp.content) > 2000:
        os.makedirs(os.path.dirname(os.path.abspath(cached_mp4)), exist_ok=True)
        tmp_p = f"{cached_mp4}.{os.getpid()}.tmp.mp4"
        with open(tmp_p, "wb") as out_fh:
          out_fh.write(resp.content)
        os.replace(tmp_p, cached_mp4)
        return cached_mp4
    except Exception as err:
      _LOGGER.warning("Remote talking-head worker unavailable: %s", err)

  if local_cmd:
    try:
      os.makedirs(os.path.dirname(os.path.abspath(cached_mp4)), exist_ok=True)
      raw_tokens = shlex.split(local_cmd)
      if not raw_tokens:
        return None
      cmd_args = [
          tok.replace("{image}", portrait_path)
          .replace("{audio}", audio_path)
          .replace("{output}", cached_mp4)
          for tok in raw_tokens
      ]
      subprocess.run(
          cmd_args,
          shell=False,
          check=True,
          timeout=timeout,
          stdout=subprocess.DEVNULL,
          stderr=subprocess.PIPE,
      )
      if os.path.isfile(cached_mp4) and os.path.getsize(cached_mp4) > 2000:
        return cached_mp4
    except Exception as err:
      _LOGGER.warning("Local talking-head command failed: %s", err)

  return None
