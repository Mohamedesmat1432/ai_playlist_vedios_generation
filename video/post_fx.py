"""Fast vectorized Post-FX: 3D .cube LUT grading, Vignette, Film Grain, and Screen/Add Overlays."""

from functools import lru_cache
import os
from typing import Optional

from config import get_logger

_LOGGER = get_logger("video.post_fx")

try:
  import cv2
  import numpy as np
  HAS_CV2_FX = True
except ImportError:
  HAS_CV2_FX = False
  cv2 = None  # type: ignore
  np = None  # type: ignore


def parse_cube_lut_entries(cube_path: str):
  """Parse a 3D Adobe .cube LUT file into (size, list_of_rgb_tuples) with zero external deps."""
  if not (cube_path and os.path.isfile(cube_path)):
    return 0, []
  size = 0
  entries = []
  with open(cube_path, "r", encoding="utf-8", errors="ignore") as fh:
    for raw in fh:
      line = raw.strip()
      if not line or line.startswith("#") or line.startswith(("TITLE", "DOMAIN_")):
        continue
      if line.startswith("LUT_3D_SIZE"):
        size = int(line.split()[-1])
        continue
      parts = line.split()
      if len(parts) == 3:
        entries.append((float(parts[0]), float(parts[1]), float(parts[2])))
  if size <= 1 or len(entries) != size ** 3:
    return 0, []
  return size, entries


@lru_cache(maxsize=8)
def _get_lut_index_table(size: int):
  """Precompute 256-entry uint8 -> LUT lattice index table (avoids per-frame float math)."""
  return np.clip(np.rint(np.arange(256, dtype=np.float32) * ((size - 1) / 255.0)), 0, size - 1).astype(np.intp)


@lru_cache(maxsize=16)
def load_cube_lut(cube_path: str):
  """Parse an Adobe .cube 3D LUT file into a cached (N, N, N, 3) uint8 BGR array."""
  if not HAS_CV2_FX:
    return None
  try:
    size, entries = parse_cube_lut_entries(cube_path)
    if size <= 1 or not entries:
      return None
    # .cube iterates R fastest, then G, then B -> reshape (B, G, R, 3) and convert RGB -> BGR
    arr_rgb = np.array(entries, dtype=np.float32).reshape((size, size, size, 3))
    arr_bgr = arr_rgb[:, :, :, [2, 1, 0]]
    return np.clip(arr_bgr * 255.0, 0.0, 255.0).astype(np.uint8)
  except Exception as err:
    _LOGGER.warning("Failed to parse .cube LUT %s: %s", cube_path, err)
    return None


def apply_3d_lut_bgr(frame_bgr, lut_bgr, intensity: float = 0.85):
  """Apply a 3D LUT in BGR space via O(1) lookup table without full-frame float32 allocations."""
  if not HAS_CV2_FX or lut_bgr is None or intensity <= 0.01:
    return frame_bgr
  size = lut_bgr.shape[0]
  idx_tbl = _get_lut_index_table(size)
  b_idx = idx_tbl[frame_bgr[:, :, 0]]
  g_idx = idx_tbl[frame_bgr[:, :, 1]]
  r_idx = idx_tbl[frame_bgr[:, :, 2]]
  mapped = lut_bgr[b_idx, g_idx, r_idx]
  if mapped.dtype != np.uint8:
    mapped_u8 = np.clip(mapped, 0, 255).astype(np.uint8)
  else:
    mapped_u8 = mapped
  if intensity >= 0.99:
    return mapped_u8
  return cv2.addWeighted(frame_bgr, 1.0 - float(intensity), mapped_u8, float(intensity), 0.0)


@lru_cache(maxsize=12)
def _build_vignette_q256(w: int, h: int, strength_q: int):
  """Cached radial vignette fixed-point multiplier [0..256] in uint16."""
  strength = max(0.0, min(0.85, strength_q / 100.0))
  yy, xx = np.ogrid[:h, :w]
  nx = (xx - (w * 0.5)) / max(1.0, w * 0.5)
  ny = (yy - (h * 0.5)) / max(1.0, h * 0.5)
  r2 = np.clip(nx * nx + ny * ny, 0.0, 2.0)
  mask = np.clip(1.0 - strength * 0.55 * r2, 1.0 - strength, 1.0)
  return np.clip(np.rint(mask * 256.0), 0, 256).astype(np.uint16)[:, :, None]


def apply_vignette_bgr(frame_bgr, strength: float = 0.22):
  if not HAS_CV2_FX or strength <= 0.01:
    return frame_bgr
  h, w = frame_bgr.shape[:2]
  sq = int(round(max(0.0, min(0.85, strength)) * 100))
  mask_q = _build_vignette_q256(w, h, sq)
  out = (frame_bgr.astype(np.uint16) * mask_q) >> 8
  return out.astype(np.uint8)


@lru_cache(maxsize=8)
def _build_grain_bank(w: int, h: int, bank_size: int = 8):
  rng = np.random.default_rng(42)
  # Generate small half-res tile and upscale once per bank slot for cinematic organic grain
  tw, th = max(64, w // 2), max(64, h // 2)
  bank = []
  for _ in range(bank_size):
    g = rng.normal(0.0, 1.0, size=(th, tw, 1)).astype(np.float32)
    g_full = cv2.resize(g, (w, h), interpolation=cv2.INTER_LINEAR)
    if g_full.ndim == 2:
      g_full = g_full[:, :, None]
    bank.append(g_full)
  return bank


def apply_film_grain_bgr(frame_bgr, strength: float = 0.03, frame_idx: int = 0):
  if not HAS_CV2_FX or strength <= 0.005:
    return frame_bgr
  h, w = frame_bgr.shape[:2]
  bank = _build_grain_bank(w, h)
  noise_i16 = np.rint(bank[frame_idx % len(bank)] * (strength * 255.0)).astype(np.int16)
  out = np.clip(frame_bgr.astype(np.int16) + noise_i16, 0, 255)
  return out.astype(np.uint8)


def blend_overlay_bgr(base_bgr, overlay_bgr, mode: str = "screen", opacity: float = 0.35):
  """Blend an overlay frame (light leak, particles) onto base_bgr in BGR space."""
  if not HAS_CV2_FX or overlay_bgr is None or opacity <= 0.01:
    return base_bgr
  op = max(0.0, min(1.0, float(opacity)))
  if mode == "add":
    return cv2.addWeighted(base_bgr, 1.0, overlay_bgr, op, 0.0)
  # Screen blend: 1 - (1 - a) * (1 - b)
  a = base_bgr.astype(np.float32) / 255.0
  b = overlay_bgr.astype(np.float32) / 255.0
  scr = 1.0 - (1.0 - a) * (1.0 - b)
  out = a * (1.0 - op) + scr * op
  return np.clip(out * 255.0, 0, 255).astype(np.uint8)


def apply_post_fx_pipeline(
    frame_bgr,
    lut_bgr=None,
    lut_intensity: float = 0.85,
    vignette_strength: float = 0.22,
    grain_strength: float = 0.0,
    frame_idx: int = 0,
    overlay_bgr=None,
    overlay_opacity: float = 0.3,
):
  """Apply configured Post-FX stack to a single BGR frame."""
  out = frame_bgr
  if lut_bgr is not None:
    out = apply_3d_lut_bgr(out, lut_bgr, intensity=lut_intensity)
  if overlay_bgr is not None:
    out = blend_overlay_bgr(out, overlay_bgr, mode="screen", opacity=overlay_opacity)
  if vignette_strength > 0.01:
    out = apply_vignette_bgr(out, strength=vignette_strength)
  if grain_strength > 0.005:
    out = apply_film_grain_bgr(out, strength=grain_strength, frame_idx=frame_idx)
  return out
