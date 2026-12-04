"""Asset Pack Manager & Starter Generator for CC0 LUTs, SFX, Overlays, and Downloadable Packs."""

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
import os
import re
import shutil
import struct
from typing import Any, Dict, List, Optional
import wave
import zipfile

import requests

from PIL import Image, ImageDraw, ImageFilter

from config import BUNDLED_REPO_PACKS_DIR, REPO_DIR, REPO_PACKS_DIR, get_logger

_LOGGER = get_logger("assets.pack_manager")

_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".svg"}
_AUDIO_EXTS = {".wav", ".mp3", ".ogg", ".m4a"}
_MODEL_EXTS = {".obj", ".glb", ".gltf"}


def _safe_extract_zip(
    zip_path: str,
    dest_dir: str,
    include_prefixes: Optional[List[str]] = None,
    strip_top_dir: bool = False,
) -> int:
  """Safely extract a ZIP archive with strict Zip-Slip path traversal protection."""
  dest_root = os.path.abspath(dest_dir)
  os.makedirs(dest_root, exist_ok=True)
  prefixes = [str(p).strip("/").lower() for p in (include_prefixes or []) if str(p).strip("/")]
  extracted = 0

  with zipfile.ZipFile(zip_path, "r") as zf:
    for info in zf.infolist():
      if info.is_dir():
        continue
      raw_name = str(info.filename or "").replace("\\", "/")
      parts = [p for p in raw_name.split("/") if p and p != "."]
      if not parts or any(p == ".." for p in parts) or raw_name.startswith("/"):
        raise ValueError(f"Unsafe zip entry path: {info.filename}")
      if strip_top_dir and len(parts) > 1:
        parts = parts[1:]
      rel_posix = "/".join(parts)
      if prefixes and not any(rel_posix.lower().startswith(pref + "/") or rel_posix.lower() == pref for pref in prefixes):
        continue
      target_path = os.path.abspath(os.path.join(dest_root, *parts))
      if os.path.commonpath([dest_root, target_path]) != dest_root:
        raise ValueError(f"Zip-Slip path traversal rejected: {info.filename}")
      os.makedirs(os.path.dirname(target_path), exist_ok=True)
      with zf.open(info, "r") as src, open(target_path, "wb") as dst:
        shutil.copyfileobj(src, dst)
      extracted += 1
  return extracted


def _write_cube_lut(path: str, title: str, transform_fn, size: int = 17) -> None:
  """Write a valid 3D Adobe .cube LUT file using a pure-Python RGB transform."""
  os.makedirs(os.path.dirname(path), exist_ok=True)
  lines = [f'TITLE "{title}"', f"LUT_3D_SIZE {size}", "DOMAIN_MIN 0.0 0.0 0.0", "DOMAIN_MAX 1.0 1.0 1.0"]
  denom = max(1, size - 1)
  for b_i in range(size):
    b = b_i / denom
    for g_i in range(size):
      g = g_i / denom
      for r_i in range(size):
        r = r_i / denom
        nr, ng, nb = transform_fn(r, g, b)
        lines.append(f"{nr:.6f} {ng:.6f} {nb:.6f}")
  with open(path, "w", encoding="utf-8") as fh:
    fh.write("\n".join(lines) + "\n")


def _lut_teal_orange(r: float, g: float, b: float):
  lum = 0.299 * r + 0.587 * g + 0.114 * b
  # Push shadows gently toward cool teal and highlights toward warm gold
  sh = max(0.0, 1.0 - lum * 1.6)
  hi = max(0.0, (lum - 0.35) * 1.4)
  nr = min(1.0, max(0.0, r * 1.04 - sh * 0.05 + hi * 0.06))
  ng = min(1.0, max(0.0, g * 1.01 + sh * 0.02 + hi * 0.02))
  nb = min(1.0, max(0.0, b * 0.98 + sh * 0.08 - hi * 0.06))
  return nr, ng, nb


def _lut_vibrant_reels(r: float, g: float, b: float):
  # Subtle S-curve contrast + saturation boost
  def _scurve(x: float) -> float:
    return min(1.0, max(0.0, x * x * (3.0 - 2.0 * x) * 0.28 + x * 0.72))
  cr, cg, cb = _scurve(r), _scurve(g), _scurve(b)
  mean = (cr + cg + cb) / 3.0
  sat = 1.16
  return (
      min(1.0, max(0.0, mean + (cr - mean) * sat)),
      min(1.0, max(0.0, mean + (cg - mean) * sat)),
      min(1.0, max(0.0, mean + (cb - mean) * sat)),
  )


def _lut_clean_studio(r: float, g: float, b: float):
  # Crisp neutral lift with subtle cool shadows
  nr = min(1.0, max(0.0, 0.015 + r * 0.985))
  ng = min(1.0, max(0.0, 0.018 + g * 0.982))
  nb = min(1.0, max(0.0, 0.028 + b * 0.972))
  return nr, ng, nb


def _write_wav_samples(path: str, samples: List[float], sample_rate: int = 44100) -> None:
  os.makedirs(os.path.dirname(path), exist_ok=True)
  with wave.open(path, "wb") as wf:
    wf.setnchannels(1)
    wf.setsampwidth(2)
    wf.setframerate(sample_rate)
    pcm = bytearray()
    for s in samples:
      val = max(-1.0, min(1.0, float(s)))
      pcm.extend(struct.pack("<h", int(val * 32767)))
    wf.writeframes(bytes(pcm))


def _generate_starter_sfx(sfx_dir: str, force: bool = False) -> int:
  """Generate crisp, non-clipping procedural SFX WAVs (whoosh, pop, chime, click)."""
  os.makedirs(sfx_dir, exist_ok=True)
  sr = 44100
  written = 0

  # 1. Whoosh (soft filtered noise sweep, 0.36s)
  whoosh_p = os.path.join(sfx_dir, "whoosh.wav")
  if force or not os.path.exists(whoosh_p):
    dur = 0.36
    n = int(sr * dur)
    samples = []
    lp = 0.0
    seed = 12345
    for i in range(n):
      t = i / max(1, n - 1)
      env = math.sin(math.pi * t) ** 1.6
      seed = (seed * 1103515245 + 12345) & 0x7FFFFFFF
      noise = ((seed / 0x7FFFFFFF) * 2.0 - 1.0)
      cutoff = 0.04 + 0.25 * math.sin(math.pi * t)
      lp = lp + cutoff * (noise - lp)
      samples.append(lp * env * 0.45)
    _write_wav_samples(whoosh_p, samples, sr)
    written += 1

  # 2. Pop (clean upward pitch blip for card/bullet reveal, 0.12s)
  pop_p = os.path.join(sfx_dir, "pop.wav")
  if force or not os.path.exists(pop_p):
    dur = 0.12
    n = int(sr * dur)
    samples = []
    phase = 0.0
    for i in range(n):
      t = i / max(1, n - 1)
      freq = 320.0 + 520.0 * (1.0 - (1.0 - t) ** 2)
      phase += 2.0 * math.pi * freq / sr
      env = math.exp(-t * 14.0) * math.sin(min(1.0, t * 8.0) * math.pi * 0.5)
      samples.append(math.sin(phase) * env * 0.38)
    _write_wav_samples(pop_p, samples, sr)
    written += 1

  # 3. Chime (warm harmonic bell for pro_tip/insight, 0.48s)
  chime_p = os.path.join(sfx_dir, "chime.wav")
  if force or not os.path.exists(chime_p):
    dur = 0.48
    n = int(sr * dur)
    samples = []
    for i in range(n):
      t = i / sr
      env = math.exp(-t * 6.5) * min(1.0, t / 0.012)
      sig = (
          0.6 * math.sin(2 * math.pi * 880.0 * t)
          + 0.3 * math.sin(2 * math.pi * 1318.5 * t)
          + 0.15 * math.sin(2 * math.pi * 1760.0 * t)
      )
      samples.append(sig * env * 0.28)
    _write_wav_samples(chime_p, samples, sr)
    written += 1

  # 4. Click (subtle UI tick, 0.05s)
  click_p = os.path.join(sfx_dir, "click.wav")
  if force or not os.path.exists(click_p):
    dur = 0.05
    n = int(sr * dur)
    samples = [
        math.sin(2 * math.pi * 1400.0 * (i / sr)) * math.exp(-(i / n) * 18.0) * 0.25
        for i in range(n)
    ]
    _write_wav_samples(click_p, samples, sr)
    written += 1

  return written


def _generate_hd_backdrop(path: str, kind: str = "space_aurora", w: int = 1920, h: int = 1080) -> str:
  """Generate a crisp 1080p atmospheric backdrop locally when offline or as starter pack."""
  os.makedirs(os.path.dirname(path), exist_ok=True)
  if kind == "cinema_bokeh":
    top, bot, acc = (10, 14, 24), (24, 18, 30), (251, 191, 36)
  elif kind == "storybook_sky":
    top, bot, acc = (20, 24, 62), (46, 36, 98), (167, 139, 250)
  elif kind == "modern_studio":
    top, bot, acc = (11, 18, 36), (19, 34, 66), (56, 189, 248)
  else:  # space_aurora
    top, bot, acc = (6, 10, 24), (10, 28, 44), (52, 211, 153)

  grad = Image.new("RGB", (1, h))
  grad.putdata([
      (
          int(top[0] + (bot[0] - top[0]) * y / max(1, h - 1)),
          int(top[1] + (bot[1] - top[1]) * y / max(1, h - 1)),
          int(top[2] + (bot[2] - top[2]) * y / max(1, h - 1)),
      )
      for y in range(h)
  ])
  resample = getattr(Image, "Resampling", Image).BILINEAR
  base = grad.resize((w, h), resample).convert("RGBA")
  glow = Image.new("RGBA", (w, h), (0, 0, 0, 0))
  gd = ImageDraw.Draw(glow)

  if kind == "space_aurora":
    gd.ellipse([(int(w * 0.10), int(h * 0.15)), (int(w * 0.85), int(h * 0.62))], fill=acc + (85,))
    gd.ellipse([(int(w * 0.30), int(h * 0.25)), (int(w * 0.95), int(h * 0.70))], fill=(56, 189, 248, 65))
    glow = glow.filter(ImageFilter.GaussianBlur(radius=90))
    stars = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    sd = ImageDraw.Draw(stars)
    seed = 2026
    for _ in range(180):
      seed = (seed * 1103515245 + 12345) & 0x7FFFFFFF
      sx = seed % w
      seed = (seed * 1103515245 + 12345) & 0x7FFFFFFF
      sy = seed % int(h * 0.85)
      sr = 1 + (seed % 2)
      sd.ellipse([(sx - sr, sy - sr), (sx + sr, sy + sr)], fill=(248, 250, 252, 185))
    base = Image.alpha_composite(base, stars)
  else:
    for cx, cy, rad, alpha in (
        (int(w * 0.22), int(h * 0.30), 220, 70),
        (int(w * 0.78), int(h * 0.65), 260, 65),
        (int(w * 0.55), int(h * 0.25), 160, 55),
    ):
      gd.ellipse([(cx - rad, cy - rad), (cx + rad, cy + rad)], fill=acc + (alpha,))
    glow = glow.filter(ImageFilter.GaussianBlur(radius=85))

  out = Image.alpha_composite(base, glow).convert("RGB")
  tmp_p = f"{path}.{os.getpid()}.tmp.jpg"
  out.save(tmp_p, format="JPEG", quality=92)
  os.replace(tmp_p, path)
  return path


def ensure_starter_repo_assets(repo_dir: str = REPO_DIR, force: bool = False) -> Dict[str, int]:
  """Ensure starter .cube LUTs and CC0 procedural SFX WAVs exist on disk."""
  luts_dir = os.path.join(repo_dir, "luts")
  os.makedirs(luts_dir, exist_ok=True)
  lut_specs = (
      ("teal_orange.cube", "Teal & Orange Cinema", _lut_teal_orange),
      ("vibrant_reels.cube", "Vibrant Reels Pop", _lut_vibrant_reels),
      ("clean_studio.cube", "Clean Studio Lift", _lut_clean_studio),
  )
  lut_count = 0
  for fname, title, fn in lut_specs:
    p = os.path.join(luts_dir, fname)
    if force or not os.path.exists(p):
      _write_cube_lut(p, title, fn, size=17)
      lut_count += 1

  sfx_count = _generate_starter_sfx(os.path.join(repo_dir, "audio_packs", "sfx"), force=force)
  return {"luts": lut_count, "sfx": sfx_count}


def ensure_hd_backdrops_pack(target_dir: str, force: bool = False) -> int:
  """Generate 4 offline 1920x1080 studio/space/cinema/storybook backdrops."""
  os.makedirs(target_dir, exist_ok=True)
  specs = (
      ("aurora_space_hd.jpg", "space_aurora"),
      ("cinema_bokeh_hd.jpg", "cinema_bokeh"),
      ("modern_studio_hd.jpg", "modern_studio"),
      ("storybook_sky_hd.jpg", "storybook_sky"),
  )
  written = 0
  for fname, kind in specs:
    p = os.path.join(target_dir, fname)
    if force or not os.path.exists(p):
      _generate_hd_backdrop(p, kind=kind)
      written += 1
  return written


class PackManager:
  """Lists and installs free CC0 asset packs declared in assets/repo/manifest.json."""

  def __init__(
      self,
      repo_dir: str = REPO_DIR,
      packs_dir: str = REPO_PACKS_DIR,
      store=None,
  ):
    self.repo_dir = repo_dir
    self.packs_dir = packs_dir
    self.store = store

  def load_manifest(self) -> Dict[str, Any]:
    manifest_p = os.path.join(self.repo_dir, "manifest.json")
    if not os.path.isfile(manifest_p):
      return {"schema_version": 1, "packs": []}
    with open(manifest_p, "r", encoding="utf-8") as fh:
      return json.load(fh)

  def list_packs(self) -> List[Dict[str, Any]]:
    data = self.load_manifest()
    installed_map = {}
    if self.store is not None:
      installed_map = {p["pack_id"]: p for p in self.store.list_repo_packs()}
    packs = []
    for p in data.get("packs", []):
      pid = str(p.get("pack_id") or "")
      kind = str(p.get("kind") or "misc")
      provider = str(p.get("provider") or "").strip().lower()
      entry = dict(p)
      candidate_dirs = [
          os.path.join(self.packs_dir, pid) if pid else "",
          os.path.join(self.packs_dir, kind, pid) if pid else "",
          os.path.join(self.packs_dir, provider, pid) if (pid and provider) else "",
      ]
      if self.packs_dir == REPO_PACKS_DIR and pid:
        candidate_dirs.extend([
            os.path.join(BUNDLED_REPO_PACKS_DIR, pid),
            os.path.join(BUNDLED_REPO_PACKS_DIR, kind, pid),
            os.path.join(BUNDLED_REPO_PACKS_DIR, provider, pid) if provider else "",
        ])
      entry["installed"] = bool(
          pid in installed_map
          or (p.get("bundled") and os.path.isdir(self.repo_dir))
          or any(d and os.path.isdir(d) for d in candidate_dirs)
      )
      packs.append(entry)
    return packs

  def _index_pack_directory(
      self,
      pack_dir: str,
      pack_id: str,
      source_provider: str,
      license_name: str = "CC0 1.0",
  ) -> int:
    """Index extracted images, SFX/audio, and 3D models into asset_catalog."""
    if self.store is None or not os.path.isdir(pack_dir):
      return 0
    batch = []
    for root, _, files in os.walk(pack_dir):
      for fname in sorted(files):
        ext = os.path.splitext(fname)[1].lower()
        if ext in _IMAGE_EXTS:
          media_kind = "image"
        elif ext in _AUDIO_EXTS:
          media_kind = "audio"
        elif ext in _MODEL_EXTS:
          media_kind = "model_3d"
        else:
          continue
        full_p = os.path.abspath(os.path.join(root, fname))
        rel_p = os.path.relpath(full_p, pack_dir).replace("\\", "/")
        w, h = (0, 0)
        if media_kind == "image":
          if ext == ".svg":
            w, h = (512, 512)
          else:
            try:
              with Image.open(full_p) as im:
                w, h = im.size
            except Exception:
              w, h = (0, 0)
        stem = os.path.splitext(fname)[0].replace("_", " ").replace("-", " ")
        tags = f"{pack_id} {os.path.dirname(rel_p).replace('/', ' ')}".strip()
        asset_id = f"{source_provider}:{pack_id}:{rel_p}"
        batch.append((
            asset_id, source_provider, media_kind, pack_id, stem, tags,
            license_name, source_provider, "", full_p, w, h, 0.0,
        ))
    if not batch:
      return 0
    if hasattr(self.store, "upsert_catalog_items_batch"):
      return self.store.upsert_catalog_items_batch(batch)
    for item in batch:
      self.store.upsert_catalog_item(
          asset_id=item[0], source_provider=item[1], media_kind=item[2],
          category=item[3], title=item[4], tags=item[5], license_name=item[6],
          author=item[7], source_url=item[8], local_path=item[9],
          width=item[10], height=item[11], duration_sec=item[12],
      )
    return len(batch)

  def _pack_extract_dir(self, pack_id: str, spec: Dict[str, Any]) -> str:
    provider = str(spec.get("provider") or "").strip().lower()
    kind = str(spec.get("kind") or "misc").strip().lower()
    if provider in ("kenney", "tiddybub", "polyhaven"):
      return os.path.join(self.packs_dir, provider, pack_id)
    if pack_id.startswith("kenney"):
      return os.path.join(self.packs_dir, "kenney", pack_id)
    if pack_id.startswith("tiddybub"):
      return os.path.join(self.packs_dir, "tiddybub", pack_id)
    return os.path.join(self.packs_dir, kind, pack_id)

  def _generate_fallback_pack_dir(self, extract_dir: str, fallback_kind: str) -> int:
    """Create ready-to-use local CC0 fallback pack files inside extract_dir when offline or upstream gated."""
    os.makedirs(extract_dir, exist_ok=True)
    if fallback_kind == "kenney_sfx":
      return _generate_starter_sfx(extract_dir, force=True)
    if fallback_kind == "kenney_particles":
      written = 0
      for idx, (fname, col) in enumerate((
          ("particle_spark_cyan.png", (56, 189, 248)),
          ("particle_glow_gold.png", (251, 191, 36)),
          ("particle_orb_violet.png", (167, 139, 250)),
      ), 1):
        im = Image.new("RGBA", (512, 512), (0, 0, 0, 0))
        dr = ImageDraw.Draw(im)
        for rad, alp in ((220, 45), (150, 90), (80, 165), (32, 230)):
          dr.ellipse([(256 - rad, 256 - rad), (256 + rad, 256 + rad)], fill=col + (alp,))
        im = im.filter(ImageFilter.GaussianBlur(radius=14))
        im.save(os.path.join(extract_dir, fname), format="PNG")
        written += 1
      return written
    if fallback_kind == "kenney_ui":
      written = 0
      for fname, bg, bd in (
          ("panel_dark_blue.png", (15, 23, 42, 230), (56, 189, 248, 255)),
          ("button_emerald.png", (6, 78, 59, 235), (52, 211, 153, 255)),
          ("badge_amber.png", (120, 53, 15, 235), (251, 191, 36, 255)),
      ):
        im = Image.new("RGBA", (512, 256), (0, 0, 0, 0))
        dr = ImageDraw.Draw(im)
        dr.rounded_rectangle([(8, 8), (504, 248)], radius=28, fill=bg, outline=bd, width=5)
        im.save(os.path.join(extract_dir, fname), format="PNG")
        written += 1
      return written
    # starter_sprites fallback
    written = 0
    for fname, body_col, ring_col in (
        ("character_badge_hero.png", (56, 189, 248, 255), (248, 250, 252, 255)),
        ("character_badge_guide.png", (167, 139, 250, 255), (248, 250, 252, 255)),
    ):
      im = Image.new("RGBA", (512, 512), (0, 0, 0, 0))
      dr = ImageDraw.Draw(im)
      dr.ellipse([(48, 48), (464, 464)], fill=body_col, outline=ring_col, width=10)
      dr.ellipse([(176, 148), (336, 308)], fill=ring_col)
      dr.chord([(120, 310), (392, 460)], start=180, end=360, fill=ring_col)
      im.save(os.path.join(extract_dir, fname), format="PNG")
      written += 1
    return written

  def _install_github_subpath(
      self,
      subpath_spec: str,
      extract_dir: str,
      headers: Dict[str, str],
      timeout: float = 12.0,
      max_files: int = 40,
  ) -> int:
    """Download up to max_files image/audio assets directly from a GitHub repo subpath mirror."""
    repo_part, rel_path = subpath_spec.split(":", 1)
    repo, ref = repo_part.split("@", 1) if "@" in repo_part else (repo_part, "main")
    rel_clean = rel_path.strip("/")
    queue = [rel_clean, f"{rel_clean}/PNG", f"{rel_clean}/PNG/Default"]
    visited = set()
    dl_urls: List[tuple] = []
    for path_probe in queue:
      if path_probe in visited or len(dl_urls) >= max_files:
        continue
      visited.add(path_probe)
      api_url = f"https://api.github.com/repos/{repo}/contents/{path_probe}?ref={ref}"
      try:
        with requests.get(api_url, headers=headers, timeout=timeout) as resp:
          if resp.status_code == 403:
            break
          if resp.status_code != 200:
            continue
          entries = resp.json()
          if not isinstance(entries, list):
            continue
          for ent in entries:
            etype = ent.get("type")
            epath = str(ent.get("path") or "")
            ename = str(ent.get("name") or "")
            ext = os.path.splitext(ename)[1].lower()
            if etype == "dir" and epath not in visited and len(visited) < 12:
              queue.append(epath)
            elif etype == "file" and (ext in _IMAGE_EXTS or ext in _AUDIO_EXTS):
              raw_u = ent.get("download_url") or f"https://raw.githubusercontent.com/{repo}/{ref}/{epath}"
              rel_out = os.path.relpath(epath, rel_clean) if epath.startswith(rel_clean + "/") else ename
              dl_urls.append((raw_u, rel_out))
              if len(dl_urls) >= max_files:
                break
      except Exception:
        continue

    if not dl_urls and repo.lower() == "tiddybub/2d-assets":
      try:
        from assets.providers.tiddybub import TiddybubProvider

        tree_nodes = TiddybubProvider(cache_dir=self.packs_dir).load_tree()
        pref = rel_clean + "/"
        for node in tree_nodes:
          if node.get("type") != "blob":
            continue
          epath = str(node.get("path") or "")
          if not epath.startswith(pref):
            continue
          ename = os.path.basename(epath)
          ext = os.path.splitext(ename)[1].lower()
          low_p = epath.lower()
          if (ext in _IMAGE_EXTS or ext in _AUDIO_EXTS) and not any(
              sk in low_p for sk in ("spritesheet", "tilesheet", "_sheet", "atlas", "tilemap")
          ):
            raw_u = f"https://raw.githubusercontent.com/{repo}/{ref}/{epath}"
            dl_urls.append((raw_u, os.path.relpath(epath, rel_clean)))
            if len(dl_urls) >= max_files:
              break
      except Exception:
        pass

    if not dl_urls:
      for fallback_f in ("Preview.png", "Sample.png"):
        raw_u = f"https://raw.githubusercontent.com/{repo}/{ref}/{rel_clean}/{fallback_f}"
        try:
          with requests.get(raw_u, headers=headers, timeout=timeout) as r_probe:
            if r_probe.status_code == 200 and r_probe.content:
              os.makedirs(extract_dir, exist_ok=True)
              with open(os.path.join(extract_dir, fallback_f), "wb") as fh:
                fh.write(r_probe.content)
              dl_urls.append((raw_u, fallback_f))
              # Already written cleanly on disk
        except Exception:
          pass
      if dl_urls:
        return len(dl_urls)
      return 0
    dest_root = os.path.abspath(extract_dir)

    def _download_one(item):
      raw_u, rel_out = item
      dst = os.path.abspath(os.path.join(dest_root, rel_out))
      if os.path.commonpath([dest_root, dst]) != dest_root:
        return 0
      try:
        with requests.get(raw_u, headers=headers, timeout=timeout) as r_f:
          if r_f.status_code == 200 and r_f.content:
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            with open(dst, "wb") as fh:
              fh.write(r_f.content)
            return 1
      except Exception:
        pass
      return 0

    with ThreadPoolExecutor(max_workers=6) as pool:
      return sum(pool.map(_download_one, dl_urls))

  def install_important_local_packs(
      self,
      timeout: float = 12.0,
      include_tiddybub_curated: bool = True,
      force: bool = False,
  ) -> Dict[str, Any]:
    """Pre-seed bundled + curated Kenney & Tiddybub packs into packs_dir for 100% offline use."""
    os.makedirs(self.packs_dir, exist_ok=True)
    results: Dict[str, str] = {}
    core_ids = (
        "starter_studio_bundle",
        "studio_hd_backdrops",
        "kenney_interface_sounds",
        "kenney_ui_pack",
        "kenney_particle_pack",
        "kenney_toon_characters",
    )
    existing = {p["pack_id"]: p for p in self.list_packs()}
    for pid in core_ids:
      spec = existing.get(pid, {})
      expected_dir = self._pack_extract_dir(pid, spec) if not spec.get("bundled") else ""
      if (not force) and expected_dir and os.path.isdir(expected_dir) and any(os.scandir(expected_dir)):
        if self.store is not None:
          prov = str(spec.get("provider") or ("kenney" if pid.startswith("kenney") else "local"))
          self._index_pack_directory(expected_dir, pid, prov, str(spec.get("license") or "CC0 1.0"))
        results[pid] = expected_dir
        continue
      results[pid] = self.install_pack(pid, timeout=timeout)

    if include_tiddybub_curated:
      headers = {"User-Agent": "AIPlaylistStudio/1.0 (https://github.com; free CC0 studio)"}
      curated = (
          ("tiddybub_animal_pack", "Tiddybub/2d-assets@main:characters/animal-pack-remastered"),
          ("tiddybub_light_masks", "Tiddybub/2d-assets@main:effects/light-masks"),
          ("tiddybub_foliage_nature", "Tiddybub/2d-assets@main:nature/foliage-pack"),
          ("tiddybub_alien_scifi", "Tiddybub/2d-assets@main:sci-fi/alien-ufo-pack"),
      )
      for sub_id, sub_spec in curated:
        dst_dir = os.path.join(self.packs_dir, "tiddybub", sub_id)
        if (not force) and os.path.isdir(dst_dir) and any(os.scandir(dst_dir)):
          if self.store is not None:
            self._index_pack_directory(dst_dir, sub_id, "tiddybub", "CC0 1.0")
          results[sub_id] = dst_dir
          continue
        dl_cnt = self._install_github_subpath(sub_spec, dst_dir, headers=headers, timeout=timeout, max_files=30)
        if dl_cnt == 0:
          self._generate_fallback_pack_dir(dst_dir, "starter_sprites")
        if self.store is not None:
          self.store.upsert_repo_pack(sub_id, "characters", "curated-1.0", dst_dir, sha256="local-curated")
          self._index_pack_directory(dst_dir, sub_id, "tiddybub", "CC0 1.0")
        results[sub_id] = dst_dir

      try:
        from assets.providers.tiddybub import TiddybubProvider

        TiddybubProvider(cache_dir=self.packs_dir).load_catalog(force_refresh=force)
      except Exception:
        pass

    return {"packs_dir": self.packs_dir, "installed": results, "count": len(results)}

  def install_pack(self, pack_id: str, timeout: float = 15.0) -> str:
    """Install a bundled or remote CC0 asset pack (including ZIP archives) with mirror & offline fallback."""
    packs = {str(p.get("pack_id")): p for p in self.load_manifest().get("packs", [])}
    if pack_id not in packs:
      raise KeyError(f"Unknown pack_id: {pack_id}")
    spec = packs[pack_id]
    if spec.get("bundled"):
      gen_kind = str(spec.get("generator") or "").strip()
      if gen_kind == "hd_backdrops":
        bg_dir = os.path.join(self.packs_dir, "backgrounds")
        ensure_hd_backdrops_pack(bg_dir)
        if self.store is not None:
          self.store.upsert_repo_pack(pack_id, "backgrounds", str(spec.get("version") or "1.0"), bg_dir)
          self._index_pack_directory(bg_dir, pack_id, "local", str(spec.get("license") or "CC0"))
        return bg_dir
      ensure_starter_repo_assets(self.repo_dir)
      if self.store is not None:
        self.store.upsert_repo_pack(pack_id, str(spec.get("kind") or "starter"), str(spec.get("version") or "1.0"), self.repo_dir)
        self._index_pack_directory(self.repo_dir, pack_id, "local", str(spec.get("license") or "CC0"))
      return self.repo_dir

    last_err: Optional[Exception] = None
    urls = [str(u).strip() for u in ([spec.get("url")] + list(spec.get("mirrors") or [])) if str(u or "").strip()]
    kenney_page = str(spec.get("kenney_page") or "").strip()
    if not urls and kenney_page:
      from assets.providers.kenney import resolve_kenney_zip_url

      resolved_zip = resolve_kenney_zip_url(kenney_page, timeout=timeout)
      if resolved_zip:
        urls.append(resolved_zip)
      else:
        last_err = RuntimeError(f"Could not resolve a direct .zip download link from Kenney page: {kenney_page}")

    kind = str(spec.get("kind") or "misc")
    provider = str(spec.get("provider") or "").strip().lower() or (
        "kenney" if pack_id.startswith("kenney") else ("tiddybub" if pack_id.startswith("tiddybub") else "local")
    )
    lic = str(spec.get("license") or "CC0 1.0")
    archive_type = str(spec.get("archive_type") or "").strip().lower()
    target_dir = os.path.join(self.packs_dir, kind)
    headers = {"User-Agent": "AIPlaylistStudio/1.0 (https://github.com; free educational renderer)"}

    for url in urls:
      os.makedirs(target_dir, exist_ok=True)
      is_zip = archive_type == "zip" or url.lower().split("?", 1)[0].endswith(".zip")
      fname = os.path.basename(url.split("?", 1)[0]) or (f"{pack_id}.zip" if is_zip else f"{pack_id}.bin")
      out_path = os.path.join(target_dir, fname)
      try:
        h = hashlib.sha256()
        with requests.get(url, headers=headers, timeout=timeout, stream=True) as resp:
          resp.raise_for_status()
          tmp_p = f"{out_path}.{os.getpid()}.tmp"
          with open(tmp_p, "wb") as fh:
            for chunk in resp.iter_content(chunk_size=65536):
              if chunk:
                fh.write(chunk)
                h.update(chunk)
          expected_sha = str(spec.get("sha256") or "").strip().lower()
          actual_sha = h.hexdigest().lower()
          if expected_sha and actual_sha != expected_sha:
            os.remove(tmp_p)
            raise ValueError(f"SHA-256 mismatch for {pack_id}: expected {expected_sha}, got {actual_sha}")
          os.replace(tmp_p, out_path)

        if is_zip:
          extract_dir = self._pack_extract_dir(pack_id, spec)
          _safe_extract_zip(
              out_path,
              extract_dir,
              include_prefixes=spec.get("include_prefixes"),
              strip_top_dir=bool(spec.get("strip_top_dir", False)),
          )
          try:
            os.remove(out_path)
          except OSError:
            pass
          if self.store is not None:
            self.store.upsert_repo_pack(pack_id, kind, str(spec.get("version") or "1.0"), extract_dir, sha256=actual_sha)
            self._index_pack_directory(extract_dir, pack_id, provider, lic)
          _LOGGER.info("Extracted repo ZIP pack %s -> %s", pack_id, extract_dir)
          return extract_dir

        if self.store is not None:
          self.store.upsert_repo_pack(pack_id, kind, str(spec.get("version") or "1.0"), out_path, sha256=actual_sha)
        _LOGGER.info("Installed repo pack %s -> %s", pack_id, out_path)
        return out_path
      except Exception as err:
        last_err = err
        _LOGGER.warning("Pack %s download attempt failed (%s): %s", pack_id, url, err)

    gh_sub = str(spec.get("github_subpath") or "").strip()
    if gh_sub:
      extract_dir = self._pack_extract_dir(pack_id, spec)
      dl_cnt = self._install_github_subpath(gh_sub, extract_dir, headers=headers, timeout=timeout)
      if dl_cnt > 0:
        if self.store is not None:
          self.store.upsert_repo_pack(pack_id, kind, str(spec.get("version") or "1.0"), extract_dir, sha256="github-mirror")
          self._index_pack_directory(extract_dir, pack_id, provider, lic)
        _LOGGER.info("Installed %d mirror assets for %s -> %s", dl_cnt, pack_id, extract_dir)
        return extract_dir

    fallback_kind = str(spec.get("offline_fallback") or "").strip()
    if fallback_kind in ("kenney_sfx", "kenney_particles", "kenney_ui", "starter_sprites"):
      extract_dir = self._pack_extract_dir(pack_id, spec)
      self._generate_fallback_pack_dir(extract_dir, fallback_kind)
      if self.store is not None:
        self.store.upsert_repo_pack(pack_id, kind, str(spec.get("version") or "1.0"), extract_dir, sha256="offline-generated")
        self._index_pack_directory(extract_dir, pack_id, provider, lic)
      _LOGGER.info("Generated offline fallback pack for %s -> %s", pack_id, extract_dir)
      return extract_dir

    if fallback_kind:
      os.makedirs(target_dir, exist_ok=True)
      fb_path = os.path.join(target_dir, f"{pack_id}_offline.jpg")
      _generate_hd_backdrop(fb_path, kind=fallback_kind)
      if self.store is not None:
        self.store.upsert_repo_pack(pack_id, kind, str(spec.get("version") or "1.0"), fb_path, sha256="offline-generated")
      _LOGGER.info("Generated offline fallback for %s -> %s", pack_id, fb_path)
      return fb_path

    raise RuntimeError(
        f"Network/DNS unavailable for '{pack_id}' and no offline fallback defined: {last_err}"
    ) from last_err

  def import_local_zip_or_dir(
      self,
      source_path: str,
      pack_id: str,
      kind: str = "custom",
      license_name: str = "CC0 1.0",
      provider: str = "local",
      strip_top_dir: bool = False,
  ) -> Dict[str, Any]:
    """Import a local ZIP archive or directory into REPO_PACKS_DIR and index its contents."""
    src = os.path.abspath(str(source_path or ""))
    if not os.path.exists(src):
      raise FileNotFoundError(f"Local pack source not found: {source_path}")
    safe_id = re.sub(r"[^a-zA-Z0-9_-]+", "_", str(pack_id or "custom_pack")).strip("_") or "custom_pack"
    safe_kind = re.sub(r"[^a-zA-Z0-9_-]+", "_", str(kind or "custom")).strip("_") or "custom"
    prov = str(provider or safe_kind).strip().lower()
    if prov in ("kenney", "tiddybub", "polyhaven"):
      dest_dir = os.path.join(self.packs_dir, prov, safe_id)
    else:
      dest_dir = os.path.join(self.packs_dir, safe_kind, safe_id)
    os.makedirs(dest_dir, exist_ok=True)

    if os.path.isfile(src) and src.lower().endswith(".zip"):
      _safe_extract_zip(src, dest_dir, strip_top_dir=strip_top_dir)
    elif os.path.isdir(src):
      shutil.copytree(src, dest_dir, dirs_exist_ok=True)
    else:
      raise ValueError(f"Unsupported local pack source (must be .zip or directory): {source_path}")

    indexed = self._index_pack_directory(dest_dir, safe_id, prov, license_name=license_name)
    if self.store is not None:
      self.store.upsert_repo_pack(safe_id, safe_kind, "local-1.0", dest_dir, sha256="local-import")
    return {"pack_id": safe_id, "path": dest_dir, "indexed_count": indexed}
