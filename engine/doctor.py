"""Runtime environment & dependency self-diagnostic utility (--doctor)."""

import importlib.util
import os
import shutil
import subprocess
import sys
from typing import Any, Dict, List

from config import DB_PATH, FONTS_DIR, OUTPUT_BASE_DIR, REPO_PACKS_DIR
from db.store import StudioStore

_REQUIRED_FFMPEG_FILTERS = ("loudnorm", "silenceremove", "ass", "lut3d")
_OPTIONAL_MODULES = ("cv2", "numpy", "PIL", "resvg_py", "pymupdf", "pytesseract", "edge_tts", "fastapi")


def _check_ffmpeg_filters(ffmpeg_bin: str) -> Dict[str, bool]:
  found = {f: False for f in _REQUIRED_FFMPEG_FILTERS}
  if not ffmpeg_bin:
    return found
  try:
    proc = subprocess.run(
        [ffmpeg_bin, "-hide_banner", "-filters"],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
        timeout=5,
    )
    txt = proc.stdout or ""
    for flt in _REQUIRED_FFMPEG_FILTERS:
      found[flt] = flt in txt
  except Exception:
    pass
  return found


def _has_module(name: str) -> bool:
  try:
    return importlib.util.find_spec(name) is not None
  except (ValueError, ModuleNotFoundError):
    return False


def run_doctor_checks(db_path: str = DB_PATH) -> Dict[str, Any]:
  """Inspect binaries, FFmpeg filters, Python modules, fonts, storage, and SQLite DB."""
  ffmpeg_bin = shutil.which("ffmpeg") or ""
  ffprobe_bin = shutil.which("ffprobe") or ""
  tesseract_bin = shutil.which("tesseract") or ""
  espeak_bin = shutil.which("espeak-ng") or shutil.which("espeak") or ""

  filters = _check_ffmpeg_filters(ffmpeg_bin)
  mods = {name: _has_module(name) for name in _OPTIONAL_MODULES}

  db_ok = False
  db_err = ""
  try:
    StudioStore(db_path=db_path)
    db_ok = True
  except Exception as err:
    db_err = str(err)

  fonts_present: List[str] = []
  if os.path.isdir(FONTS_DIR):
    fonts_present = sorted(f for f in os.listdir(FONTS_DIR) if f.lower().endswith((".ttf", ".otf")))

  critical_ok = bool(ffmpeg_bin and ffprobe_bin and mods["PIL"] and db_ok)
  return {
      "ok": critical_ok,
      "python": sys.version.split()[0],
      "cpu_count": os.cpu_count() or 1,
      "binaries": {
          "ffmpeg": ffmpeg_bin,
          "ffprobe": ffprobe_bin,
          "tesseract": tesseract_bin,
          "espeak": espeak_bin,
      },
      "ffmpeg_filters": filters,
      "modules": mods,
      "paths": {
          "output_base_dir": OUTPUT_BASE_DIR,
          "output_writable": os.access(OUTPUT_BASE_DIR, os.W_OK) if os.path.exists(OUTPUT_BASE_DIR) else False,
          "packs_dir": REPO_PACKS_DIR,
          "fonts_dir": FONTS_DIR,
          "font_files": fonts_present,
          "db_path": db_path,
          "db_ok": db_ok,
          "db_error": db_err,
      },
  }


def format_doctor_report(report: Dict[str, Any]) -> str:
  lines = [
      f"AI Playlist Studio Doctor — status: {'OK' if report.get('ok') else 'DEGRADED'}",
      f"Python: {report.get('python')} | CPU threads: {report.get('cpu_count')}",
      "Binaries:",
  ]
  for k, v in (report.get("binaries") or {}).items():
    lines.append(f"  - {k}: {'OK (' + v + ')' if v else 'MISSING'}")
  lines.append("FFmpeg Filters:")
  for k, ok in (report.get("ffmpeg_filters") or {}).items():
    lines.append(f"  - {k}: {'OK' if ok else 'MISSING'}")
  lines.append("Python Modules:")
  for k, ok in (report.get("modules") or {}).items():
    lines.append(f"  - {k}: {'installed' if ok else 'not installed'}")
  paths = report.get("paths") or {}
  w_lbl = "OK" if paths.get("output_writable") else "NOT WRITABLE (falling back to /tmp — fix host directory ownership!)"
  lines.append(f"Output Dir ({paths.get('output_base_dir')}): {w_lbl}")
  lines.append(f"SQLite DB ({paths.get('db_path')}): {'OK' if paths.get('db_ok') else 'ERROR: ' + str(paths.get('db_error'))}")
  lines.append(f"Fonts ({paths.get('fonts_dir')}): {len(paths.get('font_files') or [])} font file(s)")
  return "\n".join(lines)
