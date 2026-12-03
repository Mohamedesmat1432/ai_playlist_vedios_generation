"""Optional on-demand Manim bridge for math/equation animations with permanent disk cache."""

import hashlib
import os
import shutil
import subprocess
import tempfile

from config import MANIM_CACHE_DIR

try:
  import manim  # noqa: F401
  HAS_MANIM_MOD = True
except ImportError:
  HAS_MANIM_MOD = False


def is_manim_available() -> bool:
  return HAS_MANIM_MOD or bool(shutil.which("manim"))


def render_manim_equation_clip(formula_text: str, duration_sec: float = 4.0) -> str | None:
  """Render and cache a Manim equation animation MP4 if Manim is installed; else None."""
  expr = (formula_text or "").strip()
  if not expr or not is_manim_available():
    return None
  q_hash = hashlib.md5(expr.encode("utf-8")).hexdigest()[:16]
  cached_mp4 = os.path.join(MANIM_CACHE_DIR, f"manim_{q_hash}.mp4")
  if os.path.exists(cached_mp4) and os.path.getsize(cached_mp4) > 2000:
    return cached_mp4

  safe_expr = expr.replace('"', '\\"')[:140]
  use_mathtex = bool(
      shutil.which("latex")
      and any(tok in expr for tok in ("\\", "^", "_", "{", "}", "="))
  )
  obj_line = (
      f'        txt = MathTex(r"{safe_expr}", font_size=42, color=BLUE_B)\n'
      if use_mathtex
      else f'        txt = Text("{safe_expr}", font_size=40, color=BLUE_B)\n'
  )
  scene_code = (
      "from manim import *\n"
      "class AutoFormulaScene(Scene):\n"
      "    def construct(self):\n"
      f"{obj_line}"
      "        self.play(Write(txt), run_time=1.4)\n"
      f"        self.wait({max(0.5, duration_sec - 1.4):.2f})\n"
  )
  tmp_dir = tempfile.mkdtemp(prefix="manim_job_")
  try:
    script_p = os.path.join(tmp_dir, "scene.py")
    with open(script_p, "w", encoding="utf-8") as sf:
      sf.write(scene_code)
    subprocess.run(
        ["manim", "-ql", "--disable_caching", "--media_dir", tmp_dir, script_p, "AutoFormulaScene"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=True,
        timeout=45,
    )
    for root, _, files in os.walk(tmp_dir):
      for fname in files:
        if fname.endswith(".mp4") and "partial_movie_files" not in root:
          shutil.copy2(os.path.join(root, fname), cached_mp4)
          return cached_mp4
  except Exception:
    return None
  finally:
    shutil.rmtree(tmp_dir, ignore_errors=True)
  return None
