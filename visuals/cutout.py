"""Local background removal (rembg optional, OpenCV GrabCut fallback) + soft drop-shadow."""

from io import BytesIO
import os
from typing import Optional, Tuple, Union

from PIL import Image, ImageFilter, ImageOps

from config import get_logger

_LOGGER = get_logger("visuals.cutout")

try:
  import rembg  # type: ignore
  HAS_REMBG = True
except ImportError:
  HAS_REMBG = False
  rembg = None  # type: ignore

try:
  import cv2
  import numpy as np
  HAS_CV2 = True
except ImportError:
  HAS_CV2 = False
  cv2 = None  # type: ignore
  np = None  # type: ignore


def _grabcut_rgba(pil_img: Image.Image) -> Image.Image:
  """Zero-dependency OpenCV GrabCut center-subject cutout fallback."""
  rgb = np.array(pil_img.convert("RGB"))
  h, w = rgb.shape[:2]
  if h < 32 or w < 32:
    return pil_img.convert("RGBA")
  mask = np.zeros((h, w), np.uint8)
  bg_model = np.zeros((1, 65), np.float64)
  fg_model = np.zeros((1, 65), np.float64)
  rect = (max(2, int(w * 0.08)), max(2, int(h * 0.05)), max(16, int(w * 0.84)), max(16, int(h * 0.90)))
  try:
    cv2.grabCut(rgb, mask, rect, bg_model, fg_model, 3, cv2.GC_INIT_WITH_RECT)
    fg = np.where((mask == 2) | (mask == 0), 0, 255).astype(np.uint8)
    fg = cv2.GaussianBlur(fg, (5, 5), 0)
    rgba = np.dstack([rgb, fg])
    return Image.fromarray(rgba, mode="RGBA")
  except Exception:
    return pil_img.convert("RGBA")


def add_soft_drop_shadow(
    rgba_img: Image.Image,
    offset: Tuple[int, int] = (6, 10),
    blur_radius: int = 12,
    shadow_alpha: int = 135,
) -> Image.Image:
  """Composite a soft directional shadow underneath a transparent RGBA cutout."""
  im = rgba_img.convert("RGBA")
  pad = blur_radius * 2 + max(abs(offset[0]), abs(offset[1]))
  w, h = im.size
  canvas = Image.new("RGBA", (w + pad * 2, h + pad * 2), (0, 0, 0, 0))
  alpha = im.getchannel("A")
  sh_mask = alpha.point(lambda a: min(shadow_alpha, int(a * (shadow_alpha / 255.0))))
  shadow = Image.new("RGBA", im.size, (4, 8, 18, 255))
  shadow.putalpha(sh_mask)
  sh_canvas = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
  sh_canvas.paste(shadow, (pad + offset[0], pad + offset[1]), shadow)
  sh_canvas = sh_canvas.filter(ImageFilter.GaussianBlur(radius=blur_radius))
  canvas = Image.alpha_composite(canvas, sh_canvas)
  canvas.paste(im, (pad, pad), im)
  return canvas


def remove_background_rgba(
    source: Union[bytes, str, Image.Image],
    out_path: Optional[str] = None,
    add_shadow: bool = False,
    max_side: int = 1024,
) -> Image.Image:
  """Remove image background locally using rembg if installed, or OpenCV GrabCut fallback."""
  resample = getattr(Image, "Resampling", Image).LANCZOS
  if isinstance(source, bytes):
    im = ImageOps.exif_transpose(Image.open(BytesIO(source)))
  elif isinstance(source, str):
    im = ImageOps.exif_transpose(Image.open(source))
  else:
    im = source.copy()

  if max(im.size) > max_side:
    im.thumbnail((max_side, max_side), resample)

  # Preserve existing genuine transparency if already cut out
  if im.mode in ("RGBA", "LA"):
    alpha_extrema = im.getchannel("A").getextrema()
    if alpha_extrema and alpha_extrema[0] < 245:
      cut = im.convert("RGBA")
      if add_shadow:
        cut = add_soft_drop_shadow(cut)
      if out_path:
        os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
        cut.save(out_path, format="PNG")
      return cut

  cut: Optional[Image.Image] = None
  if HAS_REMBG:
    try:
      buf = BytesIO()
      im.convert("RGB").save(buf, format="PNG")
      out_bytes = rembg.remove(buf.getvalue())
      cut = Image.open(BytesIO(out_bytes)).convert("RGBA")
    except Exception as err:
      _LOGGER.debug("rembg cutout fallback: %s", err)

  if cut is None:
    if HAS_CV2:
      cut = _grabcut_rgba(im)
    else:
      cut = im.convert("RGBA")

  if add_shadow:
    cut = add_soft_drop_shadow(cut)

  if out_path:
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    tmp_p = f"{out_path}.{os.getpid()}.tmp.png"
    cut.save(tmp_p, format="PNG")
    os.replace(tmp_p, out_path)
  return cut
