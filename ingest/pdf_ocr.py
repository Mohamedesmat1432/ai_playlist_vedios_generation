"""Fast batched PyMuPDF + Tesseract OCR ingestion utilities (with pypdf fallback)."""

from concurrent.futures import ThreadPoolExecutor, as_completed
import io
import json
import os
import re
import tempfile
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image

try:
  import pymupdf as fitz  # PyMuPDF
except ImportError:
  fitz = None  # type: ignore

try:
  import pypdf
except ImportError:
  pypdf = None  # type: ignore

try:
  import pypdfium2
except ImportError:
  pypdfium2 = None  # type: ignore

try:
  import pytesseract
except ImportError:
  pytesseract = None  # type: ignore


def ocr_image_worker(args):
  """Run single-threaded Tesseract OCR on an in-memory grayscale page pixmap."""
  page_idx, w, h, gray_samples, lang = args
  if pytesseract is None:
    return page_idx, ""
  os.environ.setdefault("OMP_THREAD_LIMIT", "1")
  img = Image.frombytes("L", (w, h), gray_samples)
  tmp_pgm = None
  try:
    with tempfile.NamedTemporaryFile(suffix=".pgm", delete=False) as tf:
      tmp_pgm = tf.name
    img.save(tmp_pgm)
    img.close()
    txt = pytesseract.image_to_string(
        tmp_pgm, lang=lang, config="--oem 1 --psm 6"
    ).strip()
    return page_idx, txt
  finally:
    if tmp_pgm and os.path.exists(tmp_pgm):
      os.remove(tmp_pgm)


def _extract_pages_pypdf(file_bytes: bytes, max_pages: Optional[int]) -> Tuple[List[Dict[str, Any]], List[Any], int, int]:
  """Fallback selectable-text extractor using pypdf when PyMuPDF is unavailable."""
  if pypdf is None:
    raise ImportError("Neither pymupdf nor pypdf is installed for PDF extraction.")
  reader = pypdf.PdfReader(io.BytesIO(file_bytes))
  total_pages = len(reader.pages)
  limit_pages = min(total_pages, max_pages) if max_pages else total_pages
  pages: List[Dict[str, Any]] = []
  for i in range(limit_pages):
    txt = (reader.pages[i].extract_text() or "").strip()
    if txt:
      pages.append({"page_num": i + 1, "text": txt, "is_ocr": False})
  return pages, [], limit_pages, 0


def extract_pdf_pages(
    file_bytes: bytes,
    status_callback=None,
    ocr_lang: str = "ara+eng",
    max_pages: Optional[int] = None,
    ocr_batch_size: int = 8,
) -> Tuple[List[Dict[str, Any]], List[Tuple[int, str, int]], int, int]:
  """Extract per-page text and TOC using bounded-memory OCR batches."""
  if fitz is None:
    return _extract_pages_pypdf(file_bytes, max_pages)

  os.environ["OMP_THREAD_LIMIT"] = "1"
  doc = fitz.open(stream=file_bytes, filetype="pdf")
  try:
    total_pages = len(doc)
    limit_pages = min(total_pages, max_pages) if max_pages else total_pages
    try:
      raw_toc = doc.get_toc(simple=True) or []
      toc_entries = [
          (int(lvl), str(ttl).strip(), int(pg))
          for lvl, ttl, pg in raw_toc
          if str(ttl).strip() and 1 <= int(pg) <= limit_pages
      ]
    except Exception:
      toc_entries = []

    results: Dict[int, Dict[str, Any]] = {}
    pending_ocr_pages: List[int] = []

    for i in range(limit_pages):
      page = doc.load_page(i)
      txt = page.get_text("text").strip()
      if len(txt) < 40:
        if page.get_images():
          pending_ocr_pages.append(i)
      else:
        results[i] = {"page_num": i + 1, "text": txt, "is_ocr": False}

    # In trial mode (max_pages set), skip slow OCR if selectable pages already have rich text
    selectable_chars = sum(len(v["text"]) for v in results.values())
    total_ocr_pages = 0
    if pending_ocr_pages and pytesseract is not None and not (max_pages and selectable_chars >= 1500):
      total_ocr_pages = len(pending_ocr_pages)
      if status_callback:
        status_callback(
            f"⚡ جاري قراءة {total_ocr_pages} صفحة مصورة بالتوازي (دفعات موفرة للذاكرة)..."
        )
      batch_sz = max(1, int(ocr_batch_size))
      ocr_workers = min(batch_sz, max(2, os.cpu_count() or 4), 6)
      done_cnt = 0

      for b_start in range(0, total_ocr_pages, batch_sz):
        batch_indices = pending_ocr_pages[b_start : b_start + batch_sz]
        ocr_tasks = []
        for i in batch_indices:
          page = doc.load_page(i)
          pix = page.get_pixmap(dpi=120, colorspace=fitz.csGRAY)
          ocr_tasks.append((i, pix.width, pix.height, bytes(pix.samples), ocr_lang))
          pix = None

        with ThreadPoolExecutor(max_workers=ocr_workers) as executor:
          futures = [executor.submit(ocr_image_worker, task) for task in ocr_tasks]
          for fut in as_completed(futures):
            p_idx, ocr_txt = fut.result()
            done_cnt += 1
            if status_callback:
              status_callback(
                  f"🔍 تم إنجاز {done_cnt} من {total_ocr_pages} صفحة مصورة..."
              )
            if ocr_txt:
              results[p_idx] = {"page_num": p_idx + 1, "text": ocr_txt, "is_ocr": True}
  finally:
    doc.close()

  ordered_pages = [results[i] for i in sorted(results.keys())]
  return ordered_pages, toc_entries, limit_pages, total_ocr_pages


def extract_pdf_turbo(
    file_bytes, status_callback=None, ocr_lang="ara+eng", max_pages=None
):
  """Extract selectable text quickly and OCR only scanned pages in bounded batches."""
  pages, _, limit_pages, ocr_cnt = extract_pdf_pages(
      file_bytes, status_callback=status_callback, ocr_lang=ocr_lang, max_pages=max_pages
  )
  ordered_text = [f"--- Page {p['page_num']} ---\n{p['text']}" for p in pages]
  return "\n\n".join(ordered_text), limit_pages, ocr_cnt


def extract_pdf_figures(
    file_bytes: bytes,
    out_dir: str,
    max_pages: Optional[int] = None,
    max_figures: int = 20,
    min_side: int = 160,
) -> List[Dict[str, Any]]:
  """Extract non-trivial embedded figures from PDF pages with surrounding text context."""
  if fitz is None or not file_bytes:
    return []
  os.makedirs(out_dir, exist_ok=True)
  doc = fitz.open(stream=file_bytes, filetype="pdf")
  figures: List[Dict[str, Any]] = []
  seen_xrefs = set()
  try:
    limit_pages = min(len(doc), max_pages) if max_pages else len(doc)
    for page_idx in range(limit_pages):
      if len(figures) >= max_figures:
        break
      page = doc.load_page(page_idx)
      page_txt = (page.get_text("text") or "").strip()
      caption_hint = " ".join(page_txt.split()[:35])
      for img_info in page.get_images(full=True):
        if len(figures) >= max_figures:
          break
        xref = int(img_info[0])
        if xref in seen_xrefs:
          continue
        seen_xrefs.add(xref)
        try:
          extracted = doc.extract_image(xref)
          w = int(extracted.get("width") or 0)
          h = int(extracted.get("height") or 0)
          raw_bytes = extracted.get("image") or b""
          if min(w, h) < min_side or not raw_bytes:
            continue
          out_path = os.path.join(out_dir, f"fig_p{page_idx + 1}_{xref}.jpg")
          with Image.open(io.BytesIO(raw_bytes)) as im:
            rgb = im.convert("RGB")
            if max(rgb.size) > 1280:
              resample = getattr(Image, "Resampling", Image).LANCZOS
              rgb.thumbnail((1280, 1280), resample)
            rgb.save(out_path, format="JPEG", quality=90)
          figures.append({
              "path": out_path,
              "page_num": page_idx + 1,
              "width": w,
              "height": h,
              "caption_text": caption_hint,
          })
        except Exception:
          continue
  finally:
    doc.close()
  if figures:
    try:
      manifest_p = os.path.join(out_dir, "figures_manifest.json")
      with open(manifest_p, "w", encoding="utf-8") as mf:
        json.dump(figures, mf, ensure_ascii=False, indent=2)
    except OSError:
      pass
  return figures


def chunk_text(text, chunk_size=7500, overlap=400):
  """Split normalized document text into overlapping chunks for Groq batching."""
  if not text:
    return []
  if overlap >= chunk_size:
    raise ValueError("overlap must be smaller than chunk_size")
  normalized = re.sub(r"[ \t]+", " ", text)
  normalized = re.sub(r"\n{3,}", "\n\n", normalized).strip()
  chunks = []
  start = 0
  while start < len(normalized):
    chunks.append(normalized[start : start + chunk_size])
    start += chunk_size - overlap
  return chunks
