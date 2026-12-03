"""Unit tests for ingest.document_parser and batched PDF OCR extraction."""

import unittest
from unittest import mock

from tests._stubs import install_optional_media_stubs

install_optional_media_stubs()

from ingest import pdf_ocr  # noqa: E402
from ingest.document_parser import (  # noqa: E402
    detect_dominant_language,
    parse_markdown_or_text,
    parse_pdf_bytes,
)


class _FakePixmap:
  def __init__(self, w=10, h=10):
    self.width = w
    self.height = h
    self.samples = bytes([128] * (w * h))


class _FakePage:
  def __init__(self, txt="", has_img=False):
    self._txt = txt
    self._has_img = has_img

  def get_text(self, mode="text"):
    return self._txt

  def get_images(self):
    return [(1,)] if self._has_img else []

  def get_pixmap(self, dpi=120, colorspace=None):
    return _FakePixmap()


class _FakeFitzDoc:
  def __init__(self, pages, toc=None):
    self._pages = pages
    self._toc = toc or []
    self.closed = False

  def __len__(self):
    return len(self._pages)

  def get_toc(self, simple=True):
    return self._toc

  def load_page(self, idx):
    return self._pages[idx]

  def close(self):
    self.closed = True


class TestDocumentParserAndBatchedOCR(unittest.TestCase):
  def test_detect_dominant_language(self):
    self.assertEqual(detect_dominant_language("هذا نص عربي كامل لتجربة النظام"), "ar")
    self.assertEqual(detect_dominant_language("This is pure English educational text"), "en")
    self.assertEqual(detect_dominant_language("نشرح Middleware Parameters مع Python API"), "mixed")

  def test_parse_markdown_preserves_episodes_bullets_tips_and_queries(self):
    md = (
        "# Episode 1: Python Basics\n"
        "## Variables and Types\n"
        "[query: python variables code]\n"
        "- int stores whole numbers\n"
        "- str stores text\n"
        "> Always pick descriptive variable names.\n\n"
        "## Control Flow\n"
        "1. Use if for branching\n"
        "2. Use for loops over collections\n"
    )
    doc = parse_markdown_or_text(md, title="Python Intro", source_type="markdown")
    self.assertTrue(doc.has_explicit_episodes)
    self.assertEqual(len(doc.sections), 2)
    self.assertEqual(doc.sections[0].visual_query, "python variables code")
    self.assertEqual(doc.sections[0].pro_tip, "Always pick descriptive variable names.")
    self.assertEqual(len(doc.sections[0].bullets), 2)
    self.assertEqual(doc.sections[0].episode_group, 1)

  def test_parse_plain_text_with_page_markers_and_headings(self):
    raw = (
        "--- Page 1 ---\n"
        "Chapter 1: Cell Biology\n"
        "Cells are the fundamental structural units of all living organisms. "
        "They carry genetic material and perform metabolism.\n\n"
        "--- Page 2 ---\n"
        "Chapter 2: Stem Cells\n"
        "Stem cells can self-renew and differentiate into specialized tissue cells."
    )
    doc = parse_markdown_or_text(raw, title="Bio", source_type="pdf")
    self.assertFalse(doc.has_explicit_episodes)
    self.assertEqual(len(doc.sections), 2)
    self.assertEqual(doc.sections[0].title, "Chapter 1: Cell Biology")
    self.assertEqual(doc.sections[1].page_start, 2)

  def test_extract_pdf_pages_batches_ocr_and_respects_toc(self):
    fake_pages = [
        _FakePage(txt="Selectable intro text " * 5, has_img=False),
        _FakePage(txt="", has_img=True),
        _FakePage(txt="", has_img=True),
        _FakePage(txt="", has_img=True),
        _FakePage(txt="Selectable closing text " * 5, has_img=False),
    ]
    fake_toc = [(1, "Unit 1", 1), (2, "Scanned Lesson", 2), (1, "Unit 2", 5)]
    fake_doc = _FakeFitzDoc(fake_pages, toc=fake_toc)
    fake_fitz = mock.MagicMock()
    fake_fitz.open.return_value = fake_doc
    fake_fitz.csGRAY = "GRAY"

    with mock.patch.object(pdf_ocr, "fitz", fake_fitz), \
         mock.patch.object(pdf_ocr, "pytesseract", mock.MagicMock()), \
         mock.patch("ingest.pdf_ocr.ocr_image_worker", side_effect=lambda task: (task[0], f"OCR page {task[0] + 1}")):
      pages, toc, limit, ocr_cnt = pdf_ocr.extract_pdf_pages(b"%PDF-1.4", ocr_batch_size=2)
      self.assertTrue(fake_doc.closed)
      self.assertEqual(limit, 5)
      self.assertEqual(ocr_cnt, 3)
      self.assertEqual(len(pages), 5)
      self.assertEqual(pages[1]["text"], "OCR page 2")
      self.assertTrue(pages[1]["is_ocr"])

      # Verify parse_pdf_bytes builds TOC sections cleanly
      doc, _, _ = parse_pdf_bytes(b"%PDF-1.4", title="Scanned Book")
      self.assertTrue(doc.has_explicit_episodes)
      self.assertGreaterEqual(len(doc.sections), 3)


if __name__ == "__main__":
  unittest.main()
