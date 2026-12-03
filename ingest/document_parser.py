"""Structured document parser for PDF, Markdown, and plain text (zero AI required)."""

from dataclasses import dataclass, field
import re
from typing import Any, Dict, List, Optional, Tuple

from ingest.pdf_ocr import extract_pdf_pages

_AR_CHAR_RE = re.compile(r"[\u0600-\u06FF]")
_EN_CHAR_RE = re.compile(r"[A-Za-z]")
_MD_HEADING_RE = re.compile(r"^(#{1,3})\s+(.+?)\s*$")
_MD_BULLET_RE = re.compile(r"^(?:[-*•]|\d+[.)])\s+(.+?)\s*$")
_TIP_RE = re.compile(r"^(?:>|(?:pro\s*tip|tip|note|خلاصة|نصيحة)\s*:)\s*(.+)$", re.IGNORECASE)
_QUERY_TAG_RE = re.compile(r"\[query:\s*([^\]]+)\]", re.IGNORECASE)
_PAGE_MARKER_RE = re.compile(r"^---\s*Page\s+(\d+)\s*---\s*$")
_PLAIN_HEADING_RE = re.compile(
    r"^(?:"
    r"(?:chapter|section|lesson|unit|module|part|episode)\s+\d+[:.\-\s].*"
    r"|(?:الفصل|الوحدة|الدرس|القسم|الحلقة|المحور)\s+[\d\u0660-\u0669]+.*"
    r"|\d+(?:\.\d+)*\s+[A-Za-z\u0600-\u06FF].{2,75}"
    r")$",
    re.IGNORECASE,
)


@dataclass
class DocumentSection:
  """Logical content unit extracted from a document or script."""

  title: str
  level: int = 1
  content: str = ""
  page_start: Optional[int] = None
  page_end: Optional[int] = None
  bullets: List[str] = field(default_factory=list)
  pro_tip: str = ""
  visual_query: str = ""
  episode_group: Optional[int] = None


@dataclass
class ParsedDocument:
  """Normalized structural representation of an uploaded PDF or text document."""

  title: str
  language: str
  sections: List[DocumentSection]
  raw_text: str
  source_type: str = "text"
  has_explicit_episodes: bool = False


def detect_dominant_language(text: str) -> str:
  """Classify text script composition as 'ar', 'en', or 'mixed'."""
  if not text:
    return "en"
  ar_cnt = len(_AR_CHAR_RE.findall(text))
  en_cnt = len(_EN_CHAR_RE.findall(text))
  if ar_cnt == 0 and en_cnt == 0:
    return "en"
  total = ar_cnt + en_cnt
  ar_ratio = ar_cnt / total
  en_ratio = en_cnt / total
  if ar_ratio >= 0.85:
    return "ar"
  if en_ratio >= 0.85:
    return "en"
  return "mixed"


def _looks_like_heading(line: str, prev_blank: bool, next_blank: bool) -> bool:
  s = line.strip()
  if not s or len(s) > 85 or len(s) < 3:
    return False
  if s.endswith((".", "،", ";", "؛", "!", "?")):
    return False
  if _PLAIN_HEADING_RE.match(s):
    return True
  words = s.split()
  if (prev_blank or next_blank) and 1 <= len(words) <= 9 and not s.startswith(("-", "*", "•")):
    # Title-cased English heading or short standalone Arabic/mixed header
    if s.istitle() or (detect_dominant_language(s) == "ar" and len(words) <= 7):
      return True
  return False


def _parse_markdown_sections(text: str, fallback_title: str) -> Tuple[List[DocumentSection], bool]:
  """Parse Markdown with # Episode / ## Scene / bullets / tips / [query: ...]."""
  sections: List[DocumentSection] = []
  episode_idx = 0
  has_l1 = False
  has_l2 = False

  cur_title = fallback_title
  cur_level = 2
  cur_ep_group: Optional[int] = None
  cur_lines: List[str] = []
  cur_bullets: List[str] = []
  cur_tip = ""
  cur_query = ""

  def _flush():
    body = "\n".join(cur_lines).strip()
    if body or cur_bullets or (cur_title != fallback_title):
      sections.append(
          DocumentSection(
              title=cur_title,
              level=cur_level,
              content=body,
              bullets=list(cur_bullets),
              pro_tip=cur_tip,
              visual_query=cur_query,
              episode_group=cur_ep_group,
          )
      )

  for raw_line in text.splitlines():
    line = raw_line.strip()
    m_head = _MD_HEADING_RE.match(line)
    if m_head:
      _flush()
      cur_lines, cur_bullets, cur_tip, cur_query = [], [], "", ""
      hashes, h_title = m_head.groups()
      lvl = len(hashes)
      if lvl == 1:
        has_l1 = True
        episode_idx += 1
        cur_ep_group = episode_idx
      else:
        has_l2 = True
        if cur_ep_group is None:
          episode_idx = max(1, episode_idx)
          cur_ep_group = episode_idx
      cur_level = lvl
      cur_title = h_title.strip()
      continue

    if not line:
      if cur_lines and cur_lines[-1] != "":
        cur_lines.append("")
      continue

    m_q = _QUERY_TAG_RE.search(line)
    if m_q:
      cur_query = m_q.group(1).strip()
      line = _QUERY_TAG_RE.sub("", line).strip()
      if not line:
        continue

    m_tip = _TIP_RE.match(line)
    if m_tip:
      cur_tip = m_tip.group(1).strip()
      continue

    m_bul = _MD_BULLET_RE.match(line)
    if m_bul:
      b_txt = m_bul.group(1).strip()
      cur_bullets.append(b_txt)
      cur_lines.append(b_txt)
      continue

    cur_lines.append(line)

  _flush()
  # Drop empty level-1 wrapper headings that have child level-2 sections immediately following
  explicit_eps = has_l1 and has_l2
  if explicit_eps:
    filtered = [s for s in sections if not (s.level == 1 and not s.content and not s.bullets)]
    if filtered:
      sections = filtered
  return sections, explicit_eps


def _split_oversized_section(sec: DocumentSection, max_chars: int = 1600) -> List[DocumentSection]:
  if len(sec.content) <= max_chars:
    return [sec]
  paras = [p.strip() for p in re.split(r"\n\s*\n", sec.content) if p.strip()]
  if len(paras) <= 1:
    paras = [s.strip() for s in re.split(r"(?<=[.!?؟])\s+", sec.content) if s.strip()]
  out: List[DocumentSection] = []
  buf: List[str] = []
  buf_len = 0
  part = 1
  for p in paras:
    if buf and buf_len + len(p) > max_chars:
      suffix = f" ({part})" if part > 1 else ""
      out.append(
          DocumentSection(
              title=f"{sec.title}{suffix}",
              level=sec.level,
              content="\n\n".join(buf),
              page_start=sec.page_start,
              page_end=sec.page_end,
              bullets=sec.bullets if part == 1 else [],
              pro_tip=sec.pro_tip if part == 1 else "",
              visual_query=sec.visual_query,
              episode_group=sec.episode_group,
          )
      )
      part += 1
      buf, buf_len = [], 0
    buf.append(p)
    buf_len += len(p) + 2
  if buf:
    suffix = f" ({part})" if part > 1 else ""
    out.append(
        DocumentSection(
            title=f"{sec.title}{suffix}",
            level=sec.level,
            content="\n\n".join(buf),
            page_start=sec.page_start,
            page_end=sec.page_end,
            bullets=sec.bullets if part == 1 else [],
            pro_tip=sec.pro_tip if part == 1 else "",
            visual_query=sec.visual_query,
            episode_group=sec.episode_group,
        )
    )
  return out


def parse_markdown_or_text(
    text: str, title: str = "Untitled Document", source_type: str = "text"
) -> ParsedDocument:
  """Parse Markdown or unstructured plain text into normalized DocumentSections."""
  clean_raw = re.sub(r"\r\n?", "\n", text or "").strip()
  lang = detect_dominant_language(clean_raw)
  if not clean_raw:
    return ParsedDocument(title=title, language=lang, sections=[], raw_text="", source_type=source_type)

  has_md_headings = bool(re.search(r"^#{1,3}\s+\S", clean_raw, flags=re.MULTILINE))
  if has_md_headings:
    md_secs, explicit_eps = _parse_markdown_sections(clean_raw, title)
    expanded: List[DocumentSection] = []
    for s in md_secs:
      expanded.extend(_split_oversized_section(s) if not explicit_eps else [s])
    return ParsedDocument(
        title=title,
        language=lang,
        sections=expanded,
        raw_text=clean_raw,
        source_type=source_type,
        has_explicit_episodes=explicit_eps,
    )

  lines = clean_raw.splitlines()
  sections: List[DocumentSection] = []
  cur_title = title
  cur_lines: List[str] = []
  cur_bullets: List[str] = []
  cur_page: Optional[int] = None
  start_page: Optional[int] = None

  def _flush_plain():
    body = "\n".join(cur_lines).strip()
    if body or cur_bullets:
      sections.append(
          DocumentSection(
              title=cur_title,
              level=2,
              content=body,
              page_start=start_page,
              page_end=cur_page,
              bullets=list(cur_bullets),
          )
      )

  for idx, raw_line in enumerate(lines):
    s_line = raw_line.strip()
    m_pg = _PAGE_MARKER_RE.match(s_line)
    if m_pg:
      cur_page = int(m_pg.group(1))
      if start_page is None:
        start_page = cur_page
      continue

    prev_blank = idx == 0 or not lines[idx - 1].strip() or bool(_PAGE_MARKER_RE.match(lines[idx - 1].strip()))
    next_blank = idx == len(lines) - 1 or not lines[idx + 1].strip()
    if _looks_like_heading(s_line, prev_blank, next_blank):
      _flush_plain()
      cur_title = s_line
      cur_lines, cur_bullets = [], []
      start_page = cur_page
      continue

    if not s_line:
      if cur_lines and cur_lines[-1] != "":
        cur_lines.append("")
      continue

    m_bul = _MD_BULLET_RE.match(s_line)
    if m_bul:
      b_txt = m_bul.group(1).strip()
      cur_bullets.append(b_txt)
      cur_lines.append(b_txt)
    else:
      cur_lines.append(s_line)

  _flush_plain()
  if not sections:
    sections = [DocumentSection(title=title, level=2, content=clean_raw, page_start=1, page_end=cur_page)]

  expanded_plain: List[DocumentSection] = []
  for s in sections:
    expanded_plain.extend(_split_oversized_section(s))

  return ParsedDocument(
      title=title,
      language=lang,
      sections=expanded_plain,
      raw_text=clean_raw,
      source_type=source_type,
      has_explicit_episodes=False,
  )


def _sections_from_pdf_toc(
    pages: List[Dict[str, Any]], toc_entries: List[Tuple[int, str, int]], fallback_title: str
) -> List[DocumentSection]:
  """Group extracted PDF pages using PDF outline/TOC bookmarks."""
  page_map = {int(p["page_num"]): p["text"] for p in pages}
  if not page_map:
    return []
  max_pg = max(page_map.keys())
  # Prefer top-level (1..2) bookmarks sorted by page number
  filtered_toc = sorted(
      [(lvl, ttl, pg) for lvl, ttl, pg in toc_entries if lvl <= 2],
      key=lambda item: item[2],
  )
  if not filtered_toc:
    return []

  sections: List[DocumentSection] = []
  ep_group = 0
  for idx, (lvl, ttl, pg_start) in enumerate(filtered_toc):
    if lvl == 1:
      ep_group += 1
    pg_end = (filtered_toc[idx + 1][2] - 1) if idx + 1 < len(filtered_toc) else max_pg
    pg_end = max(pg_start, pg_end)
    chunk_parts = [page_map[p] for p in range(pg_start, pg_end + 1) if p in page_map]
    body = "\n\n".join(chunk_parts).strip()
    if not body:
      continue
    sec = DocumentSection(
        title=ttl or fallback_title,
        level=lvl,
        content=body,
        page_start=pg_start,
        page_end=pg_end,
        episode_group=ep_group or None,
    )
    sections.extend(_split_oversized_section(sec))
  return sections


def parse_pdf_bytes(
    file_bytes: bytes,
    title: str = "PDF Document",
    status_callback=None,
    ocr_lang: str = "ara+eng",
    max_pages: Optional[int] = None,
) -> Tuple[ParsedDocument, int, int]:
  """Extract PDF pages and build a structured ParsedDocument (using TOC or headings)."""
  pages, toc_entries, limit_pages, ocr_cnt = extract_pdf_pages(
      file_bytes, status_callback=status_callback, ocr_lang=ocr_lang, max_pages=max_pages
  )
  raw_text = "\n\n".join(f"--- Page {p['page_num']} ---\n{p['text']}" for p in pages)
  toc_sections = _sections_from_pdf_toc(pages, toc_entries, title) if toc_entries else []
  if toc_sections:
    doc = ParsedDocument(
        title=title,
        language=detect_dominant_language(raw_text),
        sections=toc_sections,
        raw_text=raw_text,
        source_type="pdf",
        has_explicit_episodes=any(s.episode_group is not None for s in toc_sections),
    )
    return doc, limit_pages, ocr_cnt

  doc = parse_markdown_or_text(raw_text, title=title, source_type="pdf")
  return doc, limit_pages, ocr_cnt
