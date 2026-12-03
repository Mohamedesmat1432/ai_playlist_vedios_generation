"""Deterministic rule-based playlist & educational script planner (zero AI required)."""

from collections import Counter
import math
import re
from typing import Any, Dict, List, Optional

from assets.cast import CastRegistry
from engine.events import ProgressCallback, ProgressEvent
from ingest.document_parser import DocumentSection, ParsedDocument, parse_markdown_or_text
from planning.base import PlanRequest
from planning.duration import estimate_episode_seconds
from planning.segmenter import segment_document
from schemas.plan import normalize_and_validate_plan, resolve_content_mode
from visuals.backgrounds import resolve_background_theme

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?؟\n])\s+")
_TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z0-9_-]{1,}|[\u0600-\u06FF]{2,}")
_EN_WORD_RE = re.compile(r"[A-Za-z][A-Za-z0-9_-]{2,}")

_STOPWORDS = {
    "the", "and", "for", "that", "with", "this", "from", "are", "was", "were",
    "have", "has", "had", "into", "about", "which", "their", "will", "can", "also",
    "such", "more", "than", "when", "what", "where", "how", "why", "its", "not",
    "but", "you", "your", "our", "all", "any", "use", "used", "using", "each",
    "من", "في", "على", "إلى", "عن", "مع", "هذا", "هذه", "ذلك", "التي", "الذي",
    "كان", "كانت", "يكون", "أن", "إن", "لا", "ما", "هو", "هي", "هم", "أو", "ثم",
    "كما", "بين", "عند", "كل", "بعد", "قبل", "حيث", "قد", "لم", "لن", "حتى",
}

_AR_TO_EN_TOPIC_HINTS = {
    "برمجة": "software programming code",
    "بايثون": "python programming",
    "خوارزم": "algorithm flowchart",
    "بيانات": "data analytics chart",
    "شبكات": "computer network diagram",
    "أمن": "cybersecurity technology",
    "ذكاء": "artificial intelligence",
    "خلية": "biology cell microscope",
    "خلايا": "biology stem cell",
    "كيمياء": "chemistry laboratory",
    "فيزياء": "physics science",
    "تاريخ": "historical archive architecture",
    "قصة": "storybook illustration scene",
    "رحلة": "travel adventure landscape",
    "شمس": "solar system space",
    "اقتصاد": "finance business growth",
    "تعليم": "modern education classroom",
}

_MODE_FALLBACK_QUERIES = {
    "course": "modern technology education",
    "educational": "science learning concept",
    "cartoon": "colorful storybook illustration",
    "cinema": "dramatic cinematic landscape",
    "tips": "productivity workspace desk",
    "shorts": "minimalist modern neon background",
}

_STEP_HINTS = (
    "step", "steps", "first", "second", "third", "next", "finally", "phase", "workflow",
    "خطوة", "خطوات", "أولاً", "ثانياً", "مرحلة", "مراحل", "كيفية",
)
_COMPARE_HINTS = ("vs", "versus", "compare", "comparison", "difference", "pros", "cons", "مقارنة", "الفرق", "بينما", "مقابل")


def _extract_sentences(text: str) -> List[str]:
  clean = re.sub(r"\s+", " ", (text or "").replace("\n", ". ")).strip()
  if not clean:
    return []
  raw = [s.strip(" \t-•*") for s in _SENTENCE_SPLIT_RE.split(clean) if s.strip()]
  return [s for s in raw if len(s) >= 12]


def _score_sentences(sentences: List[str]) -> List[tuple[int, float, str]]:
  """Score sentences using deterministic TF-IDF-like keyword salience + position."""
  if not sentences:
    return []
  doc_freq: Counter[str] = Counter()
  sent_tokens: List[List[str]] = []
  for sent in sentences:
    toks = [t.lower() for t in _TOKEN_RE.findall(sent) if t.lower() not in _STOPWORDS]
    sent_tokens.append(toks)
    for tok in set(toks):
      doc_freq[tok] += 1

  n_sents = len(sentences)
  scored: List[tuple[int, float, str]] = []
  for idx, (sent, toks) in enumerate(zip(sentences, sent_tokens)):
    if not toks:
      scored.append((idx, 0.1, sent))
      continue
    tf_idf = sum((1.0 + math.log(1 + n_sents / (1 + doc_freq[t]))) for t in toks) / (len(toks) ** 0.65)
    word_cnt = len(sent.split())
    len_bonus = 1.15 if 7 <= word_cnt <= 24 else 0.85
    pos_bonus = 1.2 if idx == 0 else (1.08 if idx == n_sents - 1 else 1.0)
    scored.append((idx, tf_idf * len_bonus * pos_bonus, sent))
  return scored


def _truncate_bullet(text: str, max_words: int = 14) -> str:
  words = text.strip().rstrip(".!؟").split()
  if len(words) <= max_words:
    return " ".join(words)
  return " ".join(words[:max_words]) + "..."


def _derive_visual_query(title: str, content: str, mode_key: str) -> str:
  combined = f"{title} {content[:600]}"
  en_terms: List[str] = []
  seen = set()
  for w in _EN_WORD_RE.findall(combined):
    lw = w.lower()
    if lw not in _STOPWORDS and lw not in seen and not lw.isdigit():
      seen.add(lw)
      en_terms.append(w)
    if len(en_terms) >= 4:
      break
  if en_terms:
    return " ".join(en_terms)

  for ar_kw, en_map in _AR_TO_EN_TOPIC_HINTS.items():
    if ar_kw in combined:
      return en_map
  return _MODE_FALLBACK_QUERIES.get(mode_key, "modern education concept")


def _select_layout(title: str, bullets: List[str], content: str, mode_cfg: Dict[str, Any], slide_idx: int) -> str:
  mode_key = mode_cfg["key"]
  if mode_key == "cinema":
    return "cinema"
  if mode_key == "cartoon":
    return "dialogue" if slide_idx % 2 == 1 else "cards"
  lowered = f"{title} {content}".lower()
  if len(bullets) >= 2 and any(k in lowered for k in _COMPARE_HINTS):
    return "comparison"
  if any(k in lowered for k in _STEP_HINTS) or bool(re.search(r"^\s*\d+[.)]\s+", content, flags=re.MULTILINE)):
    return "steps"
  return mode_cfg.get("default_layout", "cards")


def _resolve_output_is_arabic(output_language: str, doc_language: str) -> bool:
  if output_language == "English":
    return False
  if "العربية" in output_language or "ثنائي" in output_language:
    return True
  return doc_language in ("ar", "mixed")


def _build_narration(
    slide_title: str,
    sentences: List[str],
    bullets: List[str],
    pro_tip: str,
    is_ar: bool,
    slide_idx: int,
    total_slides: int,
    mode_key: str,
) -> str:
  body_sents = sentences[:3] if sentences else bullets[:3]
  body = " ".join(s.rstrip(".") + "." for s in body_sents if s.strip())
  if is_ar:
    if slide_idx == 1:
      lead = f"لنبدأ مع {slide_title}."
    elif slide_idx == total_slides:
      lead = f"وفي الختام حول {slide_title}:"
    elif mode_key == "tips":
      lead = f"إليك نقطة عملية مهمة: {slide_title}."
    else:
      lead = f"ننتقل الآن إلى {slide_title}."
    tip_tail = f" تذكر دائماً: {pro_tip}" if pro_tip else ""
    return f"{lead} {body}{tip_tail}".strip()

  if slide_idx == 1:
    lead = f"Let's start with {slide_title}."
  elif slide_idx == total_slides:
    lead = f"To wrap up {slide_title}:"
  elif mode_key == "tips":
    lead = f"Here is a key practical insight on {slide_title}:"
  else:
    lead = f"Next, let's examine {slide_title}."
  tip_tail = f" Key takeaway: {pro_tip}" if pro_tip else ""
  return f"{lead} {body}{tip_tail}".strip()


def _resolve_episode_character(mode_key: str, ep_idx: int) -> str:
  if mode_key == "cinema":
    return "none"
  if mode_key == "cartoon":
    return "hero"
  if mode_key == "tips":
    return "robot"
  if mode_key == "shorts":
    return "hero" if ep_idx % 2 == 1 else "robot"
  return "teacher"


def _build_idea_document(user_idea: str, target_videos: int, is_ar: bool, title: str) -> ParsedDocument:
  """Expand a short user idea into structured educational/story sections without an LLM."""
  raw = (user_idea or title or "Topic Overview").strip()
  parts = [p.strip() for p in re.split(r"[\n،,;]+", raw) if p.strip()]
  topic_head = parts[0] if parts else raw
  n_eps = max(1, int(target_videos or 1))
  pillars_ar = [
      ("المفهوم الأساسي ولماذا يهمنا", "التعريف الجوهري وأهمية الموضوع في الواقع العملي."),
      ("الآلية والخطوات العملية", "كيف تعمل الفكرة خطوة بخطوة بشكل منظم."),
      ("تطبيقات وأمثلة واقعية", "أمثلة واضحة تربط الفكرة بالتجربة اليومية."),
      ("الخلاصة وأهم النصائح", "تجنب الأخطاء الشائعة وابدأ التطبيق مباشرة."),
  ]
  pillars_en = [
      ("Core Concept & Why It Matters", "Foundational idea and practical importance."),
      ("How It Works Step by Step", "Structured workflow and key mechanics."),
      ("Real-World Applications", "Concrete examples and practical use cases."),
      ("Key Takeaways & Best Practices", "Common pitfalls to avoid and next steps."),
  ]
  pillars = pillars_ar if is_ar else pillars_en
  sections: List[DocumentSection] = []
  for ep_i in range(1, n_eps + 1):
    subtopic = parts[(ep_i - 1) % len(parts)] if len(parts) > 1 else f"{topic_head} ({ep_i})"
    for p_title, p_desc in pillars:
      sections.append(
          DocumentSection(
              title=f"{subtopic}: {p_title}",
              level=2,
              content=f"{p_desc} {subtopic}.",
              bullets=[subtopic, p_title, p_desc],
              pro_tip=p_desc,
              episode_group=ep_i,
          )
      )
  return ParsedDocument(
      title=topic_head[:50],
      language="ar" if is_ar else "en",
      sections=sections,
      raw_text=raw,
      source_type="idea",
      has_explicit_episodes=True,
  )


class RuleBasedPlanner:
  """Deterministic planner that converts PDFs, Markdown, or ideas into PlaylistPlan JSON."""

  name = "rule_based"

  def plan(
      self,
      request: PlanRequest,
      on_progress: Optional[ProgressCallback] = None,
  ) -> Dict[str, Any]:
    c_mode, mode_cfg = resolve_content_mode(request.content_mode)
    mode_key = mode_cfg["key"]

    if on_progress:
      on_progress(
          ProgressEvent(stage="planning", message="🧩 جاري بناء الخطة التعليمية محلياً (بدون AI)...", progress=0.1)
      )

    doc = request.document
    if doc is None:
      if request.source_text and request.source_text.strip():
        doc = parse_markdown_or_text(
            request.source_text, title=request.title, source_type=request.source_type
        )
      else:
        is_ar_idea = _resolve_output_is_arabic(
            request.output_language,
            "ar" if re.search(r"[\u0600-\u06FF]", request.user_idea or "") else "en",
        )
        doc = _build_idea_document(
            request.user_idea, request.target_videos, is_ar=is_ar_idea, title=request.title
        )

    is_ar = _resolve_output_is_arabic(request.output_language, doc.language)
    ep_groups = segment_document(
        doc,
        target_episodes=request.target_videos,
        trial_mode=request.trial_mode,
        max_slides_per_ep=4 if mode_key == "shorts" else 5,
    )
    if not ep_groups:
      raise ValueError("لم يتم العثور على محتوى كافٍ لتكوين خطة الفيديو.")

    lessons: List[Dict[str, Any]] = []
    total_eps = len(ep_groups)
    max_words_bullet = 8 if mode_key == "shorts" else 14
    cast_reg = CastRegistry()
    ep_summaries: List[str] = []
    cast_map: Dict[str, str] = {}

    for ep_idx, sec_list in enumerate(ep_groups, 1):
      primary_cast, partner_cast = cast_reg.resolve_episode_cast(mode_key, ep_idx)
      ep_char = "none" if mode_key == "cinema" else primary_cast.character_id
      cast_map[primary_cast.character_id] = primary_cast.display_name_en
      cast_map[partner_cast.character_id] = partner_cast.display_name_en
      ep_title = sec_list[0].title if len(sec_list) == 1 else f"{sec_list[0].title}"
      if len(ep_title) > 70:
        ep_title = ep_title[:67].rstrip() + "..."
      ep_summaries.append(f"Ep {ep_idx}: {ep_title}")

      slides: List[Dict[str, Any]] = []
      total_slides = len(sec_list)
      for s_idx, sec in enumerate(sec_list, 1):
        sentences = _extract_sentences(sec.content)
        scored = _score_sentences(sentences)
        if sec.bullets:
          bullets = [_truncate_bullet(b, max_words=max_words_bullet) for b in sec.bullets[:4] if b.strip()]
          top_sents = [s for _, _, s in sorted(scored, key=lambda x: x[1], reverse=True)[:3]]
        else:
          top_by_score = sorted(scored, key=lambda x: x[1], reverse=True)[:4]
          top_in_order = sorted(top_by_score, key=lambda x: x[0])
          top_sents = [s for _, _, s in top_in_order]
          bullets = [_truncate_bullet(s, max_words=max_words_bullet) for s in top_sents[:4]]

        if not bullets:
          bullets = [_truncate_bullet(sec.title, max_words=max_words_bullet)]

        pro_tip = sec.pro_tip.strip()
        if not pro_tip:
          if len(scored) > len(bullets):
            best_extra = max(scored, key=lambda x: x[1])[2]
            pro_tip = _truncate_bullet(best_extra, max_words=15)
          else:
            pro_tip = bullets[-1]

        narration = _build_narration(
            sec.title, top_sents or sentences, bullets, pro_tip, is_ar, s_idx, total_slides, mode_key
        )
        layout = _select_layout(sec.title, bullets, sec.content, mode_cfg, s_idx)
        vis_q = sec.visual_query or _derive_visual_query(sec.title, sec.content, mode_key)

        if s_idx == 1:
          mood = "excited"
        elif s_idx == total_slides:
          mood = "happy"
        elif "?" in sec.title or "؟" in sec.title:
          mood = "thinking"
        else:
          mood = "explaining"

        cams = ("zoom_in", "pan_lr", "zoom_out")
        cam = mode_cfg.get("default_camera", "zoom_in") if mode_key in ("shorts", "tips") else cams[(s_idx - 1) % len(cams)]
        bg_theme = resolve_background_theme(mode_key, vis_q)

        diagram_spec = None
        if layout == "steps" and 2 <= len(bullets) <= 5:
          diagram_spec = {
              "diagram_type": "flowchart",
              "title": sec.title[:36],
              "items": [{"label": b[:32]} for b in bullets[:4]],
          }

        dialogue_turns = []
        if layout == "dialogue":
          for b_i, b_txt in enumerate(bullets):
            sp_id = primary_cast.character_id if b_i % 2 == 0 else partner_cast.character_id
            dialogue_turns.append({
                "speaker": sp_id,
                "text": b_txt,
                "mood": mood if b_i == 0 else "explaining",
            })

        slides.append({
            "slide_title": sec.title[:85],
            "bullet_points": bullets,
            "pro_tip": pro_tip,
            "narration": narration,
            "visual_query": vis_q,
            "layout": layout,
            "character": ep_char,
            "mood": mood,
            "camera_motion": cam,
            "manim_formula": "",
            "diagram": diagram_spec,
            "background_theme": bg_theme,
            "dialogue_turns": dialogue_turns,
        })

      est_dur = estimate_episode_seconds(slides, use_intro_outro=True, tts_rate=request.tts_rate)
      if mode_key == "shorts":
        est_dur = min(est_dur, 58)

      lessons.append({
          "lesson_number": ep_idx,
          "title": ep_title,
          "estimated_duration_seconds": est_dur,
          "bgm_mood": mode_cfg.get("bgm_mood", "calm"),
          "slides": slides,
      })

      if on_progress:
        on_progress(
            ProgressEvent(
                stage="planning",
                message=f"📝 تم تخطيط الحلقة ({ep_idx}/{total_eps}): {ep_title}",
                progress=0.1 + 0.85 * (ep_idx / max(1, total_eps)),
                lesson_number=ep_idx,
                total_lessons=total_eps,
            )
        )

    plan_dict = normalize_and_validate_plan({
        "schema_version": 2,
        "playlist_title": request.title or doc.title,
        "content_mode": c_mode,
        "mode_key": mode_key,
        "planner_used": self.name,
        "source_type": doc.source_type,
        "story_bible": {
            "theme": mode_key,
            "cast": cast_map,
            "story_arc_summary": request.user_idea.strip() or (request.title or doc.title),
            "episode_summaries": ep_summaries,
        },
        "lessons": lessons,
    })

    if on_progress:
      on_progress(
          ProgressEvent(
              stage="planning",
              message=f"✅ اكتملت الخطة المحلية: {plan_dict['total_lessons']} فيديو.",
              progress=1.0,
              level="success",
          )
      )
    return plan_dict
