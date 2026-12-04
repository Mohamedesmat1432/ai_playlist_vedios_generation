"""Deterministic rule-based playlist & educational script planner (zero AI required)."""

from collections import Counter
import math
import re
from typing import Any, Dict, List, Optional

from assets.cast import CastRegistry
from assets.repo import StudioRepository
from engine.events import ProgressCallback, ProgressEvent
from ingest.document_parser import DocumentSection, ParsedDocument, parse_markdown_or_text
from planning.base import PlanRequest
from planning.duration import estimate_episode_seconds, fit_episodes_to_duration_bounds, normalize_duration_bounds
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
    "chapter", "section", "lesson", "slide", "overview", "introduction", "summary",
    "conclusion", "part", "page", "unit", "pdf", "episode", "topic", "video",
    "course", "tutorial", "guide", "table", "contents", "example", "examples",
    "من", "في", "على", "إلى", "عن", "مع", "هذا", "هذه", "ذلك", "التي", "الذي",
    "كان", "كانت", "يكون", "أن", "إن", "لا", "ما", "هو", "هي", "هم", "أو", "ثم",
    "كما", "بين", "عند", "كل", "بعد", "قبل", "حيث", "قد", "لم", "لن", "حتى",
    "مقدمة", "الفصل", "الدرس", "ملخص", "خاتمة", "نظرة", "مفهوم", "أساسيات", "مبادئ",
}

_AR_TO_EN_TOPIC_HINTS = {
    "برمجة": "software programming code",
    "كود": "software code developer",
    "بايثون": "python programming code",
    "جافاسكربت": "javascript web development",
    "تطبيق": "mobile app interface",
    "موقع": "modern web design",
    "خوارزم": "algorithm flowchart",
    "بيانات": "data analytics dashboard",
    "قواعد": "database server architecture",
    "شبكات": "computer network server",
    "سحاب": "cloud computing datacenter",
    "أمن": "cybersecurity lock network",
    "اختراق": "cybersecurity defense",
    "ذكاء": "artificial intelligence neural network",
    "تعلم": "machine learning technology",
    "روبوت": "robotics engineering",
    "طب": "medical doctor hospital",
    "صحة": "healthcare medical clinic",
    "مرض": "medical diagnosis laboratory",
    "علاج": "medical treatment clinic",
    "قلب": "human heart anatomy medical",
    "دماغ": "human brain neuroscience",
    "مخ": "human brain neuroscience",
    "دم": "blood cells microscope",
    "خلية": "biology cell microscope",
    "خلايا": "biology stem cell",
    "جين": "dna genetics science",
    "دواء": "pharmacy medicine capsules",
    "تغذية": "healthy nutrition food",
    "رياضة": "fitness athlete training",
    "كيمياء": "chemistry laboratory flasks",
    "فيزياء": "physics quantum optics",
    "رياضيات": "mathematics geometry blackboard",
    "فلك": "astronomy galaxy telescope",
    "فضاء": "outer space planets earth",
    "كوكب": "planet earth space",
    "شمس": "solar system sun space",
    "طاقة": "renewable solar energy",
    "بيئة": "green nature environment forest",
    "مناخ": "climate earth nature",
    "بحر": "deep ocean sea water",
    "محيط": "ocean marine nature",
    "صحراء": "desert sand dunes sunset",
    "جبل": "mountain landscape nature",
    "تاريخ": "ancient historical monument",
    "حضارة": "ancient civilization temple",
    "إسلام": "islamic architecture mosque calligraphy",
    "أندلس": "alhambra islamic architecture",
    "فرعون": "ancient egypt pyramids",
    "مصر": "cairo pyramids nile river",
    "حرب": "historical battle museum",
    "فلسفة": "classical library philosophy",
    "نفس": "psychology mind brain",
    "تربية": "education mentoring classroom",
    "تعليم": "modern university classroom",
    "قراءة": "books reading library",
    "كتاب": "open book library desk",
    "اقتصاد": "finance economy stock market",
    "مال": "financial investment banking",
    "تسويق": "digital marketing strategy",
    "تجارة": "ecommerce business growth",
    "إدارة": "business leadership meeting",
    "مشروع": "startup team workspace",
    "نجاح": "career success workspace",
    "سفر": "travel adventure landscape",
    "رحلة": "travel explorer compass",
    "مطبخ": "culinary cooking kitchen",
    "طعام": "fresh food culinary",
    "عمارة": "modern architecture building",
    "تصميم": "creative studio design",
    "تصوير": "camera photography studio",
    "سينما": "film production camera cinema",
    "قصة": "dramatic storytelling scene",
    "أطفال": "children learning colorful",
    "أسرة": "happy family home",
    "قانون": "law court justice gavel",
    "تطوير": "software engineering coding team",
    "اختبار": "software testing analytics monitor",
    "أداء": "speed performance rocket gauge",
    "سرعة": "high speed motion highway",
    "إنتاجية": "time management desk planner",
    "تنظيم": "organized minimalist desk notebook",
    "قيادة": "team leadership conference boardroom",
    "تواصل": "business communication meeting",
    "عمل": "modern office team collaboration",
    "شركة": "modern corporate office glass building",
    "مشاهدة": "cinema audience screen dark",
    "محتوى": "content creator camera microphone studio",
    "يوتيوب": "video creator studio lighting microphone",
    "تيك": "smartphone social video filming neon",
    "ريلز": "vertical smartphone creator filming",
    "سوشيال": "social media smartphone analytics",
    "إعلان": "advertising creative campaign studio",
    "مبيعات": "sales growth chart handshake",
    "عملاء": "customer support smiling laptop",
    "تاريخي": "ancient monument stone architecture",
    "معمار": "architectural dome mosque building",
    "نبات": "green botanical leaves garden",
    "حيوان": "wildlife animal nature photography",
    "زراعة": "green agriculture farm sunlight",
    "مناعة": "immune cells microbiology microscope",
    "عضلات": "muscle fitness gym training",
    "نوم": "peaceful bedroom night rest",
    "توتر": "calm meditation nature forest",
    "تحفيز": "mountain sunrise hiker achievement",
    "مستقبل": "futuristic technology skyline neon",
    "روبوتات": "robotics factory arm engineering",
    "طائرة": "airplane wing sky clouds",
    "سيارة": "modern electric car road",
    "مدينة": "modern city skyline dusk architecture",
    "بناء": "architectural blueprint construction",
    "موسيقى": "audio mixer studio headphones",
    "رسم": "artist painting canvas studio",
    "لغة": "books dictionary writing fountain pen",
    "ترجمة": "world globe languages books",
}

_MODE_FALLBACK_QUERIES = {
    "course": "technology education desk",
    "educational": "science laboratory research",
    "cartoon": "colorful storybook illustration",
    "cinema": "dramatic atmospheric landscape",
    "tips": "productivity notebook minimal desk",
    "shorts": "dynamic neon creator studio",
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
  # Prioritize words from the specific slide/section title before scanning body text
  title_clean = str(title or "").strip()
  body_clean = str(content or "")[:650]
  query_tokens: List[str] = []
  seen = set()

  def _add_term(term: str) -> None:
    lt = term.lower()
    if lt and lt not in _STOPWORDS and lt not in seen and not lt.isdigit() and len(lt) >= 3:
      seen.add(lt)
      query_tokens.append(term)

  for chunk_txt in (title_clean, body_clean):
    for w in _EN_WORD_RE.findall(chunk_txt):
      _add_term(w)
      if len(query_tokens) >= 4:
        break
    if len(query_tokens) >= 4:
      break

  ar_hits = 0
  for chunk_txt in (title_clean, body_clean):
    for ar_kw, en_map in _AR_TO_EN_TOPIC_HINTS.items():
      if ar_kw in chunk_txt:
        for tok in en_map.split():
          _add_term(tok)
        ar_hits += 1
        if ar_hits >= 3 or len(query_tokens) >= 6:
          break
    if ar_hits >= 3 or len(query_tokens) >= 6:
      break

  if query_tokens:
    if mode_key == "cinema" and len(query_tokens) <= 3:
      query_tokens.append("cinematic")
    elif mode_key == "cartoon" and len(query_tokens) <= 3:
      query_tokens.append("illustration")
    return " ".join(query_tokens[:5])
  return _MODE_FALLBACK_QUERIES.get(mode_key, "editorial topic photography")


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
  body_sents = sentences[:4] if sentences else bullets[:4]
  body = " ".join(s.rstrip(".") + "." for s in body_sents if s.strip())
  if is_ar:
    if slide_idx == 1 and mode_key in ("shorts", "tips"):
      lead = slide_title if ("؟" in slide_title or "?" in slide_title) else f"هل كنت تعلم أن {slide_title} يصنع كل هذا الفارق؟"
    elif mode_key == "cinema":
      lead = f"في قلب {slide_title} تبدأ القصة:" if slide_idx == 1 else (f"ومع تصاعد التفاصيل حول {slide_title}:" if slide_idx < total_slides else f"وفي المشهد الختامي تتضح حقيقة {slide_title}:")
    elif mode_key == "cartoon":
      lead = f"تبدأ حكايتنا مع {slide_title}!" if slide_idx == 1 else (f"ثم اكتشف الأبطال فكرة {slide_title}:" if slide_idx < total_slides else f"وكانت النتيجة المدهشة في {slide_title}:")
    elif mode_key == "shorts":
      lead = f"النقطة الحاسمة هنا:" if slide_idx < total_slides else f"والخلاصة العملية:"
    elif slide_idx == 1:
      lead = f"لماذا يغيّر فهم {slide_title} نظرتنا بالكامل؟" if mode_key == "educational" else f"دعنا نبدأ من الجوهر حول {slide_title}."
    elif slide_idx == total_slides:
      lead = f"وفي خلاصة ما توصلنا إليه حول {slide_title}:"
    elif mode_key == "tips":
      lead = f"القاعدة العملية هنا:"
    else:
      lead = f"والآن دعنا نغوص أعمق في {slide_title}:"
    tip_tail = f" {pro_tip}" if (pro_tip and mode_key in ("shorts", "cinema")) else (f" الخلاصة المهمة: {pro_tip}" if (pro_tip and pro_tip not in body) else "")
    return f"{lead} {body}{tip_tail}".strip()

  if slide_idx == 1 and mode_key in ("shorts", "tips"):
    lead = slide_title if "?" in slide_title else f"Why {slide_title} changes everything:"
  elif mode_key == "cinema":
    lead = f"It begins with {slide_title}." if slide_idx == 1 else (f"As the story of {slide_title} unfolds," if slide_idx < total_slides else f"In the end, {slide_title} reveals its meaning:")
  elif mode_key == "cartoon":
    lead = f"Our story opens on {slide_title}!" if slide_idx == 1 else (f"Next in the adventure, {slide_title}!" if slide_idx < total_slides else f"And that is how {slide_title} saved the day:")
  elif mode_key == "shorts":
    lead = f"Here is the fast key to {slide_title}:" if slide_idx < total_slides else f"The real takeaway on {slide_title}:"
  elif slide_idx == 1:
    lead = f"What makes {slide_title} so essential?" if mode_key == "educational" else f"Let's break down {slide_title}."
  elif slide_idx == total_slides:
    lead = f"To wrap up {slide_title}:"
  elif mode_key == "tips":
    lead = f"Action rule for {slide_title}:"
  else:
    lead = f"Now look closely at {slide_title}:"
  tip_tail = f" {pro_tip}" if (pro_tip and mode_key in ("shorts", "cinema")) else (f" Key takeaway: {pro_tip}" if pro_tip else "")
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


_MODE_IDEA_PILLARS_AR = {
    "shorts": [
        ("المشكلة أو المفاجأة", "الحقيقة السريعة حول الفكرة بدون مقدمات مملة."),
        ("الخطوة الحاسمة", "القاعدة العملية التي تصنع الفارق فوراً."),
        ("النتيجة والتطبيق", "احفظ هذا الأسلوب وابدأ تطبيقه الآن."),
    ],
    "cinema": [
        ("المشهد الافتتاحي والخلفيّة", "البداية والمشهد المكاني الذي يمهّد للقصة."),
        ("نقطة التحوّل والصراع", "كيف تغيّر المسار وتصاعدت الأحداث."),
        ("الذروة والدروس الخالدة", "المعنى الأعمق والأثر الذي بقي عبر الزمن."),
    ],
    "cartoon": [
        ("بداية المغامرة", "تعرّف على الأبطال والتحدي الذي واجههم."),
        ("التفكير والحل الذكي", "حوار مرح وتجربة خطوة جديدة لحل المشكلة."),
        ("العبرة والنهاية السعيدة", "النجاح بالتعاون وتعلّم الدرس بطريقة ممتعة."),
    ],
    "tips": [
        ("الخطأ الشائع", "ما يقع فيه الأغلب وكيف تكتشفه بسرعة."),
        ("الطريقة الأذكى", "البديل العملي المختصر الذي يوفر وقتك."),
        ("قاعدة التنفيذ اليومي", "خطوة صغيرة تضمن استمرار النتيجة."),
    ],
}

_MODE_IDEA_PILLARS_EN = {
    "shorts": [
        ("The Surprising Hook", "What most people miss right at the start."),
        ("The Fast Breakthrough", "The single crisp rule that drives real results."),
        ("Action Payoff", "Put this insight to work today."),
    ],
    "cinema": [
        ("Opening Atmosphere", "Setting the stage and the central human stakes."),
        ("The Turning Point", "Conflict, discovery, and pivotal transformation."),
        ("Climax & Legacy", "The lasting resolution that changed the story."),
    ],
    "cartoon": [
        ("Story Opening", "Meet the characters and the playful challenge ahead."),
        ("Clever Discovery", "A lively dialogue reveals the smarter solution."),
        ("Warm Moral", "Celebrating curiosity, teamwork, and a clear takeaway."),
    ],
    "tips": [
        ("Common Mistake", "Spot the subtle habit holding progress back."),
        ("The Better System", "Apply a clear, repeatable practical rule instead."),
        ("Quick Win Rule", "Start immediately with one measurable change."),
    ],
}


def _build_idea_document(
    user_idea: str,
    target_videos: int,
    is_ar: bool,
    title: str,
    single_video: bool = False,
    mode_key: str = "course",
) -> ParsedDocument:
  """Expand a short user idea into structured mode-appropriate sections grounded in the topic."""
  raw = (user_idea or title or "Topic Overview").strip()
  parts = [p.strip() for p in re.split(r"[\n،,;]+", raw) if p.strip()]
  topic_head = parts[0] if parts else raw
  n_eps = 1 if single_video else max(1, int(target_videos or 1))
  pillars_ar = _MODE_IDEA_PILLARS_AR.get(mode_key) or [
      ("المفهوم الأساسي ولماذا يهمنا", "الفكرة المحورية وكيف ترتبط بالتطبيق العملي."),
      ("الآلية والخطوات العملية", "كيف تعمل خطوة بخطوة بوضوح وتنظيم."),
      ("تطبيقات وأمثلة واقعية", "مثال ملموس يوضح الأثر الحقيقي في الواقع."),
      ("الخلاصة وأهم القواعد", "أبرز نقاط التركيز لتجنب الأخطاء الشائعة."),
  ]
  pillars_en = _MODE_IDEA_PILLARS_EN.get(mode_key) or [
      ("Core Concept & Why It Matters", "Foundational mechanism and practical value."),
      ("How It Works Step by Step", "Structured workflow and key mechanics."),
      ("Real-World Applications", "Concrete examples and applied use cases."),
      ("Key Takeaways & Pitfalls", "What to verify first and avoid in practice."),
  ]
  pillars = pillars_ar if is_ar else pillars_en
  sections: List[DocumentSection] = []
  if single_video and len(parts) > 1:
    for req_txt in parts[:16]:
      sections.append(
          DocumentSection(
              title=req_txt[:80],
              level=2,
              content=f"{req_txt}.",
              bullets=[req_txt],
              pro_tip=req_txt,
              episode_group=1,
          )
      )
  else:
    for ep_i in range(1, n_eps + 1):
      subtopic = parts[(ep_i - 1) % len(parts)] if len(parts) > 1 else (topic_head if n_eps == 1 else f"{topic_head} - {ep_i}")
      for p_title, p_desc in pillars:
        sections.append(
            DocumentSection(
                title=f"{subtopic}: {p_title}",
                level=2,
                content=f"{subtopic}: {p_desc}",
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


def apply_social_microbeat_pacing(slides: List[Dict[str, Any]], mode_key: str, max_beats: int = 6) -> List[Dict[str, Any]]:
  """Split dense Shorts/Tips narrations into fast visual micro-beats with punch_in / snap_zoom hooks."""
  if mode_key not in ("shorts", "tips") or not slides:
    return slides
  out: List[Dict[str, Any]] = []
  for idx, sl in enumerate(slides):
    item = dict(sl)
    if idx == 0:
      item["camera_motion"] = "punch_in"
      item["sfx_cues"] = ["pop"]
      if mode_key == "shorts" and not item.get("shot_type"):
        item["shot_type"] = "reels_kinetic" if not item.get("broll_query") else "broll_fullscreen"
    words = str(item.get("narration") or "").split()
    can_split = (
        len(out) + 1 < max_beats
        and len(words) >= 26
        and item.get("layout") != "dialogue"
        and not item.get("diagram")
    )
    if can_split:
      mid = len(words) // 2
      part1 = " ".join(words[:mid]).strip()
      part2 = " ".join(words[mid:]).strip()
      b1 = list(item.get("bullet_points") or [])
      first_sl = dict(item, narration=part1, bullet_points=b1[:2] or b1)
      second_sl = dict(
          item,
          narration=part2,
          bullet_points=b1[2:] or b1[-1:],
          camera_motion="snap_zoom",
          shot_type="broll_fullscreen" if item.get("broll_query") else "split_screen",
          sfx_cues=["whoosh"],
          mood="pointing" if item.get("mood") == "excited" else "explaining",
      )
      out.extend([first_sl, second_sl])
    else:
      out.append(item)
  if mode_key == "shorts" and len(out) > 2:
    out[-1]["sfx_cues"] = list(dict.fromkeys([*(out[-1].get("sfx_cues") or []), "chime"]))
  return out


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

    single_mode = bool(getattr(request, "single_video", False))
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
            request.user_idea,
            request.target_videos,
            is_ar=is_ar_idea,
            title=request.title,
            single_video=single_mode,
            mode_key=mode_key,
        )

    is_ar = _resolve_output_is_arabic(request.output_language, doc.language)
    ep_groups = segment_document(
        doc,
        target_episodes=1 if single_mode else request.target_videos,
        trial_mode=request.trial_mode,
        max_slides_per_ep=4 if mode_key == "shorts" else 5,
        single_video=single_mode,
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
      req_chars = bool(getattr(request, "enable_characters", True))
      req_av = getattr(request, "avatar_override", None)
      if not req_chars or mode_key == "cinema":
        ep_char = "none"
      elif req_av:
        ep_char = str(req_av)
      else:
        ep_char = primary_cast.character_id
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

        repo = StudioRepository()
        tmpl = repo.get_template("auto", mode_key=mode_key)
        shot_seq = tmpl.default_shot_sequence if tmpl else ("wide_stage", "split_screen")
        shot_type = shot_seq[(s_idx - 1) % len(shot_seq)]
        slide_pfx = list(tmpl.post_fx) if tmpl else ["vignette"]

        diagram_spec = None
        if layout == "steps" and 2 <= len(bullets) <= 5:
          diagram_spec = {
              "diagram_type": "flowchart",
              "title": sec.title[:36],
              "items": [{"label": b[:32]} for b in bullets[:4]],
          }
          shot_type = "diagram_focus"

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
            "broll_query": vis_q,
            "layout": layout,
            "character": ep_char,
            "mood": mood,
            "camera_motion": cam,
            "shot_type": shot_type,
            "post_fx": slide_pfx,
            "sfx_cues": ["whoosh", "pop"] if s_idx > 1 else ["chime"],
            "manim_formula": "",
            "diagram": diagram_spec,
            "background_theme": bg_theme,
            "dialogue_turns": dialogue_turns,
        })

      if mode_key in ("shorts", "tips"):
        slides = apply_social_microbeat_pacing(slides, mode_key)

      use_io = (mode_key != "shorts")
      est_dur = estimate_episode_seconds(slides, use_intro_outro=use_io, tts_rate=request.tts_rate)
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

    min_d, max_d = normalize_duration_bounds(request.min_duration_sec, request.max_duration_sec)
    use_io = (mode_key != "shorts")
    if lessons:
      fit_episodes_to_duration_bounds(
          lessons,
          min_duration_sec=min_d,
          max_duration_sec=max_d,
          tts_rate=request.tts_rate,
          use_intro_outro=use_io,
          is_ar=is_ar,
      )

    tmpl_ep = StudioRepository().get_template("auto", mode_key=mode_key)
    plan_dict = normalize_and_validate_plan({
        "schema_version": 2,
        "playlist_title": request.title or doc.title,
        "content_mode": c_mode,
        "mode_key": mode_key,
        "template_id": tmpl_ep.template_id if tmpl_ep else "auto",
        "theme_id": tmpl_ep.theme_id if tmpl_ep else "auto",
        "karaoke_captions": mode_key == "shorts",
        "use_intro_outro": use_io,
        "min_duration_sec": min_d,
        "max_duration_sec": max_d,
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
