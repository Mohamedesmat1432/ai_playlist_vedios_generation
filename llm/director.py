"""Groq API Director: generates structured playlist JSON validated with Pydantic."""

import json
import os
import random
import re
import time

from openai import OpenAI

from engine.events import ProgressCallback, ProgressEvent
from ingest.pdf_ocr import chunk_text
from schemas.plan import CONTENT_MODES, normalize_and_validate_plan, normalize_lessons_list

GROQ_BASE_URL = os.environ.get("GROQ_BASE_URL", "https://api.groq.com/openai/v1")
DEFAULT_GROQ_MODELS = [
    "llama-3.3-70b-versatile",
    "qwen/qwen3.8-27b",
    "openai/gpt-oss-120b",
]
NON_CHAT_MODEL_KEYWORDS = (
    "whisper",
    "tts",
    "orpheus",
    "guard",
    "safeguard",
    "embedding",
    "moderation",
)
RETRYABLE_STATUS_CODES = {408, 409, 429, 500, 502, 503, 504, 529}
AUTH_STATUS_CODES = {401, 403}


def _is_chat_model(model_obj):
  """Return True if a Groq model entry appears to be an active chat LLM."""
  model_id = getattr(model_obj, "id", "")
  if not model_id:
    return False
  if getattr(model_obj, "active", True) is False:
    return False
  lowered = model_id.lower()
  return not any(kw in lowered for kw in NON_CHAT_MODEL_KEYWORDS)


def fetch_groq_chat_models_uncached(api_key, base_url=GROQ_BASE_URL):
  """Fetch active chat model IDs directly from Groq's /models endpoint."""
  if not api_key:
    return [], None
  try:
    client = OpenAI(base_url=base_url, api_key=api_key, timeout=15.0)
    resp = client.models.list()
    data = getattr(resp, "data", None) or []
    ids = [m.id for m in data if _is_chat_model(m)]
    preferred = [
        m for m in ids
        if any(tag in m.lower() for tag in ("70b", "120b", "32b", "27b", "versatile", "qwen", "llama"))
    ]
    others = [m for m in ids if m not in preferred]
    ordered = list(dict.fromkeys(preferred + others))
    return ordered, None
  except Exception as err:
    return [], str(err)


def _extract_status_code(err):
  """Extract HTTP status code from SDK exceptions or formatted error text."""
  status_code = getattr(err, "status_code", None)
  if isinstance(status_code, int):
    return status_code
  response = getattr(err, "response", None)
  resp_code = getattr(response, "status_code", None)
  if isinstance(resp_code, int):
    return resp_code
  match = re.search(r"Error code:\s*(\d{3})\b", str(err))
  return int(match.group(1)) if match else None


def _extract_retry_after(err):
  """Read numeric Retry-After header (seconds) if present, clamped to 60s."""
  response = getattr(err, "response", None)
  headers = getattr(response, "headers", None)
  if not headers:
    return None
  raw_val = headers.get("retry-after") or headers.get("Retry-After")
  if not raw_val:
    return None
  try:
    return max(0.0, min(float(raw_val), 60.0))
  except (TypeError, ValueError):
    return None


def _compute_retry_delay(attempt, err=None, base_delay=2.0, max_delay=32.0):
  """Exponential backoff with jitter, honoring Retry-After when larger."""
  exp_delay = min(base_delay * (2**attempt), max_delay)
  jittered = exp_delay + random.uniform(0.25, 1.25)
  retry_after = _extract_retry_after(err) if err is not None else None
  if retry_after is not None:
    return max(jittered, retry_after)
  return jittered


def _is_retryable_error(err, status_code):
  """Return True for transient overload/rate-limit/network/JSON errors."""
  if status_code in RETRYABLE_STATUS_CODES:
    return True
  if isinstance(err, (json.JSONDecodeError, ValueError, TimeoutError, ConnectionError)):
    return True
  err_name = type(err).__name__
  return err_name in {"APIConnectionError", "APITimeoutError", "RateLimitError", "InternalServerError"}


def _parse_lessons_response(raw, content_mode="كورس احترافي (Course)"):
  """Extract and Pydantic-validate the lessons list from a model JSON response."""
  if not raw or not isinstance(raw, str):
    raise ValueError("Empty response from model")
  s, e = raw.find("{"), raw.rfind("}") + 1
  if s == -1 or e <= s:
    raise ValueError("Response did not contain a valid JSON object")
  payload = json.loads(raw[s:e])
  lessons = payload.get("lessons")
  if not isinstance(lessons, list):
    raise ValueError("JSON response missing 'lessons' list")
  return normalize_lessons_list(lessons, content_mode=content_mode)


def generate_lessons_batch(
    client,
    model_name,
    text_chunk="",
    idx=1,
    total=1,
    fallback_models=None,
    max_retries=5,
    status_callback=None,
    output_language="العربية (شرح عربي كامل)",
    trial_mode=False,
    content_mode="كورس احترافي (Course)",
    user_idea="",
    target_videos=5,
    previous_titles=None,
):
  """Generate structured playlist content via Groq API (content/director JSON only)."""
  mode_cfg = CONTENT_MODES.get(content_mode, CONTENT_MODES["كورس احترافي (Course)"])
  mode_key = mode_cfg["key"]

  if output_language == "العربية (شرح عربي كامل)":
    lang_rule = (
        "1. اجعل جميع العناوين (title و slide_title) والنقاط (bullet_points) والنص الإضافي (pro_tip) والشرح الصوتي (narration) باللغة العربية الفصحى الواضحة والمتناسقة، مع الإبقاء فقط على المصطلحات التقنية الأساسية كما هي عند الحاجة."
    )
  elif output_language == "ثنائي اللغة: عربي + مصطلحات إنجليزية (منهج إنجليزي بشرح عربي)":
    lang_rule = (
        "1. نظام ثنائي اللغة (منهج إنجليزي بشرح عربي):\n"
        "       - احتفظ بأسماء المفاهيم والأكواد والمصطلحات العلمية من المنهج الأصلي بالإنجليزية كما هي (مثل: Middleware Parameters أو Route Model Binding أو Dependency Injection)، واشرح معناها ووظيفتها باللغة العربية بجانبها.\n"
        "       - مثال للشرائح: (title و slide_title بالعربية مع المصطلح الإنجليزي الرئيسي، وbullet_points تبدأ بالمصطلح الإنجليزي متبوعاً بنقطتين : ثم الشرح العربي المختصر، مثل: \"Middleware Parameters: تمرير معاملات ديناميكية للتحكم في الطلب\").\n"
        "       - في حقل (narration): اشرح باللغة العربية الطبيعية السلسة مع نطق المصطلحات الإنجليزية كما هي في المنهج بدون ترجمة حرفية غريبة.\n"
        "       - مهم: افصل أي كلمة عربية عن الكلمة الإنجليزية بمسافة ولا تلصق (الـ أو بـ أو لـ) مباشرة بالكلمة الإنجليزية (اكتب \"تقنية API\" وليس \"الـAPI\")."
    )
  elif output_language == "English":
    lang_rule = (
        "1. Write all titles (title, slide_title), bullet_points, pro_tip, and narration strictly in clear, natural, engaging English."
    )
  else:
    lang_rule = (
        "1. وحّد اللغة تماماً: اكتب العناوين والنقاط والشرح كلها بلغة واحدة متناسقة (تطابق لغة الفكرة أو الملف) دون خلط بين لغة في الشرائح ولغة أخرى في الصوت."
    )

  if mode_key == "cartoon":
    style_instructions = (
        "- حوّل الفكرة أو المادة إلى حلقات قصصية كرتونية ممتعة وشيقة بشخصيات واضحة وأحداث متسلسلة.\n"
        "- اجعل كل شريحة مشهداً قصصياً (slide_title = عنوان المشهد) واختر غالباً layout=\"dialogue\" للحوارات، مع bullet_points من 2 إلى 3 جمل حوارية معبّرة وpro_tip كعبرة المشهد.\n"
        "- اجعل narration بصوت راوٍ دافئ ومشوّق يحكي القصة بتشويق وحركة وتفاعل."
    )
  elif mode_key == "cinema":
    style_instructions = (
        "- صمّم مشاهد فيلم قصصي أو وثائقي سينمائي مترابط المشاهد (بداية مشوقة + تصاعد درامي + ذروة + خاتمة مؤثرة).\n"
        "- اختر layout=\"cinema\" غالباً في المشاهد السينمائية، واجعل visual_query وصفاً سينمائياً دقيقاً بالإنجليزية (مثل \"ancient library dramatic lighting wide shot\" أو \"futuristic city sunset cinematic\").\n"
        "- اجعل bullet_points عبارة عن جمل سردية سينمائية قصيرة (1 إلى 2 جملة معبرة للشاشة)، وnarration سرداً روائياً عميقاً وجذاباً."
    )
  elif mode_key == "tips":
    style_instructions = (
        "- حوّل المحتوى إلى سلسلة نصائح عملية سريعة وعالية القيمة (Actionable Tips).\n"
        "- في كل شريحة ركز على: (المشكلة أو الخطأ الشائع + النصيحة العملية + الأثر أو النتيجة الفورية)، واختر layout مثل \"steps\" أو \"comparison\"، واجعل pro_tip خلاصة ذهبية قابلة للتطبيق فوراً."
    )
  elif mode_key == "shorts":
    style_instructions = (
        "- صمّم فيديوهات قصيرة سريعة الإيقاع مناسبة لـ YouTube Shorts / Reels (30 إلى 50 ثانية لكل فيديو).\n"
        "- ابدأ كل فيديو بخطاف ناري (Hook) في أول 3 ثوانٍ يجذب الانتباه فوراً.\n"
        "- اجعل كل شريحة مختصرة جداً (3 نقاط قصيرة لا تتجاوز كل نقطة 8 كلمات لتناسب شاشة الموبايل)، وpro_tip جملة ختامية قوية."
    )
  elif mode_key == "educational":
    style_instructions = (
        "- صمّم محتوى تعليمياً مبسطاً وممتعاً بأسلوب القصة والتشبيه الذكي.\n"
        "- ابدأ بسؤال مثير للفضول أو موقف من الحياة اليومية، ثم اشرح الفكرة ببساطة وعمق، مع pro_tip يرسخ الفهم."
    )
  else:
    style_instructions = (
        "- صمّم دروس كورس تدريبي احترافي متدرج وعميق.\n"
        "- ابدأ كل درس بخطاف يوضح أهمية الدرس عملياً، ثم اشرح المفاهيم بعمق (لماذا + كيف + مثال تطبيقي)، مع pro_tip احترافي في كل شريحة."
    )

  if trial_mode:
    scope_rule = "أنشئ فيديو واحداً فقط (1 درس/حلقة) مكوناً من 3 إلى 4 شرائح مركزة ومبهرة كنسخة تجريبية."
  elif not text_chunk:
    scope_rule = f"أنشئ قائمة تشغيل متكاملة مكونة من {target_videos} فيديوهات متسلسلة ومتنوعة، في كل فيديو 3 إلى 5 شرائح غنية."
  else:
    scope_rule = "ادمج المفاهيم المترابطة في فيديوهات مركزة (3 إلى 5 شرائح غنية لكل فيديو بدون تكرار أو حشو)."

  source_parts = []
  if user_idea and user_idea.strip():
    source_parts.append(f"وصف الفكرة وتوجيه المستخدم:\n{user_idea.strip()}")
  if previous_titles:
    titles_str = " | ".join(str(t).strip() for t in previous_titles[-8:] if str(t).strip())
    if titles_str:
      source_parts.append(f"عناوين الدروس السابقة (تجنب التكرار واستكمل السياق):\n{titles_str}")
  if text_chunk and text_chunk.strip():
    source_parts.append(f"المحتوى المرجعي (الجزء {idx} من {total}):\n{text_chunk.strip()}")
  combined_source = "\n\n".join(source_parts)

  prompt = f"""
    أنت مخرج ومدير محتوى فيديو إبداعي. مهمتك توليد سيناريو وبيانات قائمة تشغيل فيديو احترافية من نوع: ({content_mode}).
    القواعد الصارمة:
    {lang_rule}
    2. أسلوب وهيكلة المحتوى:
       - {scope_rule}
       {style_instructions}
    3. الشرح الصوتي (narration) والإخراج البصري لكل مشهد:
       - اكتب narration جاهزاً للإلقاء الصوتي الطبيعي بحماس وتشويق، وتجنب العبارات الجامدة المكررة مثل "في هذه الشريحة سنتعرف على...".
       - اكتب السنوات والأرقام بأرقام واضحة (مثل 1995 و 2025) وتجنب الرموز البرمجية غير المنطوقة مثل ($ و @ و -> و => و {{}} و []).
       - لكل شريحة/مشهد أضف حقول الإخراج المحلية التالية:
         * "visual_query": 2 إلى 6 كلمات بحث بالإنجليزية تصف صورة أو مشهداً دقيقاً يعبر عن المحتوى.
         * "layout": ("cards" للنقاط، "steps" للخطوات، "comparison" للمقارنة، "dialogue" للحوار الكرتوني، "cinema" للمشاهد السينمائية).
         * "character": ("teacher" أو "robot" أو "student" أو "hero" أو "none" — ويفضل "none" في وضع cinema).
         * "mood": ("explaining" أو "happy" أو "thinking" أو "excited" أو "pointing").
         * "camera_motion": ("zoom_in" أو "zoom_out" أو "pan_lr" أو "static").
    4. أعد النتيجة بصيغة JSON صالحة 100% فقط، بدون أي نصوص إضافية، بهذا الهيكل:
    {{
      "lessons": [
        {{
          "title": "عنوان الفيديو الجذاب",
          "estimated_duration_seconds": 90,
          "bgm_mood": "{mode_cfg.get('bgm_mood', 'calm')}",
          "slides": [
            {{
              "slide_title": "عنوان الشريحة أو المشهد",
              "bullet_points": ["نقطة مركزة ومباشرة 1", "نقطة 2", "نقطة 3"],
              "pro_tip": "نصيحة عملية أو عبرة المشهد في سطر واحد.",
              "narration": "النص الصوتي المشوّق والطبيعي لهذه الشريحة.",
              "visual_query": "short english scene search query",
              "layout": "{mode_cfg.get('default_layout', 'cards')}",
              "character": "teacher",
              "mood": "explaining",
              "camera_motion": "{mode_cfg.get('default_camera', 'zoom_in')}"
            }}
          ]
        }}
      ]
    }}
    المدخلات:
    {combined_source}
    """

  candidate_models = [model_name] + [
      m for m in (fallback_models or []) if m and m != model_name
  ]
  model_errors = []

  for active_model in candidate_models:
    use_json_mode = True
    model_last_err = None
    for attempt in range(max_retries):
      try:
        request_kwargs = {
            "model": active_model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.45,
            "max_tokens": 4096,
            "timeout": 90.0,
        }
        if use_json_mode:
          request_kwargs["response_format"] = {"type": "json_object"}
        res = client.chat.completions.create(**request_kwargs)
        choices = getattr(res, "choices", None)
        if not choices or not getattr(choices[0], "message", None):
          raise ValueError("Empty choices returned by model")
        raw = choices[0].message.content
        return _parse_lessons_response(raw, content_mode=content_mode)
      except Exception as err:
        model_last_err = err
        status_code = _extract_status_code(err)
        if status_code in AUTH_STATUS_CODES:
          raise RuntimeError(
              f"خطأ في صلاحية مفتاح Groq API ({status_code}) أثناء تحليل الجزء {idx}: {err}"
          )
        if (
            use_json_mode
            and status_code == 400
            and "response_format" in str(err).lower()
        ):
          use_json_mode = False
          continue
        if status_code in {404, 413}:
          break
        if not _is_retryable_error(err, status_code):
          break
        if attempt + 1 < max_retries:
          delay = _compute_retry_delay(attempt, err)
          if status_callback:
            code_label = f" ({status_code})" if status_code else ""
            status_callback(
                f"⏳ ضغط مؤقت على الخادم{code_label} للجزء ({idx}/{total}) على `{active_model}`"
                f" — إعادة المحاولة {attempt + 2}/{max_retries} بعد {delay:.1f}ث..."
            )
          time.sleep(delay)
    if model_last_err is not None:
      model_errors.append(f"[{active_model}] {model_last_err}")

  raise RuntimeError(
      f"تعذر تحليل الجزء {idx} عبر Groq API: " + " | ".join(model_errors)
  )


class GroqDirectorPlanner:
  """Optional AI planner adapter wrapping Groq chat completions under BasePlanner."""

  name = "groq"

  def __init__(
      self,
      api_key: str,
      model_name: str,
      base_url: str = GROQ_BASE_URL,
      fallback_models=None,
      store=None,
      project_key: str | None = None,
      regenerate_plan: bool = False,
  ):
    self.api_key = api_key
    self.model_name = model_name
    self.base_url = base_url
    self.fallback_models = list(fallback_models or [])
    self.store = store
    self.project_key = project_key
    self.regenerate_plan = regenerate_plan

  def plan(self, request, on_progress: ProgressCallback | None = None):
    if not self.api_key:
      raise ValueError("Groq API key is required when using GroqDirectorPlanner.")
    client = OpenAI(base_url=self.base_url, api_key=self.api_key, max_retries=0, timeout=90.0)
    raw_text = (request.source_text or "").strip()
    if not raw_text and request.document is not None:
      raw_text = request.document.raw_text.strip()

    def _warn(msg: str):
      if on_progress:
        on_progress(ProgressEvent(stage="planning", message=msg, level="warning"))

    if not raw_text:
      if on_progress:
        on_progress(ProgressEvent(stage="planning", message="🧠 جاري توليد خطة الفيديوهات عبر Groq API...", progress=0.2))
      all_lessons = generate_lessons_batch(
          client, self.model_name, text_chunk="", idx=1, total=1,
          fallback_models=self.fallback_models, status_callback=_warn,
          output_language=request.output_language, trial_mode=request.trial_mode,
          content_mode=request.content_mode, user_idea=request.user_idea,
          target_videos=1 if request.trial_mode else request.target_videos,
      )
    else:
      chunks = chunk_text(raw_text)
      if request.trial_mode:
        chunks = chunks[:1]
      completed = {}
      if self.store is not None and self.project_key and not self.regenerate_plan and not request.trial_mode:
        completed = self.store.load_completed_chunks(self.project_key, len(chunks))
      all_lessons = []
      for i, ch in enumerate(chunks, 1):
        if i in completed:
          all_lessons.extend(completed[i])
          if on_progress:
            on_progress(
                ProgressEvent(
                    stage="planning",
                    message=f"📂 تم استرجاع الجزء ({i}/{len(chunks)}) المحفوظ مسبقاً...",
                    progress=i / len(chunks),
                )
            )
          continue
        if on_progress:
          on_progress(
              ProgressEvent(
                  stage="planning",
                  message=f"🧠 جاري توليد محتوى الجزء ({i}/{len(chunks)}) عبر Groq API...",
                  progress=(i - 0.5) / len(chunks),
              )
          )
        prev_titles = [ep.get("title", "") for ep in all_lessons]
        batch_lessons = generate_lessons_batch(
            client, self.model_name, text_chunk=ch, idx=i, total=len(chunks),
            fallback_models=self.fallback_models, status_callback=_warn,
            output_language=request.output_language, trial_mode=request.trial_mode,
            content_mode=request.content_mode, user_idea=request.user_idea,
            target_videos=1 if request.trial_mode else request.target_videos,
            previous_titles=prev_titles,
        )
        if request.trial_mode and batch_lessons:
          batch_lessons = [batch_lessons[0]]
        all_lessons.extend(batch_lessons)
        if self.store is not None and self.project_key and not request.trial_mode:
          self.store.save_chunk(self.project_key, len(chunks), i, batch_lessons)
        if on_progress:
          on_progress(
              ProgressEvent(
                  stage="planning",
                  message=f"✅ اكتمل تحليل الجزء ({i}/{len(chunks)})",
                  progress=i / len(chunks),
              )
          )
      if self.store is not None and self.project_key and not request.trial_mode:
        self.store.clear_chunks(self.project_key)

    return normalize_and_validate_plan({
        "schema_version": 1,
        "playlist_title": request.title,
        "content_mode": request.content_mode,
        "planner_used": self.name,
        "source_type": request.source_type,
        "lessons": all_lessons,
    })
