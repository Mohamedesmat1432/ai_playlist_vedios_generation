"""Groq API Director: generates structured playlist JSON validated with Pydantic."""

import json
import os
import random
import re
import time

from openai import OpenAI

from engine.events import ProgressCallback, ProgressEvent
from ingest.pdf_ocr import chunk_text
from llm.prompts import compile_director_prompts
from planning.duration import fit_episodes_to_duration_bounds, normalize_duration_bounds
from planning.rule_planner import apply_social_microbeat_pacing
from schemas.plan import CONTENT_MODES, normalize_and_validate_plan, normalize_lessons_list, resolve_content_mode

GROQ_BASE_URL = os.environ.get("GROQ_BASE_URL", "https://api.groq.com/openai/v1")
OLLAMA_BASE_URL = os.environ.get(
    "OLLAMA_BASE_URL",
    "http://host.docker.internal:11434/v1" if os.path.exists("/.dockerenv") else "http://localhost:11434/v1",
)
OPENAI_BASE_URL = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")
DEFAULT_GROQ_MODELS = [
    "llama-3.3-70b-versatile",
    "qwen/qwen3.8-27b",
    "openai/gpt-oss-120b",
]
DEFAULT_OLLAMA_MODELS = [
    "qwen2.5:1.5b",
    "qwen2.5:7b",
    "llama3.1:8b",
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


def fetch_ollama_models_uncached(base_url: str = OLLAMA_BASE_URL):
  """Discover installed chat models on a local/remote Ollama OpenAI-compatible server."""
  try:
    client = OpenAI(base_url=base_url, api_key="ollama", timeout=4.0)
    resp = client.models.list()
    data = getattr(resp, "data", None) or []
    ids = [m.id for m in data if _is_chat_model(m)]
    return list(dict.fromkeys(ids)), None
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
    min_duration_sec=None,
    max_duration_sec=None,
    single_video=False,
    canvas_size=(1280, 720),
    enable_characters=True,
    avatar_override=None,
):
  """Generate structured playlist content via mode-, aspect-, and setting-adaptive prompts."""
  resolved_mode, _mode_cfg = resolve_content_mode(content_mode)
  content_mode = resolved_mode
  system_prompt, prompt = compile_director_prompts(
      content_mode=content_mode,
      output_language=output_language,
      text_chunk=text_chunk,
      idx=idx,
      total=total,
      user_idea=user_idea,
      target_videos=target_videos,
      trial_mode=trial_mode,
      single_video=single_video,
      previous_titles=previous_titles,
      min_duration_sec=min_duration_sec,
      max_duration_sec=max_duration_sec,
      canvas_size=canvas_size,
      enable_characters=enable_characters,
      avatar_override=avatar_override,
  )

  candidate_models = [model_name] + [
      m for m in (fallback_models or []) if m and m != model_name
  ]
  model_errors = []

  for active_model in candidate_models:
    use_json_mode = True
    req_max_tokens = 8192
    model_last_err = None
    for attempt in range(max_retries):
      try:
        request_kwargs = {
            "model": active_model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt},
            ],
            "temperature": 0.55,
            "max_tokens": req_max_tokens,
            "timeout": 90.0,
        }
        if use_json_mode:
          request_kwargs["response_format"] = {"type": "json_object"}
        res = client.chat.completions.create(**request_kwargs)
        choices = getattr(res, "choices", None)
        if not choices or not getattr(choices[0], "message", None):
          raise ValueError("Empty choices returned by model")
        raw = choices[0].message.content
        lessons = _parse_lessons_response(raw, content_mode=content_mode)
        for ep in lessons:
          for s_i, sl in enumerate(ep.get("slides") or [], 1):
            if not sl.get("broll_query") and sl.get("visual_query"):
              sl["broll_query"] = sl["visual_query"]
            if sl.get("shot_type") in ("", "auto") and s_i % 3 == 1 and sl.get("broll_query"):
              sl["shot_type"] = "broll_fullscreen"
        return lessons
      except Exception as err:
        model_last_err = err
        status_code = _extract_status_code(err)
        if status_code in AUTH_STATUS_CODES:
          raise RuntimeError(
              f"خطأ في صلاحية مفتاح Groq API ({status_code}) أثناء تحليل الجزء {idx}: {err}"
          )
        if req_max_tokens > 4096 and status_code == 400 and "max_tokens" in str(err).lower():
          req_max_tokens = 4096
          continue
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
  """Multi-provider AI Director supporting Groq, local Ollama, and any OpenAI-compatible API."""

  name = "groq"

  def __init__(
      self,
      api_key: str = "",
      model_name: str = "",
      base_url: str = GROQ_BASE_URL,
      fallback_models=None,
      store=None,
      project_key: str | None = None,
      regenerate_plan: bool = False,
      provider: str | None = None,
  ):
    inferred_prov = (
        str(provider).strip().lower()
        if provider
        else ("ollama" if ("11434" in str(base_url) or "ollama" in str(base_url).lower()) else "groq")
    )
    self.provider = inferred_prov
    self.name = inferred_prov if inferred_prov in ("ollama", "openai") else "groq"
    self.api_key = (api_key or "").strip() or ("ollama" if inferred_prov == "ollama" else "")
    self.model_name = (model_name or "").strip() or (
        DEFAULT_OLLAMA_MODELS[0] if inferred_prov == "ollama" else DEFAULT_GROQ_MODELS[0]
    )
    self.base_url = base_url
    self.fallback_models = list(fallback_models or [])
    self.store = store
    self.project_key = project_key
    self.regenerate_plan = regenerate_plan

  def plan(self, request, on_progress: ProgressCallback | None = None):
    if not self.api_key and self.provider != "ollama":
      raise ValueError(f"{self.provider.capitalize()} API key is required when using {type(self).__name__}.")
    client = OpenAI(base_url=self.base_url, api_key=self.api_key or "ollama", max_retries=0, timeout=90.0)
    raw_text = (request.source_text or "").strip()
    if not raw_text and request.document is not None:
      raw_text = request.document.raw_text.strip()

    def _warn(msg: str):
      if on_progress:
        on_progress(ProgressEvent(stage="planning", message=msg, level="warning"))

    single_mode = bool(getattr(request, "single_video", False))
    if not raw_text:
      if on_progress:
        on_progress(ProgressEvent(stage="planning", message="🧠 جاري توليد خطة الفيديوهات عبر Groq API...", progress=0.2))
      all_lessons = generate_lessons_batch(
          client, self.model_name, text_chunk="", idx=1, total=1,
          fallback_models=self.fallback_models, status_callback=_warn,
          output_language=request.output_language, trial_mode=request.trial_mode,
          content_mode=request.content_mode, user_idea=request.user_idea,
          target_videos=1 if (request.trial_mode or single_mode) else request.target_videos,
          min_duration_sec=getattr(request, "min_duration_sec", None),
          max_duration_sec=getattr(request, "max_duration_sec", None),
          single_video=single_mode,
          canvas_size=getattr(request, "canvas_size", (1280, 720)),
          enable_characters=bool(getattr(request, "enable_characters", True)),
          avatar_override=getattr(request, "avatar_override", None),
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
            target_videos=1 if (request.trial_mode or single_mode) else request.target_videos,
            previous_titles=prev_titles,
            min_duration_sec=getattr(request, "min_duration_sec", None),
            max_duration_sec=getattr(request, "max_duration_sec", None),
            single_video=single_mode,
            canvas_size=getattr(request, "canvas_size", (1280, 720)),
            enable_characters=bool(getattr(request, "enable_characters", True)),
            avatar_override=getattr(request, "avatar_override", None),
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

    if single_mode and all_lessons:
      merged_slides = []
      for ep in all_lessons:
        merged_slides.extend(ep.get("slides") or [])
      first_ep = all_lessons[0]
      all_lessons = [{
          "lesson_number": 1,
          "title": str(request.title or first_ep.get("title") or "Full Video"),
          "estimated_duration_seconds": sum(int(ep.get("estimated_duration_seconds") or 60) for ep in all_lessons),
          "bgm_mood": first_ep.get("bgm_mood", "calm"),
          "slides": merged_slides[:24],
      }]

    resolved_mode, mode_cfg = resolve_content_mode(request.content_mode)
    mode_key = mode_cfg["key"]
    use_io = (mode_key != "shorts")
    if all_lessons:
      if mode_key in ("shorts", "tips"):
        for ep in all_lessons:
          ep["slides"] = apply_social_microbeat_pacing(ep.get("slides") or [], mode_key)

    min_d, max_d = normalize_duration_bounds(
        getattr(request, "min_duration_sec", None),
        getattr(request, "max_duration_sec", None),
    )
    if all_lessons and (min_d is not None or max_d is not None):
      is_ar = "English" not in str(request.output_language or "")
      fit_episodes_to_duration_bounds(
          all_lessons,
          min_duration_sec=min_d,
          max_duration_sec=max_d,
          tts_rate=getattr(request, "tts_rate", "+0%"),
          use_intro_outro=use_io,
          is_ar=is_ar,
      )

    from assets.repo import StudioRepository

    tmpl_ep = StudioRepository().get_template("auto", mode_key=mode_key)
    return normalize_and_validate_plan({
        "schema_version": 2,
        "playlist_title": request.title,
        "content_mode": resolved_mode,
        "mode_key": mode_key,
        "template_id": tmpl_ep.template_id if tmpl_ep else "auto",
        "theme_id": tmpl_ep.theme_id if tmpl_ep else "auto",
        "karaoke_captions": mode_key == "shorts",
        "use_intro_outro": use_io,
        "min_duration_sec": min_d,
        "max_duration_sec": max_d,
        "planner_used": self.name,
        "source_type": request.source_type,
        "lessons": all_lessons,
    })


AIDirectorPlanner = GroqDirectorPlanner


def create_director_planner(
    provider: str = "groq",
    api_key: str = "",
    model_name: str = "",
    base_url: str = "",
    fallback_models=None,
    store=None,
    project_key: str | None = None,
    regenerate_plan: bool = False,
):
  """Instantiate a configured multi-provider AI director planner (groq | ollama | openai)."""
  prov = str(provider or "groq").strip().lower()
  if prov == "ollama":
    resolved_key = (api_key or "").strip() or "ollama"
    resolved_model = (model_name or "").strip() or os.environ.get("OLLAMA_MODEL", "").strip() or DEFAULT_OLLAMA_MODELS[0]
    resolved_url = (base_url or "").strip() or OLLAMA_BASE_URL
    fallbacks = DEFAULT_OLLAMA_MODELS if fallback_models is None else fallback_models
  elif prov == "openai":
    resolved_key = (api_key or "").strip() or os.environ.get("OPENAI_API_KEY", "").strip()
    if not resolved_key:
      raise ValueError("OPENAI_API_KEY is required for planner='openai'.")
    resolved_model = (model_name or "").strip() or os.environ.get("OPENAI_MODEL", "").strip() or "gpt-4o-mini"
    resolved_url = (base_url or "").strip() or OPENAI_BASE_URL
    fallbacks = [] if fallback_models is None else fallback_models
  elif prov == "groq":
    resolved_key = (api_key or "").strip() or os.environ.get("GROQ_API_KEY", "").strip()
    if not resolved_key:
      raise ValueError("GROQ_API_KEY is required for planner='groq'.")
    resolved_model = (model_name or "").strip() or os.environ.get("GROQ_MODEL", "").strip() or DEFAULT_GROQ_MODELS[0]
    resolved_url = (base_url or "").strip() or GROQ_BASE_URL
    fallbacks = DEFAULT_GROQ_MODELS if fallback_models is None else fallback_models
  else:
    raise ValueError(f"Unsupported AI planner provider: '{provider}'")

  return GroqDirectorPlanner(
      api_key=resolved_key,
      model_name=resolved_model,
      base_url=resolved_url,
      fallback_models=fallbacks,
      store=store,
      project_key=project_key,
      regenerate_plan=regenerate_plan,
      provider=prov,
  )
