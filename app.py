"""Turbo AI Video Playlist Studio — Modular Streamlit UI."""

import asyncio
import hashlib
import html
import json
import os
import re

import streamlit as st

from assets.pack_manager import PackManager, ensure_starter_repo_assets
from assets.providers.base import LICENSE_POLICIES
from assets.repo import StudioRepository
from audio.tts_router import (
    TTS_ENGINES,
    UNIFIED_VOICE_OPTIONS,
    detect_available_tts_engines,
    generate_tts,
)
from config import IMAGE_CACHE_DIR, OUTPUT_BASE_DIR
from db.store import get_store
from engine.events import ProgressEvent, StreamlitProgressAdapter
from engine.jobs import JobManager
from ingest.document_parser import parse_markdown_or_text, parse_pdf_bytes
from ingest.pdf_ocr import extract_pdf_figures
from llm.director import (
    DEFAULT_GROQ_MODELS,
    DEFAULT_OLLAMA_MODELS,
    GROQ_BASE_URL,
    OLLAMA_BASE_URL,
    OPENAI_BASE_URL,
    GroqDirectorPlanner,
    fetch_groq_chat_models_uncached,
    fetch_ollama_models_uncached,
)
from planning import PlanRequest, RuleBasedPlanner
from schemas.plan import ASPECT_OPTIONS, CONTENT_MODES, VIDEO_QUALITY_PRESETS, normalize_and_validate_plan
from video.manim_bridge import is_manim_available
from video.master import create_zip_archive
from video.motion_pipe import HAS_OPENCV_PIPE
from video.pipeline import render_playlist_turbo
from visuals.actors_rig import (
    CHAR_LABELS_AR,
    CUSTOM_AVATAR_PREFIX,
    DEFAULT_AVATAR_IDS,
    generate_avatar_from_image,
    get_avatar_preview_bytes,
)
from visuals.text_bidi import ensure_fonts
from ui.i18n import t
from ui.st_views import (
    render_asset_hub_tab_st,
    render_brand_kits_sidebar_st,
    render_live_production_console_st,
    render_output_gallery_st,
    render_projects_and_health_tab_st,
    render_storyboard_editor_st,
)
from ui.studio_panels import (
    SOCIAL_CREATOR_PRESETS,
    apply_brand_kit_to_state,
    apply_creator_preset_to_state,
    build_studio_stepper_html,
    build_theme_swatch_html,
    filter_plan_selected_episodes,
    sync_shorts_creative_defaults,
)


@st.cache_data(ttl=300, show_spinner=False)
def fetch_groq_chat_models(api_key, base_url=GROQ_BASE_URL):
  return fetch_groq_chat_models_uncached(api_key, base_url)


@st.cache_data(ttl=60, show_spinner=False)
def fetch_ollama_models(base_url=OLLAMA_BASE_URL):
  return fetch_ollama_models_uncached(base_url)


st.set_page_config(
    page_title="Turbo AI Course Studio",
    page_icon="⚡",
    layout="centered",
    initial_sidebar_state="auto",
)
ensure_fonts()
ensure_starter_repo_assets()
store = get_store()

_pending_nav = st.session_state.pop("_pending_nav", None)
if _pending_nav in ("studio", "hub", "projects"):
  st.session_state["studio_workspace_nav"] = _pending_nav

_pending_preset = st.session_state.pop("_pending_preset", None)
if _pending_preset:
  apply_creator_preset_to_state(st.session_state, _pending_preset)
  st.session_state["_last_content_mode"] = st.session_state.get("ui_content_mode")
_pending_brand_kit = st.session_state.pop("_pending_brand_kit", None)
if _pending_brand_kit:
  _bk_repo = StudioRepository()
  _bk_tmpls = ["تلقائي حسب النوع (auto)", *[f"{x.name_ar} ({x.template_id})" for x in _bk_repo.list_templates()]]
  _bk_themes = ["تلقائي حسب القالب (auto)", *[f"{x.name_ar} ({x.theme_id})" for x in _bk_repo.list_themes()]]
  apply_brand_kit_to_state(st.session_state, _pending_brand_kit, tmpl_labels=_bk_tmpls, theme_labels=_bk_themes)
  st.session_state["_last_content_mode"] = st.session_state.get("ui_content_mode")

_is_ui_en = st.session_state.get("ui_lang_sel") == "English"
_ui_dir = "ltr" if _is_ui_en else "rtl"
_ui_align = "left" if _is_ui_en else "right"

st.markdown(
    f"""
    <style>
    /* Keep Streamlit's outer shell/sidebar positioning native so collapse/drawer animations never break,
       and apply RTL/LTR cleanly based on the active Studio language. */
    [data-testid="stMainBlockContainer"],
    .main .block-container,
    [data-testid="stSidebarContent"],
    [data-testid="stSidebarUserContent"] {{
        direction: {_ui_dir};
        text-align: {_ui_align};
    }}
    [data-testid="stMarkdownContainer"],
    [data-testid="stWidgetLabel"],
    [data-testid="stCaptionContainer"],
    [data-testid="stHeading"],
    [data-testid="stCheckbox"] label,
    [data-testid="stRadio"] label,
    [data-testid="stExpander"] summary,
    [data-testid="stAlert"] > div {{
        direction: {_ui_dir};
        text-align: {_ui_align};
    }}
    [data-testid="stAlert"] > div {{
        gap: 0.65rem;
    }}
    /* Keep code, JSON, API secrets, and slider track mechanics LTR */
    pre, code, [data-testid="stJson"], [data-testid="stCode"],
    input[type="password"] {{
        direction: ltr !important;
        text-align: left !important;
    }}
    [data-testid="stSlider"] [data-baseweb="slider"] {{
        direction: ltr;
    }}
    /* Inputs, selects, and uploaders in active direction */
    input:not([type="password"]), textarea {{
        direction: {_ui_dir};
        text-align: {_ui_align};
        unicode-bidi: plaintext;
    }}
    [data-testid="stSelectbox"] [data-baseweb="select"] > div {{
        direction: {_ui_dir};
        text-align: {_ui_align};
    }}
    [data-testid="stFileUploader"] section {{
        direction: {_ui_dir};
        text-align: {_ui_align};
        padding: 0.9rem;
    }}
    [data-testid="stRadio"] > div[role="radiogroup"] {{
        display: flex;
        flex-wrap: wrap;
        gap: 0.5rem 1rem;
    }}
    [data-testid="stTabs"] [role="tablist"] {{
        direction: {_ui_dir};
        flex-wrap: wrap;
        gap: 0.25rem;
    }}
    /* Container framing */
    [data-testid="stMainBlockContainer"],
    .main .block-container {{
        max-width: 1040px;
        margin: 0 auto;
        padding: 1.4rem 1.25rem 3rem 1.25rem;
    }}
    /* Modern Glassmorphic Creator Hero Banner */
    .studio-hero {{
        background: linear-gradient(135deg, rgba(14, 165, 233, 0.14) 0%, rgba(168, 85, 247, 0.10) 55%, var(--secondary-background-color) 100%);
        border: 1px solid rgba(56, 189, 248, 0.28);
        box-shadow: 0 8px 28px rgba(0, 0, 0, 0.12);
        border-radius: 16px;
        padding: 1.2rem 1.35rem;
        margin-bottom: 1rem;
    }}
    .studio-hero h1 {{
        margin: 0 0 0.4rem 0;
        font-size: 1.68rem;
        line-height: 1.35;
    }}
    .studio-hero p {{
        margin: 0;
        opacity: 0.9;
        font-size: 0.96rem;
        line-height: 1.6;
    }}
    .studio-badges {{
        display: flex;
        flex-wrap: wrap;
        gap: 0.45rem;
        margin-top: 0.75rem;
    }}
    .studio-badge {{
        display: inline-flex;
        align-items: center;
        padding: 0.26rem 0.7rem;
        border-radius: 999px;
        font-size: 0.8rem;
        font-weight: 600;
        border: 1px solid rgba(56, 189, 248, 0.28);
        background: var(--background-color);
    }}
    /* Media & Buttons */
    .stApp video, .stApp audio, .stApp img {{
        max-width: 100%;
        height: auto;
        border-radius: 10px;
    }}
    .stButton > button, .stDownloadButton > button {{
        border-radius: 10px;
        font-weight: 600;
        min-height: 2.75rem;
        transition: transform 0.12s ease;
    }}
    .stButton > button:hover {{
        transform: translateY(-1px);
    }}
    /* Mobile Responsive Rules */
    @media (max-width: 768px) {{
        html, body, .stApp {{
            overflow-x: hidden;
        }}
        [data-testid="stMainBlockContainer"],
        .main .block-container {{
            padding: 0.75rem 0.75rem 2.5rem 0.75rem !important;
        }}
        .studio-hero {{
            padding: 0.9rem 1rem;
            border-radius: 12px;
        }}
        .studio-hero h1 {{
            font-size: 1.28rem !important;
        }}
        .studio-hero p {{
            font-size: 0.88rem;
        }}
        [data-testid="stHorizontalBlock"] {{
            flex-direction: column !important;
            gap: 0.65rem !important;
        }}
        [data-testid="stHorizontalBlock"] > [data-testid="stColumn"],
        [data-testid="stHorizontalBlock"] > [data-testid="column"] {{
            width: 100% !important;
            min-width: 100% !important;
            flex: 1 1 100% !important;
        }}
        [data-testid="stRadio"] > div[role="radiogroup"] {{
            flex-direction: column;
            align-items: flex-start;
        }}
        .stButton > button, .stDownloadButton > button {{
            width: 100% !important;
        }}
    }}
    </style>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
  ui_lang_choice = st.radio("🌐 واجهة الاستوديو / UI:", ["العربية", "English"], horizontal=True, key="ui_lang_sel")
  ui_lang = "en" if ui_lang_choice == "English" else "ar"
  st.header(t("sidebar_header", ui_lang))
  with st.expander("🧠 التخطيط والذكاء الاصطناعي واللغة", expanded=True):
    _env_groq = os.environ.get("GROQ_API_KEY", "").strip()
    _has_valid_groq = bool(_env_groq and _env_groq != "your_groq_api_key_here")
    _has_valid_openai = bool(os.environ.get("OPENAI_API_KEY", "").strip())
    _default_planner_idx = 2 if _has_valid_groq else (3 if _has_valid_openai else 0)
    planner_label = st.selectbox(
        "محرك التخطيط وتوليد السيناريو:",
        [
            "محلي حتمي بدون مفتاح API (Rule-Based)",
            "Ollama محلي مجاني (بدون إنترنت / بدون API Key)",
            "Groq AI Director (يتطلب مفتاح API)",
            "OpenAI / Endpoint مخصص (يتطلب مفتاح API)",
        ],
        index=_default_planner_idx,
    )
    use_groq_planner = planner_label.startswith("Groq")
    use_ollama_planner = planner_label.startswith("Ollama")
    use_openai_planner = planner_label.startswith("OpenAI")
    active_llm_provider = (
        "groq" if use_groq_planner else ("ollama" if use_ollama_planner else ("openai" if use_openai_planner else "rule"))
    )

    api_key = ""
    llm_base_url = GROQ_BASE_URL
    model_name = DEFAULT_GROQ_MODELS[0]
    model_choices = DEFAULT_GROQ_MODELS
    enable_model_fallback = True
    if use_groq_planner:
      api_key = st.text_input(
          "مفتاح Groq API:",
          value=os.environ.get("GROQ_API_KEY", ""),
          type="password",
      ).strip()
      live_models, models_err = (
          fetch_groq_chat_models(api_key, GROQ_BASE_URL) if api_key else ([], None)
      )
      if api_key and st.button("🔄 تحديث نماذج Groq المتاحة"):
        fetch_groq_chat_models.clear()
        live_models, models_err = fetch_groq_chat_models(api_key, GROQ_BASE_URL)
      if models_err:
        st.warning(f"تعذر جلب النماذج تلقائياً من Groq: {models_err}")
      model_choices = live_models or DEFAULT_GROQ_MODELS
      selected_model = st.selectbox("نموذج Groq (يتم جلبه تلقائياً من حسابك):", model_choices)
      custom_model = st.text_input(
          "نموذج Groq مخصص (اختياري):",
          value=os.environ.get("GROQ_MODEL", ""),
          placeholder="مثال: qwen/qwen3.8-27b",
      )
      model_name = custom_model.strip() or selected_model
      enable_model_fallback = st.checkbox(
          "التبديل التلقائي لنموذج بديل عند ضغط الخادم أو عدم التوفر", value=True
      )
    elif use_ollama_planner:
      llm_base_url = st.text_input("رابط Ollama OpenAI Endpoint:", value=OLLAMA_BASE_URL).strip() or OLLAMA_BASE_URL
      api_key = "ollama"
      ol_models, ol_err = fetch_ollama_models(llm_base_url)
      if st.button("🔄 فحص نماذج Ollama المحلية"):
        fetch_ollama_models.clear()
        ol_models, ol_err = fetch_ollama_models(llm_base_url)
      if ol_err:
        st.caption(f"⚠️ تعذر الاتصال بـ Ollama على `{llm_base_url}` ({ol_err})")
      model_choices = ol_models or DEFAULT_OLLAMA_MODELS
      selected_model = st.selectbox("نموذج Ollama المحلي:", model_choices)
      custom_model = st.text_input("أو اكتب اسم نموذج Ollama:", value="", placeholder="مثال: qwen2.5:1.5b")
      model_name = custom_model.strip() or selected_model
      st.caption("✅ Ollama يعمل محلياً مجاناً بدون مفتاح API.")
    elif use_openai_planner:
      llm_base_url = st.text_input("Base URL (OpenAI / OpenRouter / vLLM):", value=OPENAI_BASE_URL).strip() or OPENAI_BASE_URL
      api_key = st.text_input("API Key:", value=os.environ.get("OPENAI_API_KEY", ""), type="password").strip()
      model_name = st.text_input("اسم النموذج:", value=os.environ.get("OPENAI_MODEL", "gpt-4o-mini")).strip() or "gpt-4o-mini"
      model_choices = [model_name]
    else:
      st.caption("✅ وضع التخطيط المحلي يعمل 100% بدون إنترنت أو مفاتيح API.")
    ocr_lang = st.selectbox("لغة القراءة الضوئية (OCR):", ["ara+eng", "ara", "eng"])
    output_language = st.selectbox(
        "لغة الشرح والخطوط في الفيديو:",
        [
            "ثنائي اللغة: عربي + مصطلحات إنجليزية (منهج إنجليزي بشرح عربي)",
            "العربية (شرح عربي كامل)",
            "تلقائي (حسب لغة الملف الأصلي)",
            "English",
        ],
    )

  with st.expander("🎙️ الصوت وجودة الفيديو", expanded=True):
    tts_avail = detect_available_tts_engines()
    tts_engine_label = st.selectbox("محرك النطق (TTS):", list(TTS_ENGINES.keys()), index=0)
    tts_engine = TTS_ENGINES[tts_engine_label]
    if tts_engine != "edge" and not tts_avail.get(tts_engine):
      st.caption(f"ℹ️ نموذج `{tts_engine}` المحلي غير موجود بعد — سيتم التحويل تلقائياً إلى `edge-tts`.")

    selected_voice_label = st.selectbox(
        "المعلق الصوتي (للعربي والإنجليزي):",
        list(UNIFIED_VOICE_OPTIONS.keys()),
        index=0,
        key="ui_voice_sel",
    )
    selected_voice = UNIFIED_VOICE_OPTIONS[selected_voice_label]
    ar_voice = selected_voice
    en_voice = selected_voice
    dual_voice_tts = False
    st.caption("🎙️ نفس المعلق المختار سينطق العربي والإنجليزي معاً بتناسق واحد.")
    tts_rate = st.selectbox("سرعة المعلق الصوتي:", ["-10%", "+0%", "+10%", "+15%", "+20%"], index=1, key="ui_tts_rate")
    video_quality = st.selectbox("جودة وسرعة تصدير الفيديو:", list(VIDEO_QUALITY_PRESETS.keys()), index=0, key="ui_video_quality")
    if st.button("🔊 تجربة الصوت (عربي + إنجليزي)"):
      try:
        sample_path = os.path.join(IMAGE_CACHE_DIR, "voice_preview.mp3")
        asyncio.run(
            generate_tts(
                "مرحباً بكم، سنتعلم اليوم Middleware Parameters و API Routing خطوة بخطوة.",
                sample_path, ar_voice, en_voice, rate=tts_rate,
                dual_voice=dual_voice_tts, tts_engine=tts_engine,
            )
        )
        with open(sample_path, "rb") as af:
          st.audio(af.read(), format="audio/mp3")
      except Exception as preview_err:
        st.warning(f"تعذر تشغيل معاينة الصوت: {preview_err}")

  with st.expander("🎭 الأفاتار 3D ومقدّم الفيديو (اختيار أو رفع صورتك)", expanded=False):
    st.caption("📁 أفاتارات 3D جاهزة في `assets/actors_3d/` (مع حركة الفم والرمش بالصوت) أو ارفع صورتك:")
    av_cols = st.columns(2)
    for idx_av, cid in enumerate(DEFAULT_AVATAR_IDS):
      with av_cols[idx_av % 2]:
        try:
          st.image(get_avatar_preview_bytes(cid, size=84), caption=f"{CHAR_LABELS_AR.get(cid, cid)} ({cid})", width=78)
        except Exception:
          st.caption(f"{CHAR_LABELS_AR.get(cid, cid)} ({cid})")

    avatar_choice_label = st.selectbox(
        "اختر الأفاتار المستخدم في الفيديوهات:",
        [
            "تلقائي حسب نوع الفيديو",
            "المعلّم 3D بشري (teacher)",
            "المقدّمة 3D بشرية (presenter_f)",
            "الراوي 3D بشري (hero)",
            "المتعلّم 3D بشري (student)",
            "المساعد الذكي (robot)",
            "صورتي الشخصية (رفع صورة → توليد أفاتار)",
        ],
        index=0,
    )
    avatar_override = None
    _choice_map = {
        "المعلّم 3D بشري (teacher)": "teacher",
        "المقدّمة 3D بشرية (presenter_f)": "presenter_f",
        "الراوي 3D بشري (hero)": "hero",
        "المتعلّم 3D بشري (student)": "student",
        "المساعد الذكي (robot)": "robot",
    }
    if avatar_choice_label in _choice_map:
      avatar_override = _choice_map[avatar_choice_label]
    elif avatar_choice_label.startswith("صورتي"):
      avatar_upload = st.file_uploader(
          "ارفع صورتك الشخصية (PNG / JPG / WebP):",
          type=["png", "jpg", "jpeg", "webp"],
          key="custom_avatar_uploader",
      )
      if avatar_upload is not None:
        try:
          av_bytes = avatar_upload.getvalue()
          av_hash = hashlib.md5(av_bytes).hexdigest()[:12]
          av_dir = os.path.join(OUTPUT_BASE_DIR, "_custom_avatars")
          av_out = os.path.join(av_dir, f"avatar_{av_hash}.png")
          generated_av_path = generate_avatar_from_image(av_bytes, av_out, size=512)
          st.session_state["custom_avatar_path"] = generated_av_path
        except Exception as av_err:
          st.warning(f"⚠️ تعذر توليد الأفاتار من الصورة: {av_err}")
      saved_av = st.session_state.get("custom_avatar_path")
      if saved_av and os.path.exists(saved_av):
        avatar_override = f"{CUSTOM_AVATAR_PREFIX}{saved_av}"
        st.image(get_avatar_preview_bytes(avatar_override, size=110), caption="✅ الأفاتار المولّد لك (يتفاعل مع الصوت)", width=105)
      else:
        st.info("⬆️ ارفع صورة شخصية واضحة ليتم قص الوجه وتوليد أفاتار دائري يظهر أثناء الفيديو.")

    character_mode_label = st.selectbox(
        "متى يظهر الأفاتار أثناء الفيديو؟",
        [
            "تلقائي ذكي (أفاتار 3D متفاعل مع الصوت + صور الموضوع)",
            "إظهار الأفاتار في كل الفيديوهات",
            "إيقاف الأفاتار تماماً (صور ومحتوى فقط)",
        ],
        index=0,
    )

  with st.expander("🎬 خيارات المونتاج والتشغيل", expanded=False):
    use_intro_outro = st.checkbox(
        "إضافة مقدمة (Intro) وخاتمة (Outro) لكل فيديو",
        value=True,
        key="ui_use_intro_outro",
    )
    add_music = st.checkbox("إضافة موسيقى خلفية هادئة (بدون حقوق ملكية)", value=True)
    enable_slide_images = st.checkbox(
        "🖼️ جلب صور توضيحية مجانية للشرائح (بالتوازي مع الصوت + كاش محلي)", value=True
    )
    use_motion_pipe = st.checkbox(
        f"🎬 تحريك الكاميرا والشفاه بالزمن الحقيقي ({'OpenCV مفعّل' if HAS_OPENCV_PIPE else 'وضع FFmpeg السريع'})",
        value=True,
    )
    generate_srt = st.checkbox("توليد ملفات ترجمة نصية (SRT) بجانب الفيديو", value=False, key="ui_generate_srt")
    burn_captions = st.checkbox("🔥 دمج ترجمة تفاعلية على الفيديو (موصى به لـ Shorts)", value=False, key="ui_burn_captions")
    karaoke_captions = st.checkbox("🎤 تلوين الكلمة المنطوقة لحظياً (Karaoke Captions)", value=True, key="ui_karaoke_captions")
    enable_sfx = st.checkbox("🔊 مؤثرات صوتية تلقائية للانتقالات والكروت (SFX)", value=True, key="ui_enable_sfx")
    regenerate_plan = st.checkbox(
        "إعادة توليد خطة المحتوى (تجاهل الخطة المحفوظة)", value=False
    )
    overwrite_videos = st.checkbox("إعادة إنتاج الفيديوهات (استبدال الملفات الموجودة)", value=False)
    run_in_background = st.checkbox("⚙️ تشغيل الإنتاج في الخلفية (Job Queue)", value=True)
    st.caption(
        f"📦 المحركات: SQLite ✅ | OpenCV Pipe {'✅' if HAS_OPENCV_PIPE else '⏳'} | Manim {'✅' if is_manim_available() else 'اختياري'}"
    )

  with st.expander("🎨 القالب والثيم والهوية البصرية", expanded=False):
    _repo = StudioRepository()
    _tmpls = _repo.list_templates()
    _themes = _repo.list_themes()
    tmpl_options = {"تلقائي حسب النوع (auto)": "auto", **{f"{t.name_ar} ({t.template_id})": t.template_id for t in _tmpls}}
    theme_options = {"تلقائي حسب القالب (auto)": "auto", **{f"{th.name_ar} ({th.theme_id})": th.theme_id for th in _themes}}
    selected_tmpl_lbl = st.selectbox("🎨 قالب الإخراج (Template):", list(tmpl_options.keys()), index=0, key="ui_template_sel")
    selected_theme_lbl = st.selectbox("🌈 الثيم وتدرج الألوان (Theme & LUT):", list(theme_options.keys()), index=0, key="ui_theme_sel")
    template_id = tmpl_options[selected_tmpl_lbl]
    theme_id = theme_options[selected_theme_lbl]
    _preview_theme = _repo.get_theme("midnight_studio" if theme_id == "auto" else theme_id)
    if _preview_theme is not None:
      st.markdown(build_theme_swatch_html(_preview_theme), unsafe_allow_html=True)

    watermark_text = st.text_input(
        "🏷️ علامة مائية / حساب القناة (اختياري):",
        value="",
        placeholder="مثال: @MyChannel",
        key="ui_watermark_text",
    ).strip()

    selected_lic_lbl = st.selectbox(
        "⚖️ سياسة التراخيص الافتراضية للأصول:",
        list(LICENSE_POLICIES.keys()),
        index=1,
    )
    license_policy = LICENSE_POLICIES[selected_lic_lbl]
    os.environ["COURSE_ASSET_LICENSE_POLICY"] = license_policy

    pixabay_key_in = st.text_input("مفتاح Pixabay المجاني لـ B-Roll والصور (اختياري):", value=os.environ.get("PIXABAY_API_KEY", ""), type="password")
    if pixabay_key_in.strip():
      os.environ["PIXABAY_API_KEY"] = pixabay_key_in.strip()

    _pm = PackManager(store=store)
    _all_packs = _pm.list_packs()
    _installed_cnt = sum(1 for pk in _all_packs if pk.get("installed"))
    st.caption(f"📦 {t('asset_ready_title', ui_lang)}: **{_installed_cnt} / {len(_all_packs)}** Offline Ready")
    if st.button(t("open_hub_btn", ui_lang), key="sb_jump_hub_btn", use_container_width=True):
      st.session_state["_pending_nav"] = "hub"
      st.rerun()

  render_brand_kits_sidebar_st(
      store,
      {
          "watermark_text": watermark_text,
          "content_mode": st.session_state.get("ui_content_mode", list(CONTENT_MODES.keys())[0]),
          "aspect_choice": st.session_state.get("ui_aspect_choice", list(ASPECT_OPTIONS.keys())[0]),
          "video_quality": video_quality,
          "template_id": template_id,
          "theme_id": theme_id,
          "voice_label": selected_voice_label,
          "tts_rate": tts_rate,
          "burn_captions": burn_captions,
          "karaoke_captions": karaoke_captions,
          "enable_sfx": enable_sfx,
      },
  )

planner_badge = (
    f"Ollama ({model_name})"
    if use_ollama_planner
    else (f"Groq ({model_name})" if use_groq_planner else (f"OpenAI ({model_name})" if use_openai_planner else "محلي حتمي (بدون API)"))
)
st.markdown(
    f"""
    <div class="studio-hero">
        <h1>{html.escape(t("hero_title", ui_lang))}</h1>
        <p>{html.escape(t("hero_sub", ui_lang))}</p>
        <div class="studio-badges">
            <span class="studio-badge">🧠 التخطيط: {html.escape(planner_badge)}</span>
            <span class="studio-badge">🎙️ المعلق: {html.escape(selected_voice_label)}</span>
            <span class="studio-badge">🎞️ الجودة: {html.escape(video_quality)}</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

nav_options = ["studio", "hub", "projects"]
nav_labels = {
    "studio": t("nav_studio", ui_lang),
    "hub": t("nav_hub", ui_lang),
    "projects": t("nav_projects", ui_lang),
}
workspace_key = st.radio(
    "Workspace",
    nav_options,
    format_func=lambda k: nav_labels[k],
    horizontal=True,
    label_visibility="collapsed",
    key="studio_workspace_nav",
)
if workspace_key == "hub":
  render_asset_hub_tab_st(store, license_policy, ui_lang=ui_lang)
  st.stop()
elif workspace_key == "projects":
  render_projects_and_health_tab_st(store, ui_lang=ui_lang)
  st.stop()

stepper_slot = st.empty()
stepper_slot.markdown(build_studio_stepper_html(False, False, False, ui_lang=ui_lang), unsafe_allow_html=True)

with st.container(border=True):
  st.caption(t("presets_caption", ui_lang))
  p_cols = st.columns(len(SOCIAL_CREATOR_PRESETS))
  for p_col, (pid, pspec) in zip(p_cols, SOCIAL_CREATOR_PRESETS.items()):
    with p_col:
      if st.button(pspec["label"], help=pspec["hint"], key=f"preset_btn_{pid}", use_container_width=True):
        st.session_state["_pending_preset"] = pid
        st.rerun()

with st.container(border=True):
  st.subheader(t("sec1_title", ui_lang))
  cfg_col1, cfg_col2 = st.columns(2)
  with cfg_col1:
    content_mode = st.selectbox("🎯 نوع البلاي ليست / المحتوى:", list(CONTENT_MODES.keys()), key="ui_content_mode")
    if sync_shorts_creative_defaults(st.session_state, content_mode):
      st.rerun()
  with cfg_col2:
    aspect_choice = st.selectbox("📐 مقاس وأبعاد الفيديو:", list(ASPECT_OPTIONS.keys()), key="ui_aspect_choice")

  dur_col1, dur_col2 = st.columns(2)
  with dur_col1:
    min_duration_in = st.number_input(
        "⏱️ أقل مدة لكل فيديو (بالثواني — 0 = تلقائي):",
        min_value=0, max_value=1800, value=0, step=10, key="ui_min_duration",
    )
  with dur_col2:
    max_duration_in = st.number_input(
        "⏱️ أقصى مدة لكل فيديو (بالثواني — 0 = تلقائي):",
        min_value=0, max_value=1800, value=0, step=10, key="ui_max_duration",
    )
  min_duration_sec = int(min_duration_in) if int(min_duration_in) > 0 else None
  max_duration_sec = int(max_duration_in) if int(max_duration_in) > 0 else None
  if min_duration_sec is not None and max_duration_sec is not None and min_duration_sec > max_duration_sec:
    st.warning("⚠️ تم تبديل القيم لأن الحد الأدنى أكبر من الحد الأقصى.")
    min_duration_sec, max_duration_sec = max_duration_sec, min_duration_sec

  canvas_size = ASPECT_OPTIONS[aspect_choice] or CONTENT_MODES[content_mode]["default_aspect"]
  _selected_mode_key = CONTENT_MODES[content_mode]["key"]
  if character_mode_label.startswith("إظهار"):
    enable_characters = True
  elif character_mode_label.startswith("إيقاف"):
    enable_characters = False
  else:
    enable_characters = bool(avatar_override) or (_selected_mode_key != "cinema")

  input_mode = st.radio(
      "📥 مصدر المحتوى:",
      [
          "📝 وصف فكرة / موضوع (بدون ملف)",
          "📄 ملف PDF فقط",
          "📄+📝 ملف PDF + وصف وتوجيه إضافي",
      ],
      horizontal=True,
  )

  uploaded_pdf = None
  user_idea = ""
  target_videos = 5

  if input_mode != "📝 وصف فكرة / موضوع (بدون ملف)":
    uploaded_pdf = st.file_uploader("ارفع ملف PDF (كبير أو صغير / نصي أو مصور)", type=["pdf"])

  if input_mode != "📄 ملف PDF فقط":
    user_idea = st.text_area(
        "اكتب وصف الفكرة أو القصة أو التوجيه المطلوب:",
        height=110,
        placeholder="مثال: فيلم قصصي وثائقي عن رحلة ابن بطوطة، أو سلسلة قصص كرتونية للأطفال، أو كورس برمجة...",
    )
    if input_mode == "📝 وصف فكرة / موضوع (بدون ملف)":
      target_videos = st.slider("عدد الفيديوهات المطلوبة في البلاي ليست:", min_value=1, max_value=12, value=5)

has_valid_input = (
    (input_mode == "📝 وصف فكرة / موضوع (بدون ملف)" and bool(user_idea.strip()))
    or (input_mode == "📄 ملف PDF فقط" and uploaded_pdf is not None)
    or (input_mode == "📄+📝 ملف PDF + وصف وتوجيه إضافي" and uploaded_pdf is not None)
)

planner_ready = (active_llm_provider in ("rule", "ollama")) or bool(api_key)

if has_valid_input and planner_ready:
  if uploaded_pdf is not None:
    file_bytes = uploaded_pdf.getvalue()
    raw_base_name = uploaded_pdf.name.rsplit(".", 1)[0]
    src_sig = hashlib.md5(file_bytes).hexdigest()[:10]
  else:
    file_bytes = None
    raw_base_name = user_idea.strip()[:30] or "AI_Playlist"
    src_sig = hashlib.md5(user_idea.strip().encode("utf-8")).hexdigest()[:10]

  mode_key = CONTENT_MODES[content_mode]["key"]
  planner_tag = active_llm_provider
  idea_sig = hashlib.md5(
      f"{planner_tag}:{mode_key}:{output_language}:{canvas_size}:{user_idea.strip()}:{target_videos}:{min_duration_sec}:{max_duration_sec}".encode("utf-8")
  ).hexdigest()[:6]
  clean_name = re.sub(r"[^a-zA-Z0-9_\u0600-\u06FF]", "_", raw_base_name).strip("_") or "AI_Playlist"
  source_cache_key = f"src_{src_sig}_{ocr_lang}"
  project_key = f"{clean_name}_{src_sig}_{idea_sig}"
  project_dir = os.path.join(OUTPUT_BASE_DIR, project_key)
  os.makedirs(project_dir, exist_ok=True)
  plan_path = os.path.join(project_dir, "playlist_plan.json")
  extracted_txt_path = os.path.join(project_dir, "extracted_text.txt")

  # Live SQLite Plan Scene Editor (if a plan already exists for this project)
  db_proj = store.get_project(project_key)
  existing_plan = db_proj.get("plan") if db_proj else None
  if existing_plan is None and os.path.exists(plan_path):
    try:
      with open(plan_path, "r", encoding="utf-8") as pf:
        existing_plan = json.load(pf)
    except Exception:
      existing_plan = None

  _has_mp4s = any(f.lower().endswith(".mp4") for f in os.listdir(project_dir)) if os.path.isdir(project_dir) else False
  stepper_slot.markdown(
      build_studio_stepper_html(True, bool(existing_plan), bool(_has_mp4s), ui_lang=ui_lang),
      unsafe_allow_html=True,
  )

  selected_ep_indices = None
  if existing_plan and not regenerate_plan:
    _ui_tcfg = {
        "ar": ar_voice,
        "en": en_voice,
        "rate": tts_rate,
        "dual": bool(dual_voice_tts),
        "engine": tts_engine,
    }
    _ui_rcfg = {
        "canvas": list(canvas_size),
        "quality": video_quality,
        "mode": content_mode,
        "chars": bool(enable_characters),
        "motion_pipe": bool(use_motion_pipe and HAS_OPENCV_PIPE),
        "rtl": bool("English" not in str(output_language or "")),
        "avatar": avatar_override or "",
        "theme": theme_id,
        "template": template_id,
    }
    if watermark_text:
      _ui_rcfg["watermark"] = watermark_text
    selected_ep_indices = render_storyboard_editor_st(
        existing_plan,
        store=store,
        project_key=project_key,
        project_dir=project_dir,
        plan_path=plan_path,
        raw_base_name=raw_base_name,
        content_mode=content_mode,
        output_language=output_language,
        canvas_size=canvas_size,
        enable_characters=enable_characters,
        theme_id=theme_id,
        ui_lang=ui_lang,
        tts_rate=tts_rate,
        watermark_text=watermark_text,
        tts_cfg=_ui_tcfg,
        render_cfg=_ui_rcfg,
    )

  _job_mgr_guard = JobManager(store=store)
  _active_proj_job = _job_mgr_guard.get_active_project_job(project_key)
  with st.container(border=True):
    st.subheader(t("sec2_title", ui_lang))
    scope_options = ["full_playlist", "single_video"]
    scope_labels = {
        "full_playlist": t("btn_full", ui_lang),
        "single_video": t("btn_single", ui_lang),
    }
    render_scope = st.radio(
        t("launch_scope_lbl", ui_lang),
        scope_options,
        format_func=lambda k: scope_labels[k],
        horizontal=True,
        key=f"render_scope_{project_key}",
    )
    if _active_proj_job:
      st.info(t("active_job_lock", ui_lang))
    cta_col1, cta_col2, cta_col3 = st.columns([2, 1.2, 1.2])
    with cta_col1:
      start_render_btn = st.button(
          t("launch_primary_btn", ui_lang),
          type="primary",
          disabled=bool(_active_proj_job),
          use_container_width=True,
      )
    with cta_col2:
      start_plan_only_btn = st.button(
          t("launch_plan_btn", ui_lang),
          disabled=bool(_active_proj_job),
          use_container_width=True,
      )
    with cta_col3:
      start_trial_btn = st.button(
          t("launch_trial_btn", ui_lang),
          disabled=bool(_active_proj_job),
          use_container_width=True,
      )
    start_full_btn = bool(start_render_btn and render_scope == "full_playlist")
    start_single_btn = bool(start_render_btn and render_scope == "single_video")
    show_raw_json_debug = st.checkbox(t("debug_json_lbl", ui_lang), value=False, key=f"dbg_json_{project_key}")

  def _load_or_extract_document(status_box, trial_only=False):
    if file_bytes is None:
      return None, "", 0
    cached_src = store.get_project(source_cache_key)
    cached_txt = (
        (db_proj.get("extracted_text") if db_proj else None)
        or (cached_src.get("extracted_text") if cached_src else None)
    )
    if not cached_txt and os.path.exists(extracted_txt_path):
      with open(extracted_txt_path, "r", encoding="utf-8") as tf:
        cached_txt = tf.read()
    if cached_txt:
      status_box.info("📄 تم تحميل النص المستخرج مسبقاً من SQLite...")
      txt_slice = cached_txt[:10000] if trial_only else cached_txt
      doc_obj = parse_markdown_or_text(txt_slice, title=raw_base_name, source_type="pdf")
      return doc_obj, txt_slice, (6 if trial_only else 0)

    if trial_only:
      status_box.info("⚡ جاري استخراج أول 6 صفحات من الملف للتجربة السريعة...")
      doc_obj, pages_cnt, _ = parse_pdf_bytes(
          file_bytes, title=raw_base_name, status_callback=lambda m: status_box.info(m),
          ocr_lang=ocr_lang, max_pages=6,
      )
      return doc_obj, doc_obj.raw_text, pages_cnt

    status_box.info("⚡ جاري استخراج المحتوى عبر محرك PyMuPDF السريع...")
    doc_obj, pages_cnt, ocr_cnt = parse_pdf_bytes(
        file_bytes, title=raw_base_name, status_callback=lambda m: status_box.info(m),
        ocr_lang=ocr_lang,
    )
    figs = extract_pdf_figures(file_bytes, os.path.join(project_dir, "_pdf_figures"))
    with open(extracted_txt_path, "w", encoding="utf-8") as tf:
      tf.write(doc_obj.raw_text)
    store.upsert_project(
        source_cache_key, raw_base_name, content_mode, output_language, canvas_size, extracted_text=doc_obj.raw_text
    )
    store.upsert_project(
        project_key, raw_base_name, content_mode, output_language, canvas_size, extracted_text=doc_obj.raw_text
    )
    st.info(
        f"📊 تم تحليل **{pages_cnt}** صفحة (منها **{ocr_cnt}** صفحة مصورة"
        f" عبر OCR) | استُخرج **{len(doc_obj.raw_text):,}** حرف و**{len(figs)}** شكل توضيحي."
    )
    return doc_obj, doc_obj.raw_text, pages_cnt

  def _build_active_planner():
    if active_llm_provider in ("groq", "ollama", "openai"):
      fallback_models = model_choices[:5] if enable_model_fallback else []
      return GroqDirectorPlanner(
          api_key=api_key,
          model_name=model_name,
          base_url=llm_base_url,
          fallback_models=fallback_models,
          store=store,
          project_key=project_key,
          regenerate_plan=regenerate_plan,
          provider=active_llm_provider,
      )
    return RuleBasedPlanner()

  if start_plan_only_btn:
    p_bar = st.progress(0)
    status = st.empty()
    live_telemetry_box = st.empty()
    _sync_adapter = StreamlitProgressAdapter(
        p_bar,
        status,
        telemetry_box=live_telemetry_box,
        telemetry_renderer=lambda tele, prog, msg: render_live_production_console_st(
            tele, progress=prog, status="running", current_step=msg, ui_lang=ui_lang, key_prefix=f"plan_{project_key}"
        ),
    )
    try:
      doc_obj, raw_text, _ = _load_or_extract_document(status, trial_only=False)
      req = PlanRequest(
          source_text=raw_text,
          document=doc_obj,
          user_idea=user_idea,
          content_mode=content_mode,
          output_language=output_language,
          target_videos=target_videos,
          trial_mode=False,
          title=raw_base_name,
          tts_rate=tts_rate,
          source_type="pdf" if file_bytes is not None else "idea",
          min_duration_sec=min_duration_sec,
          max_duration_sec=max_duration_sec,
          canvas_size=canvas_size,
          enable_characters=enable_characters,
          avatar_override=avatar_override,
      )
      planner = _build_active_planner()
      preview_plan = planner.plan(req, on_progress=_sync_adapter)
      with open(plan_path, "w", encoding="utf-8") as pf:
        json.dump(preview_plan, pf, ensure_ascii=False, indent=4)
      store.upsert_project(project_key, raw_base_name, content_mode, output_language, canvas_size, plan=preview_plan)
      p_bar.progress(1.0)
      st.session_state[f"open_ed_{project_key}"] = True
      status.success(f"📋 تم توليد وحفظ الخطة ({preview_plan.get('total_lessons', 0)} فيديو) — جاري فتح محرر المشاهد أعلاه...")
      st.rerun()
    except Exception as plan_err:
      st.error(f"❌ تعذر توليد الخطة: {plan_err}")

  if start_trial_btn:
    p_bar = st.progress(0)
    status = st.empty()
    live_telemetry_box = st.empty()
    _trial_adapter = StreamlitProgressAdapter(
        p_bar,
        status,
        telemetry_box=live_telemetry_box,
        telemetry_renderer=lambda tele, prog, msg: render_live_production_console_st(
            tele, progress=prog, status="running", current_step=msg, ui_lang=ui_lang, key_prefix=f"trial_{project_key}"
        ),
    )
    try:
      trial_dir = os.path.join(project_dir, "trial_preview")
      os.makedirs(trial_dir, exist_ok=True)
      doc_obj, raw_sample, sample_pages = _load_or_extract_document(status, trial_only=True)
      if file_bytes is not None and not raw_sample.strip():
        raise ValueError("لم يتم استخراج نص كافٍ من أول 6 صفحات.")
      p_bar.progress(0.25)

      req = PlanRequest(
          source_text=raw_sample,
          document=doc_obj,
          user_idea=user_idea,
          content_mode=content_mode,
          output_language=output_language,
          target_videos=1,
          trial_mode=True,
          title=raw_base_name,
          tts_rate=tts_rate,
          source_type="pdf" if file_bytes is not None else "idea",
          min_duration_sec=min_duration_sec,
          max_duration_sec=max_duration_sec,
          canvas_size=canvas_size,
          enable_characters=enable_characters,
          avatar_override=avatar_override,
      )
      planner = _build_active_planner()
      trial_plan = planner.plan(req, on_progress=_trial_adapter)
      if not trial_plan.get("lessons"):
        raise ValueError("لم يرجع المخطط أي فيديو في التجربة.")
      trial_lesson = trial_plan["lessons"][0]
      p_bar.progress(0.55)

      status.info("🎬 جاري تصميم وإنتاج الفيديو التجريبي محلياً...")
      asyncio.run(
          render_playlist_turbo(
              trial_plan, trial_dir, ar_voice, en_voice, add_music, use_intro_outro,
              p_bar, status, tts_rate=tts_rate, overwrite_videos=True,
              generate_srt=generate_srt, fetch_images=enable_slide_images,
              quality_preset=video_quality, canvas_size=canvas_size,
              content_mode=content_mode, enable_characters=enable_characters,
              dual_voice=dual_voice_tts, tts_engine=tts_engine,
              use_motion_pipe=use_motion_pipe, store=store,
              output_language=output_language,
              on_progress=_trial_adapter,
              burn_captions=burn_captions,
              avatar_override=avatar_override,
              template_id=template_id,
              theme_id=theme_id,
              enable_sfx=enable_sfx,
              karaoke_captions=karaoke_captions if burn_captions else None,
              min_duration_sec=min_duration_sec,
              max_duration_sec=max_duration_sec,
              license_policy=license_policy,
              watermark_text=watermark_text,
          )
      )
      safe_trial_name = re.sub(r'[\\/*?:"<>|]', "", trial_lesson["title"])[:35].strip()
      trial_video_path = os.path.join(trial_dir, f"Lesson_01_{safe_trial_name}.mp4")

      p_bar.progress(1.0)
      src_label = f"من أول {sample_pages} صفحات" if file_bytes is not None else "من وصف الفكرة"
      status.success(f"🎉 تم إنشاء الفيديو التجريبي بنجاح ({src_label})!")
      if show_raw_json_debug:
        with st.expander("عرض تفاصيل الفيديو التجريبي (JSON)"):
          st.json(trial_plan)
      if os.path.exists(trial_video_path):
        st.video(trial_video_path)
        with open(trial_video_path, "rb") as tvf:
          st.download_button(
              label="📥 تحميل الفيديو التجريبي (MP4)", data=tvf,
              file_name=f"{clean_name}_Trial_Video.mp4", mime="video/mp4", type="primary",
          )
    except Exception as trial_err:
      st.error(f"❌ حدث خطأ أثناء إنشاء الفيديو التجريبي: {trial_err}")

  if start_full_btn or start_single_btn:
    is_single_video = bool(start_single_btn)
    active_proj_dir = os.path.join(project_dir, "single_video") if is_single_video else project_dir
    os.makedirs(active_proj_dir, exist_ok=True)
    active_plan_path = os.path.join(active_proj_dir, "playlist_plan.json")
    use_existing = (existing_plan and not regenerate_plan and not is_single_video)

    p_bar = st.progress(0)
    status = st.empty()
    try:
      render_opts = {
          "project_dir": active_proj_dir,
          "voice": selected_voice,
          "ar_voice": ar_voice,
          "en_voice": en_voice,
          "add_music": add_music,
          "use_intro_outro": use_intro_outro,
          "tts_rate": tts_rate,
          "overwrite_videos": overwrite_videos or regenerate_plan or is_single_video,
          "generate_srt": generate_srt,
          "fetch_images": enable_slide_images,
          "quality_preset": video_quality,
          "canvas_size": list(canvas_size),
          "content_mode": content_mode,
          "enable_characters": enable_characters,
          "dual_voice": dual_voice_tts,
          "tts_engine": tts_engine,
          "use_motion_pipe": use_motion_pipe,
          "output_language": output_language,
          "burn_captions": burn_captions,
          "avatar_override": avatar_override,
          "template_id": template_id,
          "theme_id": theme_id,
          "enable_sfx": enable_sfx,
          "karaoke_captions": karaoke_captions if burn_captions else None,
          "min_duration_sec": min_duration_sec,
          "max_duration_sec": max_duration_sec,
          "license_policy": license_policy,
          "watermark_text": watermark_text,
      }

      if run_in_background:
        job_mgr = JobManager(store=store)
        if use_existing:
          course_plan = filter_plan_selected_episodes(existing_plan, selected_ep_indices)
          job_id = job_mgr.submit_render_job(project_key, course_plan, render_opts, auto_start_worker=True)
        else:
          if regenerate_plan or is_single_video:
            store.clear_chunks(project_key)
          pdf_path = None
          if file_bytes is not None:
            pdf_path = os.path.join(active_proj_dir, "_source.pdf")
            with open(pdf_path, "wb") as pf:
              pf.write(file_bytes)
          cached_src = store.get_project(source_cache_key)
          cached_txt = (
              (db_proj.get("extracted_text") if db_proj else None)
              or (cached_src.get("extracted_text") if cached_src else None)
          )
          popts = {
              "pdf_path": pdf_path,
              "cached_text": cached_txt if (cached_txt and not regenerate_plan) else "",
              "title": raw_base_name,
              "ocr_lang": ocr_lang,
              "user_idea": user_idea,
              "target_videos": 1 if is_single_video else target_videos,
              "planner": active_llm_provider,
              "api_key": api_key,
              "base_url": llm_base_url,
              "model_name": model_name,
              "fallback_models": model_choices[:5] if enable_model_fallback else [],
              "regenerate_plan": regenerate_plan or is_single_video,
              "source_cache_key": source_cache_key,
              "min_duration_sec": min_duration_sec,
              "max_duration_sec": max_duration_sec,
              "single_video": is_single_video,
          }
          job_id = job_mgr.submit_full_pipeline_job(project_key, popts, render_opts, auto_start_worker=True)
        st.session_state[f"active_job_{project_key}"] = job_id
        mode_msg = "دمج كل المحتوى في فيديو واحد" if is_single_video else "إنتاج البلاي ليست"
        status.success(f"⚙️ تم إرسال مهمة ({mode_msg}) للعمل في الخلفية (Job ID: `{job_id}`).")
      else:
        live_sync_box = st.empty()
        _live_adapter = StreamlitProgressAdapter(
            p_bar,
            status,
            telemetry_box=live_sync_box,
            telemetry_renderer=lambda tele, prog, msg: render_live_production_console_st(
                tele, progress=prog, status="running", current_step=msg, ui_lang=ui_lang, key_prefix=f"sync_live_{project_key}"
            ),
        )
        if use_existing:
          status.success("📂 تم استرجاع خطة البلاي ليست المحفوظة من SQLite!")
          course_plan = filter_plan_selected_episodes(existing_plan, selected_ep_indices)
        else:
          if regenerate_plan or is_single_video:
            store.clear_chunks(project_key)
          doc_obj, raw_text, _ = _load_or_extract_document(status, trial_only=False)
          req = PlanRequest(
              source_text=raw_text,
              document=doc_obj,
              user_idea=user_idea,
              content_mode=content_mode,
              output_language=output_language,
              target_videos=1 if is_single_video else target_videos,
              trial_mode=False,
              title=raw_base_name,
              tts_rate=tts_rate,
              source_type="pdf" if file_bytes is not None else "idea",
              min_duration_sec=min_duration_sec,
              max_duration_sec=max_duration_sec,
              single_video=is_single_video,
              canvas_size=canvas_size,
              enable_characters=enable_characters,
              avatar_override=avatar_override,
          )
          planner = _build_active_planner()
          course_plan = planner.plan(req, on_progress=_live_adapter)
          with open(active_plan_path, "w", encoding="utf-8") as f:
            json.dump(course_plan, f, ensure_ascii=False, indent=4)
          if not is_single_video:
            store.upsert_project(
                project_key, raw_base_name, content_mode, output_language, canvas_size, plan=course_plan
            )

        if show_raw_json_debug:
          st.subheader(
              f"📋 {'خطة الفيديو الشامل' if is_single_video else 'خطة البلاي ليست'}: "
              f"{course_plan['total_lessons']} فيديو ({content_mode})"
          )
          with st.expander("عرض بيانات JSON والمدد الزمنية"):
            st.json(course_plan)

        p_bar.progress(0)
        asyncio.run(
            render_playlist_turbo(
                course_plan, active_proj_dir, ar_voice, en_voice, add_music, use_intro_outro,
                p_bar, status, tts_rate=tts_rate,
                overwrite_videos=overwrite_videos or regenerate_plan or is_single_video,
                generate_srt=generate_srt, fetch_images=enable_slide_images,
                quality_preset=video_quality, canvas_size=canvas_size,
                content_mode=content_mode, enable_characters=enable_characters,
                dual_voice=dual_voice_tts, tts_engine=tts_engine,
                use_motion_pipe=use_motion_pipe, store=store, project_key=project_key,
                output_language=output_language,
                on_progress=_live_adapter,
                burn_captions=burn_captions,
                avatar_override=avatar_override,
                template_id=template_id,
                theme_id=theme_id,
                enable_sfx=enable_sfx,
                karaoke_captions=karaoke_captions if burn_captions else None,
                min_duration_sec=min_duration_sec,
                max_duration_sec=max_duration_sec,
                license_policy=license_policy,
                watermark_text=watermark_text,
            )
        )
        with live_sync_box.container():
          render_live_production_console_st(
              _live_adapter.telemetry,
              progress=1.0,
              status="completed",
              current_step="🎉 Completed!",
              ui_lang=ui_lang,
              key_prefix=f"sync_done_{project_key}",
          )

        if is_single_video:
          status.success("🎉 اكتمل إنتاج الفيديو الشامل بنجاح!")
        else:
          status.success("🎉 اكتمل إنتاج البلاي ليست بنجاح!")
        render_output_gallery_st(active_proj_dir, clean_name=clean_name, key_prefix=f"sync_{project_key}")

        status.info("📦 جاري تجهيز الحزمة النهائية (ZIP)...")
        zip_file_path = create_zip_archive(active_proj_dir, include_srt=generate_srt)
        dl_label = (
            "📥 تحميل الحزمة كاملةً (MP4 + ترجمة SRT + خطة JSON)"
            if generate_srt
            else "📥 تحميل الحزمة كاملةً (MP4 بالصوت + خطة JSON)"
        )
        with open(zip_file_path, "rb") as zf:
          st.download_button(
              label=dl_label, data=zf,
              file_name=f"{clean_name}_{'Full_Video' if is_single_video else 'Playlist'}.zip",
              mime="application/zip", type="secondary" if is_single_video else "primary",
          )

    except Exception as e:
      st.error(f"❌ حدث خطأ أثناء التشغيل: {e}")

  # Background job monitor panel (auto-polls every 2s while queued/running)
  def _render_job_monitor():
    job_mgr = JobManager(store=store)
    active_job_id = st.session_state.get(f"active_job_{project_key}")
    recent_jobs = job_mgr.list_project_jobs(project_key, limit=1)
    monitored_job = job_mgr.get_job(active_job_id) if active_job_id else (recent_jobs[0] if recent_jobs else None)
    if not monitored_job:
      return
    j_status = monitored_job["status"]
    worker_alive = job_mgr.is_worker_alive()
    st.markdown("---")
    st.subheader(f"⚙️ حالة مهمة الإنتاج في الخلفية (`{monitored_job['job_id']}`)")
    st.progress(float(monitored_job.get("progress") or 0.0))
    worker_lbl = "🟢 العامل نشط" if worker_alive else "🔴 العامل متوقف"
    st.caption(f"الحالة: **{j_status}** ({worker_lbl}) | {monitored_job.get('current_step', '')}")
    render_live_production_console_st(
        monitored_job.get("telemetry"),
        progress=float(monitored_job.get("progress") or 0.0),
        status=j_status,
        current_step=monitored_job.get("current_step", ""),
        created_at=monitored_job.get("created_at"),
        log_tail=job_mgr.get_worker_log_tail(max_lines=25),
        ui_lang=ui_lang,
        key_prefix=f"job_live_{monitored_job['job_id']}",
    )
    jc1, jc2, jc3 = st.columns(3)
    with jc1:
      if st.button("🔄 تحديث الآن", key=f"jref_{monitored_job['job_id']}"):
        st.rerun()
    with jc2:
      if j_status in ("queued", "running") and st.button("🛑 إلغاء المهمة", key=f"jcan_{monitored_job['job_id']}"):
        job_mgr.cancel_job(monitored_job["job_id"])
        st.warning("تم إرسال طلب الإلغاء...")
    with jc3:
      if j_status in ("queued", "running") and not worker_alive:
        if st.button("🚀 تشغيل العامل", key=f"jwk_{monitored_job['job_id']}"):
          job_mgr.ensure_background_worker(verify_startup=True, fail_job_id=monitored_job["job_id"])
          st.rerun()

    if j_status == "failed" and monitored_job.get("error_msg"):
      st.error(f"سبب الفشل: {monitored_job['error_msg']}")
    if j_status == "completed":
      res_dir = (monitored_job.get("result") or {}).get("project_dir")
      if res_dir and os.path.isdir(res_dir):
        render_output_gallery_st(res_dir, clean_name=clean_name, key_prefix=f"job_{monitored_job['job_id']}")
      res_zip = (monitored_job.get("result") or {}).get("zip_path")
      if res_zip and os.path.exists(res_zip):
        with open(res_zip, "rb") as zf:
          st.download_button(
              label="📥 تحميل حزمة البلاي ليست المكتملة (ZIP)",
              data=zf,
              file_name=f"{clean_name}_Playlist.zip",
              mime="application/zip",
              type="primary",
              key=f"jdl_{monitored_job['job_id']}",
          )

  if hasattr(st, "fragment"):
    @st.fragment(run_every=2)
    def _live_job_panel():
      _render_job_monitor()
    _live_job_panel()
  else:
    _render_job_monitor()
elif (use_groq_planner or use_openai_planner) and not api_key:
  st.warning("⚠️ الرجاء إدخال مفتاح API في القائمة الجانبية أو التبديل إلى Ollama / الوضع المحلي بدون مفتاح.")
else:
  st.info("👆 اختر نوع البلاي ليست ومصدر المحتوى أعلاه (فكرة أو ملف PDF أو كلاهما)، ويمكنك تعديل الصوت والذكاء الاصطناعي من القائمة الجانبية.")
