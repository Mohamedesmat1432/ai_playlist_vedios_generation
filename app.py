"""Turbo AI Video Playlist Studio — Modular Streamlit UI."""

import asyncio
import hashlib
import json
import os
import re

import streamlit as st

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
from ingest.media_probe import save_uploaded_media
from ingest.pdf_ocr import extract_pdf_figures
from llm.director import (
    DEFAULT_GROQ_MODELS,
    GROQ_BASE_URL,
    GroqDirectorPlanner,
    fetch_groq_chat_models_uncached,
)
from planning import PlanRequest, RuleBasedPlanner
from schemas.plan import ASPECT_OPTIONS, CONTENT_MODES, VIDEO_QUALITY_PRESETS, normalize_and_validate_plan
from video.manim_bridge import is_manim_available
from video.master import create_zip_archive
from video.motion_pipe import HAS_OPENCV_PIPE
from video.pipeline import render_playlist_turbo
from visuals.text_bidi import ensure_fonts


@st.cache_data(ttl=300, show_spinner=False)
def fetch_groq_chat_models(api_key, base_url=GROQ_BASE_URL):
  return fetch_groq_chat_models_uncached(api_key, base_url)


st.set_page_config(page_title="Turbo AI Course Studio", page_icon="⚡", layout="wide")
ensure_fonts()
store = get_store()

st.markdown(
    """
    <style>
    .stApp, [data-testid="stSidebar"] {
        direction: rtl;
        text-align: right;
    }
    pre, code, [data-testid="stJson"] {
        direction: ltr;
        text-align: left;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("⚡ استوديو صناعة قوائم الفيديو التلقائي (مجاني 100%)")
st.markdown(
    "أنشئ **كورسات، محتوى تعليمي، قصص كرتونية، أفلام وثائقية/سينمائية، نصائح، أو فيديوهات قصيرة (Shorts)**"
    " من **ملف PDF** أو **نص/فكرة** — عبر **التخطيط المحلي الحتمي (بدون API)** أو **Groq AI الاختياري** مع مونتاج محلي فائق السرعة."
)

with st.sidebar:
  st.header("🧠 محرك التخطيط والذكاء الاصطناعي")
  planner_label = st.selectbox(
      "محرك التخطيط وتوليد السيناريو:",
      [
          "محلي حتمي بدون مفتاح API (Rule-Based)",
          "Groq AI Director (يتطلب مفتاح API)",
      ],
      index=0,
  )
  use_groq_planner = planner_label.startswith("Groq")

  api_key = ""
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

  st.header("🎙️ إعدادات الصوت والمونتاج")
  tts_avail = detect_available_tts_engines()
  tts_engine_label = st.selectbox("محرك النطق (TTS):", list(TTS_ENGINES.keys()), index=0)
  tts_engine = TTS_ENGINES[tts_engine_label]
  if tts_engine != "edge" and not tts_avail.get(tts_engine):
    st.caption(f"ℹ️ نموذج `{tts_engine}` المحلي غير موجود بعد — سيتم التحويل تلقائياً إلى `edge-tts`.")

  selected_voice_label = st.selectbox(
      "المعلق الصوتي (للعربي والإنجليزي):",
      list(UNIFIED_VOICE_OPTIONS.keys()),
      index=0,
  )
  selected_voice = UNIFIED_VOICE_OPTIONS[selected_voice_label]
  ar_voice = selected_voice
  en_voice = selected_voice
  dual_voice_tts = False
  st.caption("🎙️ نفس المعلق المختار سينطق العربي والإنجليزي معاً بتناسق واحد.")
  tts_rate = st.selectbox("سرعة المعلق الصوتي:", ["-10%", "+0%", "+10%", "+15%", "+20%"], index=1)
  video_quality = st.selectbox("جودة وسرعة تصدير الفيديو:", list(VIDEO_QUALITY_PRESETS.keys()), index=0)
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

  use_intro_outro = st.checkbox("إضافة مقدمة (Intro) وخاتمة (Outro) لكل فيديو", value=True)
  add_music = st.checkbox("إضافة موسيقى خلفية هادئة (بدون حقوق ملكية)", value=True)
  enable_characters = st.checkbox(
      "🎭 إضافة شخصيات تعبيرية وتنوع تخطيطات الشرائح (محلي وسريع)", value=True
  )
  enable_slide_images = st.checkbox(
      "🖼️ جلب صور توضيحية مجانية للشرائح (بالتوازي مع الصوت + كاش محلي)", value=True
  )
  use_motion_pipe = st.checkbox(
      f"🎬 تحريك الكاميرا والشفاه بالزمن الحقيقي ({'OpenCV مفعّل' if HAS_OPENCV_PIPE else 'وضع FFmpeg السريع'})",
      value=True,
  )
  generate_srt = st.checkbox("توليد ملفات ترجمة نصية (SRT) بجانب الفيديو", value=False)
  burn_captions = st.checkbox("🔥 دمج ترجمة تفاعلية على الفيديو (موصى به لـ Shorts)", value=False)
  regenerate_plan = st.checkbox(
      "إعادة توليد خطة المحتوى (تجاهل الخطة المحفوظة)", value=False
  )
  overwrite_videos = st.checkbox("إعادة إنتاج الفيديوهات (استبدال الملفات الموجودة)", value=False)
  run_in_background = st.checkbox("⚙️ تشغيل الإنتاج في الخلفية (Job Queue)", value=True)
  st.caption(
      f"📦 المحركات: SQLite ✅ | OpenCV Pipe {'✅' if HAS_OPENCV_PIPE else '⏳'} | Manim {'✅' if is_manim_available() else 'اختياري'}"
  )

cfg_col1, cfg_col2 = st.columns(2)
with cfg_col1:
  content_mode = st.selectbox("🎯 نوع البلاي ليست / المحتوى:", list(CONTENT_MODES.keys()))
with cfg_col2:
  aspect_choice = st.selectbox("📐 مقاس وأبعاد الفيديو:", list(ASPECT_OPTIONS.keys()))

canvas_size = ASPECT_OPTIONS[aspect_choice] or CONTENT_MODES[content_mode]["default_aspect"]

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

planner_ready = (not use_groq_planner) or bool(api_key)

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
  planner_tag = "groq" if use_groq_planner else "rule"
  idea_sig = hashlib.md5(
      f"{planner_tag}:{mode_key}:{output_language}:{canvas_size}:{user_idea.strip()}:{target_videos}".encode("utf-8")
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

  if existing_plan and not regenerate_plan:
    with st.expander("✏️ مراجعة وتعديل السيناريو والمشاهد قبل الإنتاج (SQLite)", expanded=False):
      ep_titles = [f"{ep['lesson_number']}. {ep['title']}" for ep in existing_plan.get("lessons", [])]
      if ep_titles:
        sel_idx = st.selectbox("اختر الفيديو للتعديل:", range(len(ep_titles)), format_func=lambda i: ep_titles[i])
        ep_obj = existing_plan["lessons"][sel_idx]
        ep_obj["title"] = st.text_input("عنوان الفيديو:", value=ep_obj.get("title", ""), key=f"ed_t_{project_key}_{sel_idx}")
        for s_i, s_obj in enumerate(ep_obj.get("slides", [])):
          st.markdown(f"**الشريحة / المشهد {s_i + 1}:**")
          c1, c2, c3 = st.columns(3)
          with c1:
            s_obj["slide_title"] = st.text_input("العنوان:", value=s_obj.get("slide_title", ""), key=f"st_{sel_idx}_{s_i}")
          with c2:
            s_obj["layout"] = st.selectbox(
                "التخطيط:", ["cards", "steps", "comparison", "dialogue", "cinema"],
                index=["cards", "steps", "comparison", "dialogue", "cinema"].index(s_obj.get("layout", "cards")) if s_obj.get("layout", "cards") in ("cards", "steps", "comparison", "dialogue", "cinema") else 0,
                key=f"sl_{sel_idx}_{s_i}",
            )
          with c3:
            s_obj["character"] = st.selectbox(
                "الشخصية:", ["auto", "teacher", "robot", "student", "hero", "none"],
                index=["auto", "teacher", "robot", "student", "hero", "none"].index(s_obj.get("character", "auto")) if s_obj.get("character", "auto") in ("auto", "teacher", "robot", "student", "hero", "none") else 0,
                key=f"sc_{sel_idx}_{s_i}",
            )
          s_obj["narration"] = st.text_area("التعليق الصوتي:", value=s_obj.get("narration", ""), height=70, key=f"sn_{sel_idx}_{s_i}")
          s_obj["visual_query"] = st.text_input("وصف الصورة (English):", value=s_obj.get("visual_query", ""), key=f"sq_{sel_idx}_{s_i}")
          clip_upload = st.file_uploader(
              "🎞️ إرفاق فيديو قصير أو صورة مخصصة للمشهد (اختياري):",
              type=["mp4", "mov", "mkv", "webm", "png", "jpg", "jpeg", "webp"],
              key=f"sm_{project_key}_{sel_idx}_{s_i}",
          )
          if clip_upload is not None:
            uploads_dir = os.path.join(project_dir, "_uploaded_media")
            try:
              meta = save_uploaded_media(clip_upload.getvalue(), clip_upload.name, uploads_dir)
              existing_ms = s_obj.get("media_source") or {}
              s_obj["media_source"] = {
                  "source_path": meta.path,
                  "media_type": meta.media_type,
                  "trim_start": float(existing_ms.get("trim_start") or 0.0),
                  "trim_end": existing_ms.get("trim_end"),
                  "audio_mode": existing_ms.get("audio_mode") or "replace",
                  "fit_mode": existing_ms.get("fit_mode") or "blur_pad",
              }
              st.caption(f"✅ تم إرفاق `{os.path.basename(meta.path)}` ({meta.media_type} {meta.width}x{meta.height})")
            except Exception as media_err:
              st.warning(f"⚠️ ملف غير صالح: {media_err}")
          if isinstance(s_obj.get("media_source"), dict) and s_obj["media_source"].get("source_path"):
            mc1, mc2 = st.columns(2)
            with mc1:
              s_obj["media_source"]["fit_mode"] = st.selectbox(
                  "ملاءمة المقاس:", ["blur_pad", "cover", "contain"],
                  index=["blur_pad", "cover", "contain"].index(s_obj["media_source"].get("fit_mode", "blur_pad"))
                  if s_obj["media_source"].get("fit_mode", "blur_pad") in ("blur_pad", "cover", "contain") else 0,
                  key=f"smf_{sel_idx}_{s_i}",
              )
            with mc2:
              s_obj["media_source"]["audio_mode"] = st.selectbox(
                  "صوت المقطع:", ["replace", "mix", "mute"],
                  index=["replace", "mix", "mute"].index(s_obj["media_source"].get("audio_mode", "replace"))
                  if s_obj["media_source"].get("audio_mode", "replace") in ("replace", "mix", "mute") else 0,
                  key=f"sma_{sel_idx}_{s_i}",
              )
        if st.button("💾 حفظ تعديلات السيناريو"):
          validated = normalize_and_validate_plan(existing_plan)
          store.upsert_project(project_key, raw_base_name, content_mode, output_language, canvas_size, plan=validated)
          with open(plan_path, "w", encoding="utf-8") as wf:
            json.dump(validated, wf, ensure_ascii=False, indent=4)
          st.success("✅ تم حفظ التعديلات في قاعدة البيانات SQLite! (فعّل استبدال الفيديو إذا تم إنتاجه مسبقاً)")

  btn_col1, btn_col2 = st.columns(2)
  with btn_col1:
    start_full_btn = st.button("🚀 ابدأ إنتاج البلاي ليست الكاملة", type="primary", use_container_width=True)
  with btn_col2:
    start_trial_btn = st.button("🧪 إنشاء فيديو تجريبي واحد (سريع)", use_container_width=True)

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
    if use_groq_planner:
      fallback_models = model_choices[:5] if enable_model_fallback else []
      return GroqDirectorPlanner(
          api_key=api_key,
          model_name=model_name,
          base_url=GROQ_BASE_URL,
          fallback_models=fallback_models,
          store=store,
          project_key=project_key,
          regenerate_plan=regenerate_plan,
      )
    return RuleBasedPlanner()

  if start_trial_btn:
    p_bar = st.progress(0)
    status = st.empty()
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
      )
      planner = _build_active_planner()
      trial_plan = planner.plan(req, on_progress=StreamlitProgressAdapter(p_bar, status))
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
              on_progress=StreamlitProgressAdapter(p_bar, status),
              burn_captions=burn_captions,
          )
      )
      safe_trial_name = re.sub(r'[\\/*?:"<>|]', "", trial_lesson["title"])[:35].strip()
      trial_video_path = os.path.join(trial_dir, f"Lesson_01_{safe_trial_name}.mp4")

      p_bar.progress(1.0)
      src_label = f"من أول {sample_pages} صفحات" if file_bytes is not None else "من وصف الفكرة"
      status.success(f"🎉 تم إنشاء الفيديو التجريبي بنجاح ({src_label})!")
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

  if start_full_btn:
    p_bar = st.progress(0)
    status = st.empty()
    try:
      render_opts = {
          "project_dir": project_dir,
          "voice": selected_voice,
          "ar_voice": ar_voice,
          "en_voice": en_voice,
          "add_music": add_music,
          "use_intro_outro": use_intro_outro,
          "tts_rate": tts_rate,
          "overwrite_videos": overwrite_videos or regenerate_plan,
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
      }

      if run_in_background:
        job_mgr = JobManager(store=store)
        if existing_plan and not regenerate_plan:
          course_plan = normalize_and_validate_plan(existing_plan)
          job_id = job_mgr.submit_render_job(project_key, course_plan, render_opts, auto_start_worker=True)
        else:
          if regenerate_plan:
            store.clear_chunks(project_key)
          pdf_path = None
          if file_bytes is not None:
            pdf_path = os.path.join(project_dir, "_source.pdf")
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
              "target_videos": target_videos,
              "planner": "groq" if use_groq_planner else "rule",
              "api_key": api_key,
              "model_name": model_name,
              "fallback_models": model_choices[:5] if enable_model_fallback else [],
              "regenerate_plan": regenerate_plan,
              "source_cache_key": source_cache_key,
          }
          job_id = job_mgr.submit_full_pipeline_job(project_key, popts, render_opts, auto_start_worker=True)
        st.session_state[f"active_job_{project_key}"] = job_id
        status.success(f"⚙️ تم إرسال المهمة للعمل في الخلفية (Job ID: `{job_id}`).")
      else:
        if existing_plan and not regenerate_plan:
          status.success("📂 تم استرجاع خطة البلاي ليست المحفوظة من SQLite!")
          course_plan = normalize_and_validate_plan(existing_plan)
        else:
          if regenerate_plan:
            store.clear_chunks(project_key)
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
          )
          planner = _build_active_planner()
          course_plan = planner.plan(req, on_progress=StreamlitProgressAdapter(p_bar, status))
          with open(plan_path, "w", encoding="utf-8") as f:
            json.dump(course_plan, f, ensure_ascii=False, indent=4)
          store.upsert_project(
              project_key, raw_base_name, content_mode, output_language, canvas_size, plan=course_plan
          )

        st.subheader(f"📋 خطة البلاي ليست: {course_plan['total_lessons']} فيديو ({content_mode})")
        with st.expander("عرض بيانات JSON والمدد الزمنية"):
          st.json(course_plan)

        p_bar.progress(0)
        asyncio.run(
            render_playlist_turbo(
                course_plan, project_dir, ar_voice, en_voice, add_music, use_intro_outro,
                p_bar, status, tts_rate=tts_rate,
                overwrite_videos=overwrite_videos or regenerate_plan,
                generate_srt=generate_srt, fetch_images=enable_slide_images,
                quality_preset=video_quality, canvas_size=canvas_size,
                content_mode=content_mode, enable_characters=enable_characters,
                dual_voice=dual_voice_tts, tts_engine=tts_engine,
                use_motion_pipe=use_motion_pipe, store=store, project_key=project_key,
                output_language=output_language,
                on_progress=StreamlitProgressAdapter(p_bar, status),
                burn_captions=burn_captions,
            )
        )

        status.info("📦 جاري تجهيز حزمة البلاي ليست النهائية (ZIP)...")
        zip_file_path = create_zip_archive(project_dir, include_srt=generate_srt)
        status.success("🎉 اكتمل إنتاج البلاي ليست بنجاح!")
        dl_label = (
            "📥 تحميل البلاي ليست كاملةً (فيديوهات MP4 + ترجمة SRT + خطة JSON)"
            if generate_srt
            else "📥 تحميل البلاي ليست كاملةً (فيديوهات MP4 بالصوت + خطة JSON)"
        )
        with open(zip_file_path, "rb") as zf:
          st.download_button(
              label=dl_label, data=zf, file_name=f"{clean_name}_Playlist.zip",
              mime="application/zip", type="primary",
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
    if j_status in ("failed", "queued") and not worker_alive:
      log_tail = job_mgr.get_worker_log_tail(max_lines=20)
      if log_tail:
        with st.expander("📄 سجل العامل (worker.log)", expanded=(j_status == "failed")):
          st.code(log_tail, language="text")
    elif j_status == "completed":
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
elif use_groq_planner and not api_key:
  st.warning("⚠️ الرجاء إدخال مفتاح Groq API في القائمة الجانبية أو التبديل إلى الوضع المحلي بدون مفتاح.")
else:
  st.info("👈 اختر نوع البلاي ليست ومصدر المحتوى (فكرة أو ملف PDF أو كلاهما) ثم ابدأ الإنتاج.")
