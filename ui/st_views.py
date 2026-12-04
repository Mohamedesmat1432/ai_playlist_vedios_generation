"""Streamlit view components keeping app.py modular and clean without altering business logic."""

import hashlib
import json
import os
import tempfile
from typing import Any, Dict, List, Optional

import streamlit as st

from assets.pack_manager import PackManager
from assets.providers.hub import AssetHubService
from assets.repo import StudioRepository
from config import OUTPUT_BASE_DIR
from engine.doctor import run_doctor_checks
from ingest.media_probe import save_uploaded_media
from schemas.plan import normalize_and_validate_plan
from ui.i18n import t
from ui.studio_panels import (
    add_storyboard_slide,
    build_live_telemetry_view_model,
    build_pipeline_phases_html,
    build_theme_swatch_html,
    clear_disk_caches,
    clear_slide_media,
    compute_cache_stats,
    compute_plan_cache_hits,
    delete_storyboard_slide,
    format_social_publish_package,
    load_episode_subtitle_rows,
    move_storyboard_slide,
    recalculate_episode_duration,
    render_instant_slide_preview_png,
    save_and_reburn_episode_subtitles,
    scan_project_episodes,
)


def render_live_production_console_st(
    telemetry: Optional[Dict[str, Any]],
    progress: float = 0.0,
    status: str = "running",
    current_step: str = "",
    created_at: Optional[float] = None,
    log_tail: str = "",
    ui_lang: str = "ar",
    key_prefix: str = "live",
) -> None:
  """Render rich real-time KPIs, 7-stage pipeline phases, per-episode matrix, and live log feed."""
  vm = build_live_telemetry_view_model(
      telemetry,
      progress=progress,
      status=status,
      created_at=created_at,
      ui_lang=ui_lang,
  )
  is_en = str(ui_lang or "ar").strip().lower().startswith("en")
  with st.container(border=True):
    st.markdown(f"**{t('live_console_title', ui_lang)}** · `{vm['active_phase_label']}`")
    k1, k2, k3, k4 = st.columns(4)
    k1.metric(t("kpi_progress", ui_lang), f"{vm['progress_pct']}%")
    tot_ep = vm["total_lessons"] or len(vm["episodes"])
    ep_lbl = f"{vm['completed_lessons']} / {tot_ep}" if tot_ep else ("Ready" if status == "completed" else "1")
    k2.metric(t("kpi_episodes", ui_lang), ep_lbl)
    k3.metric(t("kpi_eta", ui_lang), f"{vm['elapsed_str']} / {vm['eta_str']}")
    eng_lbl = vm["tts_engine"] or "edge"
    if vm["total_slides"] > 0:
      cache_val = f"⚡ {vm['cache_hits']}/{vm['total_slides']} ({eng_lbl})"
    else:
      cache_val = f"⚡ {eng_lbl} · {vm['canvas'] or 'HD'}"
    k4.metric(t("kpi_cache", ui_lang), cache_val)

    st.markdown(build_pipeline_phases_html(vm["phases"]), unsafe_allow_html=True)

    if current_step:
      st.caption(f"🎯 {current_step}")

    ep_rows = vm["episodes"]
    if ep_rows:
      ep_hdr = "📺 Live Episode Status Matrix" if is_en else "📺 حالة كل حلقة أثناء الإنتاج"
      st.caption(ep_hdr)
      ep_cols = st.columns(2 if len(ep_rows) > 1 else 1)
      for idx_e, ep in enumerate(ep_rows):
        with ep_cols[idx_e % len(ep_cols)]:
          with st.container(border=True):
            e_num = ep.get("lesson_number", idx_e + 1)
            e_title = ep.get("title") or f"Episode {e_num}"
            e_stat = ep.get("status", "running")
            e_prog = max(0.0, min(1.0, float(ep.get("progress") or 0.0)))
            if e_stat == "cached":
              ico = "⏭️"
            elif e_stat == "done":
              ico = "✅"
            else:
              ico = "🎬"
            st.markdown(f"**{ico} #{e_num}: {e_title[:42]}** (`{int(round(e_prog * 100))}%`)")
            st.progress(e_prog)
            meta_parts = []
            if ep.get("total_slides"):
              meta_parts.append(f"🖼️ {ep['total_slides']} scenes")
            if ep.get("cache_hits"):
              meta_parts.append(f"⚡ {ep['cache_hits']} cached")
            if ep.get("matched_assets"):
              meta_parts.append(f"🎨 {ep['matched_assets']} assets")
            if ep.get("broll_count"):
              meta_parts.append(f"🎞️ {ep['broll_count']} B-Roll")
            if ep.get("duration_sec"):
              meta_parts.append(f"⏱️ {ep['duration_sec']}s")
            if meta_parts:
              st.caption(" · ".join(meta_parts))
            elif ep.get("step"):
              st.caption(str(ep["step"])[:85])

    recent_evts = vm["recent_events"]
    if recent_evts or log_tail:
      with st.expander(t("feed_title", ui_lang), expanded=False):
        if recent_evts:
          lines = [
              f"[{int(round(float(ev.get('progress', 0.0)) * 100)):3d}%]"
              f"{' [L' + str(ev['lesson_number']) + ']' if ev.get('lesson_number') else ''} {ev.get('message', '')}"
              for ev in recent_evts
          ]
          st.code("\n".join(lines), language="text")
        if log_tail:
          st.caption("worker.log")
          st.code(log_tail, language="text")


def render_output_gallery_st(project_dir: str, clean_name: str = "Studio", key_prefix: str = "gal") -> None:
  """Render multi-episode video gallery with thumbnails, SRT/MP4 downloads, chapters, and attribution.txt."""
  scanned = scan_project_episodes(project_dir)
  episodes = scanned["episodes"]
  if not episodes:
    return

  st.markdown("### 🎞️ معرض الفيديوهات والمخرجات الجاهزة")
  for ep in episodes:
    l_num = ep["lesson_number"]
    title_hdr = (ep.get("publish_meta") or {}).get("title") or ep["filename"]
    with st.container(border=True):
      st.markdown(f"**الحلقة {l_num}: {title_hdr}** · `{ep['size_mb']} MB`")
      c_vid, c_meta = st.columns([2, 1])
      with c_vid:
        st.video(ep["mp4_path"])
      with c_meta:
        if ep.get("thumb_path"):
          st.image(ep["thumb_path"], caption="الصورة المصغّرة (Thumbnail)", use_container_width=True)
        with open(ep["mp4_path"], "rb") as mf:
          st.download_button(
              label=f"📥 تحميل MP4 ({l_num})",
              data=mf,
              file_name=ep["filename"],
              mime="video/mp4",
              key=f"{key_prefix}_mp4_{l_num}",
              use_container_width=True,
          )
        if ep.get("srt_path"):
          with open(ep["srt_path"], "rb") as sf:
            st.download_button(
                label=f"💬 تحميل الترجمة SRT ({l_num})",
                data=sf,
                file_name=os.path.basename(ep["srt_path"]),
                mime="text/plain",
                key=f"{key_prefix}_srt_{l_num}",
                use_container_width=True,
            )

      pub = ep.get("publish_meta")
      if pub:
        pkg = format_social_publish_package(ep, attribution_text=scanned.get("attribution_text", ""))
        with st.expander(f"📝 باقة النشر الجاهزة (YouTube / TikTok / Chapters) ({l_num})", expanded=False):
          tab_yt, tab_sh, tab_ch = st.tabs(["YouTube Description", "TikTok / Reels", "Chapters"])
          with tab_yt:
            st.code(pkg["youtube_body"], language="markdown")
          with tab_sh:
            st.code(pkg["short_caption"], language="markdown")
          with tab_ch:
            st.code(pkg["chapters"] or pkg["title"], language="text")

      sub_rows = load_episode_subtitle_rows(ep)
      if sub_rows:
        with st.expander(f"💬 محرر الترجمة السريع وإعادة الدمج ({len(sub_rows)} سطر)", expanded=False):
          edited_raw = st.data_editor(
              sub_rows,
              key=f"{key_prefix}_sub_ed_{l_num}",
              use_container_width=True,
              num_rows="dynamic",
              column_config={
                  "index": st.column_config.NumberColumn("#", disabled=True, width="small"),
                  "start_sec": st.column_config.NumberColumn("البداية (ث)", min_value=0.0, step=0.1, format="%.2f", width="small"),
                  "end_sec": st.column_config.NumberColumn("النهاية (ث)", min_value=0.2, step=0.1, format="%.2f", width="small"),
                  "text": st.column_config.TextColumn("نص الترجمة", width="large"),
              },
          )
          edited_rows = edited_raw.to_dict("records") if hasattr(edited_raw, "to_dict") else list(edited_raw or [])
          reb_col1, reb_col2, reb_col3 = st.columns([1, 1, 1])
          with reb_col3:
            use_kf = st.checkbox("🎤 Karaoke", value=True, key=f"{key_prefix}_kf_{l_num}")
          with reb_col1:
            if st.button("💾 حفظ الترجمة (.SRT)", key=f"{key_prefix}_save_srt_{l_num}", use_container_width=True):
              res = save_and_reburn_episode_subtitles(ep, edited_rows, reburn=False)
              st.success(f"✅ تم حفظ {res['cue_count']} سطر -> `{os.path.basename(res['srt_path'])}`")
          with reb_col2:
            if st.button("⚡ دمج الترجمة على الفيديو (1-2s)", key=f"{key_prefix}_reburn_{l_num}", type="primary", use_container_width=True):
              with st.spinner("جاري تحديث الترجمة على الفيديو..."):
                res = save_and_reburn_episode_subtitles(ep, edited_rows, reburn=True, karaoke=use_kf)
              st.success(f"🔥 تم تحديث الترجمة ودمج {res['cue_count']} سطر مباشرة على الفيديو!")
              st.rerun()

  if scanned.get("attribution_text"):
    with st.expander("⚖️ ملف التراخيص والإسناد (attribution.txt)", expanded=False):
      st.code(scanned["attribution_text"], language="text")
      with open(scanned["attribution_path"], "rb") as af:
        st.download_button(
            label="📥 تحميل attribution.txt",
            data=af,
            file_name="attribution.txt",
            mime="text/plain",
            key=f"{key_prefix}_attr_txt",
        )


def render_asset_hub_tab_st(store, license_policy: str, ui_lang: str = "ar") -> None:
  """Render visual Asset Hub browser (3-col grid), theme swatches, and local ZIP importer."""
  st.subheader(t("hub_title", ui_lang))
  st.caption(t("hub_caption", ui_lang))

  if st.button("⬇️ تجهيز حزم Kenney + Tiddybub المهمة محلياً (Offline Ready)", key="hub_preseed_all_btn"):
    from config import BUNDLED_REPO_PACKS_DIR

    with st.spinner("جاري تجهيز الحزم الأساسية محلياً للاستخدام بدون إنترنت..."):
      target_dir = BUNDLED_REPO_PACKS_DIR if os.access(os.path.dirname(BUNDLED_REPO_PACKS_DIR), os.W_OK) else None
      pm_all = PackManager(packs_dir=target_dir, store=store) if target_dir else PackManager(store=store)
      res_all = pm_all.install_important_local_packs()
    st.success(f"✅ تم تثبيت وتجهيز {res_all['count']} حزمة محلياً في `{res_all['packs_dir']}`!")

  picked = st.session_state.get("_picked_hub_asset")
  if picked:
    st.success(f"✅ {picked.get('title')} (`{picked.get('source_kind')}` · `{picked.get('license_name')}`) — جاهز للتعيين من محرر المشاهد.")

  with st.expander("🎨 معاينة لوحات الألوان والثيمات الجاهزة (Themes)", expanded=False):
    themes = StudioRepository().list_themes()
    t_cols = st.columns(2)
    for idx_t, th in enumerate(themes):
      with t_cols[idx_t % 2]:
        st.markdown(build_theme_swatch_html(th), unsafe_allow_html=True)

  q_col, p_col, k_col = st.columns([2, 1, 1])
  with q_col:
    tab_q = st.text_input("🔎 ابحث عن خلفية، شخصية 2D، أو مؤثر صوتي:", value="", placeholder="space, teacher, button, chime...", key="tab_hub_q")
  with p_col:
    tab_prov = st.selectbox(
        "المزود:",
        ["all", "local", "tiddybub", "kenney", "polyhaven", "openverse", "wikimedia"],
        key="tab_hub_prov",
    )
  with k_col:
    tab_kind = st.selectbox("النوع:", ["image", "audio", "model_3d"], key="tab_hub_kind")

  if tab_q.strip() and st.button("بحث مرئي في المكتبة", type="primary", key="tab_hub_search_btn"):
    hits = AssetHubService(store=store).search(
        tab_q.strip(),
        provider=tab_prov,
        media_kind=tab_kind,
        license_policy=license_policy,
        limit=12,
    )
    if not hits:
      st.info("لا توجد نتائج مطابقة لسياسة التراخيص المختارة.")
    else:
      grid = st.columns(3)
      for idx_h, hit in enumerate(hits):
        with grid[idx_h % 3]:
          with st.container(border=True):
            if hit.media_kind in ("audio", "sfx"):
              st.markdown(f"🔊 **{hit.title or 'Audio'}**")
              if hit.is_local and os.path.isfile(hit.path_or_url):
                with open(hit.path_or_url, "rb") as auf:
                  st.audio(auf.read())
              else:
                st.caption(hit.path_or_url)
            elif hit.path_or_url:
              try:
                st.image(hit.path_or_url, use_container_width=True)
              except Exception:
                st.caption(hit.path_or_url)
            st.caption(f"`{hit.source_kind}` · `{hit.license_name}`")
            if st.button(t("pick_asset", ui_lang), key=f"pick_hub_{idx_h}_{hit.title}"):
              st.session_state["_picked_hub_asset"] = {
                  "title": hit.title or tab_q.strip(),
                  "path_or_url": hit.path_or_url,
                  "source_kind": hit.source_kind,
                  "license_name": hit.license_name,
                  "author": getattr(hit, "author", ""),
                  "attribution_url": getattr(hit, "attribution_url", ""),
                  "is_local": bool(hit.is_local),
                  "media_kind": hit.media_kind or tab_kind,
              }
              st.rerun()

  st.divider()
  st.markdown("#### 📦 استيراد حزمة أصول محلية (.zip)")
  up_zip = st.file_uploader("اختر ملف ZIP (مثل حزم Kenney أو Tiddybub المحمّلة محلياً):", type=["zip"], key="tab_hub_zip")
  if up_zip is not None and st.button("تثبيت وفهرسة الحزمة", key="tab_hub_zip_btn"):
    pack_stem = os.path.splitext(up_zip.name)[0] or "local_pack"
    with tempfile.NamedTemporaryFile(delete=False, suffix=".zip") as tf:
      tf.write(up_zip.getbuffer())
      tmp_zip = tf.name
    try:
      res = PackManager(store=store).import_local_zip_or_dir(tmp_zip, pack_id=pack_stem, kind="custom", license_name="CC0 1.0")
      st.success(f"تم تثبيت `{res['pack_id']}` وفهرسة {res['indexed_count']} ملف!")
    finally:
      if os.path.exists(tmp_zip):
        os.remove(tmp_zip)


def render_projects_and_health_tab_st(store, ui_lang: str = "ar") -> None:
  """Render SQLite project history browser, disk cache manager, and system diagnostics."""
  st.subheader(t("projects_title", ui_lang))
  projects = store.list_projects(limit=20) if hasattr(store, "list_projects") else []
  if not projects:
    st.info("لا توجد مشاريع محفوظة في SQLite حتى الآن.")
  else:
    for proj in projects:
      pk = proj["project_key"]
      pdir = os.path.join(OUTPUT_BASE_DIR, pk)
      with st.expander(f"🎬 {proj.get('title') or pk} (`{proj.get('content_mode')}` · {proj.get('canvas_w')}x{proj.get('canvas_h')})"):
        st.caption(f"المجلد: `{pdir}`")
        if os.path.isdir(pdir):
          if st.button("عرض الفيديوهات والمخرجات", key=f"open_hist_{pk}"):
            st.session_state[f"_show_hist_{pk}"] = True
          if st.session_state.get(f"_show_hist_{pk}"):
            render_output_gallery_st(pdir, clean_name=pk, key_prefix=f"hist_{pk}")
        else:
          st.caption("لم يتم العثور على ملفات إخراج لهذا المشروع بعد.")

  st.divider()
  st.subheader(t("cache_title", ui_lang))
  stats = compute_cache_stats()
  c1, c2, c3, c4 = st.columns(4)
  c1.metric("إجمالي الكاش", f"{stats['total_mb']} MB")
  c2.metric("كاش الصور", f"{stats['buckets']['image_cache']['size_mb']} MB")
  c3.metric("كاش الصوت TTS", f"{stats['buckets']['tts_cache']['size_mb']} MB")
  c4.metric("كاش المقاطع", f"{stats['buckets']['segment_cache']['size_mb']} MB")
  if stats["total_files"] > 0 and st.button("🗑️ تنظيف ملفات الكاش المؤقتة لتحرير مساحة", key="clear_cache_btn"):
    cleared = clear_disk_caches()
    st.success(f"تم حذف {cleared['removed_files']} ملف وتحرير {cleared['freed_mb']} MB.")

  st.divider()
  st.subheader(t("health_title", ui_lang))
  rep = run_doctor_checks(db_path=store.db_path)
  d1, d2, d3 = st.columns(3)
  d1.metric("الحالة العامة", "✅ سليم" if rep["ok"] else "⚠️ ناقص")
  d2.metric("أنوية المعالج", str(rep["cpu_count"]))
  d3.metric("الخطوط المتاحة", str(len((rep.get("paths") or {}).get("font_files") or [])))
  with st.expander("عرض تفاصيل الفلاتر والمكتبات", expanded=False):
    st.json(rep)


def _persist_plan_change(store, project_key: str, raw_base_name: str, content_mode: str, output_language: str, canvas_size, plan_path: str, plan_dict: Dict[str, Any]) -> Dict[str, Any]:
  validated = normalize_and_validate_plan(plan_dict)
  store.upsert_project(project_key, raw_base_name, content_mode, output_language, canvas_size, plan=validated)
  with open(plan_path, "w", encoding="utf-8") as wf:
    json.dump(validated, wf, ensure_ascii=False, indent=4)
  return validated


def render_storyboard_editor_st(
    existing_plan: Dict[str, Any],
    store,
    project_key: str,
    project_dir: str,
    plan_path: str,
    raw_base_name: str,
    content_mode: str,
    output_language: str,
    canvas_size,
    enable_characters: bool = True,
    theme_id: str = "auto",
    ui_lang: str = "ar",
    tts_rate: str = "+0%",
    watermark_text: str = "",
    tts_cfg: Optional[Dict[str, Any]] = None,
    render_cfg: Optional[Dict[str, Any]] = None,
) -> Optional[List[int]]:
  """Render interactive Storyboard editor, instant safe-zone preview, media trim, and selective episode filter."""
  lessons = existing_plan.get("lessons") or []
  if not lessons:
    return None

  selected_indices: List[int] = list(range(len(lessons)))
  with st.container(border=True):
    is_ar = "English" not in str(output_language or "")
    open_ed = st.checkbox(
        f"{t('storyboard_title', ui_lang)} ({len(lessons)} فيديو)",
        value=False,
        key=f"open_ed_{project_key}",
    )

    ep_options = list(range(len(lessons)))
    selected_indices = st.multiselect(
        "🎯 الحلقات المحددة للإنتاج (Selective Render):",
        options=ep_options,
        default=ep_options,
        format_func=lambda i: f"{lessons[i].get('lesson_number', i + 1)}. {lessons[i].get('title', f'Video {i + 1}')} (~{lessons[i].get('estimated_duration_seconds', 60)}s)",
        key=f"sel_eps_{project_key}",
    ) or ep_options

    est_total = sum(int(lessons[i].get("estimated_duration_seconds") or 0) for i in selected_indices)
    cache_info = compute_plan_cache_hits(
        existing_plan,
        selected_indices=selected_indices,
        tts_cfg=tts_cfg,
        render_cfg=render_cfg,
        store=store,
    )
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("حلقات للإنتاج", f"{len(selected_indices)} / {len(lessons)}")
    m2.metric("المدة التقديرية", f"{est_total // 60}m {est_total % 60}s")
    m3.metric("إجمالي المشاهد", str(cache_info["total_slides"]))
    m4.metric("جاهز بالكاش ⚡", f"{cache_info['cached_slides']} ({cache_info['cache_pct']}%)")

    if not open_ed:
      return selected_indices

    ep_titles = [f"{ep.get('lesson_number', i + 1)}. {ep.get('title', f'Video {i + 1}')}" for i, ep in enumerate(lessons)]
    sel_idx = st.selectbox("اختر الفيديو للتعديل:", range(len(ep_titles)), format_func=lambda i: ep_titles[i], key=f"ed_ep_{project_key}")
    ep_obj = lessons[sel_idx]

    et_col, add_col = st.columns([3, 1])
    with et_col:
      ep_obj["title"] = st.text_input("عنوان الفيديو:", value=ep_obj.get("title", ""), key=f"ed_t_{project_key}_{sel_idx}")
    with add_col:
      st.write("")
      if st.button("➕ إضافة مشهد", key=f"add_end_{project_key}_{sel_idx}", use_container_width=True):
        updated = add_storyboard_slide(existing_plan, sel_idx, is_ar=is_ar, tts_rate=tts_rate)
        _persist_plan_change(store, project_key, raw_base_name, content_mode, output_language, canvas_size, plan_path, updated)
        st.rerun()

    slides = ep_obj.get("slides") or []
    cam_choices = ["auto", "punch_in", "snap_zoom", "zoom_in", "zoom_out", "pan_lr", "static"]
    layout_choices = ["cards", "steps", "comparison", "dialogue", "cinema"]
    char_choices = ["auto", "teacher", "presenter_f", "hero", "student", "robot", "none"]

    for s_i, s_obj in enumerate(slides):
      slide_lbl = s_obj.get("slide_title") or f"مشهد {s_i + 1}"
      with st.expander(f"🎬 الشريحة / المشهد {s_i + 1}: {slide_lbl}", expanded=(s_i == 0)):
        act1, act2, act3, act4 = st.columns(4)
        with act1:
          if st.button("⬆️ تحريك لأعلى", disabled=(s_i == 0), key=f"mv_up_{project_key}_{sel_idx}_{s_i}", use_container_width=True):
            updated = move_storyboard_slide(existing_plan, sel_idx, s_i, -1)
            _persist_plan_change(store, project_key, raw_base_name, content_mode, output_language, canvas_size, plan_path, updated)
            st.rerun()
        with act2:
          if st.button("⬇️ تحريك لأسفل", disabled=(s_i >= len(slides) - 1), key=f"mv_dn_{project_key}_{sel_idx}_{s_i}", use_container_width=True):
            updated = move_storyboard_slide(existing_plan, sel_idx, s_i, 1)
            _persist_plan_change(store, project_key, raw_base_name, content_mode, output_language, canvas_size, plan_path, updated)
            st.rerun()
        with act3:
          if st.button("➕ إدراج مشهد بعده", key=f"ins_{project_key}_{sel_idx}_{s_i}", use_container_width=True):
            updated = add_storyboard_slide(existing_plan, sel_idx, after_idx=s_i, is_ar=is_ar, tts_rate=tts_rate)
            _persist_plan_change(store, project_key, raw_base_name, content_mode, output_language, canvas_size, plan_path, updated)
            st.rerun()
        with act4:
          if st.button("🗑️ حذف المشهد", disabled=(len(slides) <= 1), key=f"del_{project_key}_{sel_idx}_{s_i}", use_container_width=True):
            updated = delete_storyboard_slide(existing_plan, sel_idx, s_i, tts_rate=tts_rate)
            _persist_plan_change(store, project_key, raw_base_name, content_mode, output_language, canvas_size, plan_path, updated)
            st.rerun()

        edit_col, preview_col = st.columns([1.45, 1.0])
        with edit_col:
          c1, c2, c3 = st.columns(3)
          with c1:
            s_obj["slide_title"] = st.text_input("العنوان:", value=s_obj.get("slide_title", ""), key=f"st_{project_key}_{sel_idx}_{s_i}")
          with c2:
            cur_l = s_obj.get("layout", "cards")
            s_obj["layout"] = st.selectbox(
                "التخطيط:",
                layout_choices,
                index=layout_choices.index(cur_l) if cur_l in layout_choices else 0,
                key=f"sl_{project_key}_{sel_idx}_{s_i}",
            )
          with c3:
            cur_ch = s_obj.get("character", "auto")
            s_obj["character"] = st.selectbox(
                "الشخصية:",
                char_choices,
                index=char_choices.index(cur_ch) if cur_ch in char_choices else 0,
                key=f"sc_{project_key}_{sel_idx}_{s_i}",
            )

          s_obj["narration"] = st.text_area("التعليق الصوتي:", value=s_obj.get("narration", ""), height=80, key=f"sn_{project_key}_{sel_idx}_{s_i}")
          bullets_raw = st.text_area(
              "نقاط الشريحة (سطر لكل نقطة):",
              value="\n".join(s_obj.get("bullet_points") or []),
              height=70,
              key=f"sb_{project_key}_{sel_idx}_{s_i}",
          )
          s_obj["bullet_points"] = [b.strip() for b in bullets_raw.splitlines() if b.strip()]

          cm_col, tip_col, badge_col = st.columns(3)
          with cm_col:
            cur_cam = s_obj.get("camera_motion", "auto")
            s_obj["camera_motion"] = st.selectbox(
                "حركة الكاميرا:",
                cam_choices,
                index=cam_choices.index(cur_cam) if cur_cam in cam_choices else 0,
                key=f"scm_{project_key}_{sel_idx}_{s_i}",
            )
          with tip_col:
            s_obj["pro_tip"] = st.text_input("ملاحظة/خلاصة سريعة:", value=s_obj.get("pro_tip", ""), key=f"stip_{project_key}_{sel_idx}_{s_i}")
          with badge_col:
            s_obj["floating_badge"] = st.text_input(
                "شارة متحركة (Badge):",
                value=s_obj.get("floating_badge", ""),
                placeholder="مثال: 🔥 سر مهم",
                key=f"sbdg_{project_key}_{sel_idx}_{s_i}",
            )
          s_obj["visual_query"] = st.text_input("وصف الصورة (English):", value=s_obj.get("visual_query", ""), key=f"sq_{project_key}_{sel_idx}_{s_i}")

        with preview_col:
          show_sz = st.checkbox("📐 Safe-Zone (TikTok / Reels 9:16)", value=(canvas_size[1] > canvas_size[0]), key=f"sz_{project_key}_{sel_idx}_{s_i}")
          png_bytes = render_instant_slide_preview_png(
              s_obj,
              lesson_title=ep_obj.get("title", raw_base_name),
              slide_idx=s_i + 1,
              total_slides=max(1, len(slides)),
              lesson_num=ep_obj.get("lesson_number", 1),
              canvas_size=tuple(canvas_size),
              content_mode=content_mode,
              theme_id=theme_id,
              enable_characters=enable_characters,
              show_safe_zone=show_sz,
              ar=is_ar,
              watermark_text=watermark_text,
          )
          st.image(png_bytes, caption=f"معاينة مباشرة: {s_obj.get('slide_title', '')}", use_container_width=True)

          picked_asset = st.session_state.get("_picked_hub_asset")
          if picked_asset and picked_asset.get("media_kind") not in ("audio", "sfx"):
            if st.button(
                f"📥 تعيين '{picked_asset.get('title', 'Asset')}' لهذه الشريحة",
                key=f"apply_hub_{project_key}_{sel_idx}_{s_i}",
                use_container_width=True,
            ):
              uploads_dir = os.path.join(project_dir, "_uploaded_media")
              os.makedirs(uploads_dir, exist_ok=True)
              assigned_p = picked_asset.get("path_or_url", "")
              if not picked_asset.get("is_local") and str(assigned_p).startswith(("http://", "https://")):
                from assets.relevance import VisualCandidate
                from visuals.image_fetcher import download_candidate_image

                dl_dst = os.path.join(uploads_dir, f"hub_{hashlib.md5(assigned_p.encode('utf-8')).hexdigest()[:10]}.jpg")
                if download_candidate_image(assigned_p, dl_dst, timeout=6.0):
                  cand = VisualCandidate(
                      path_or_url=assigned_p,
                      source_kind=picked_asset.get("source_kind", "openverse"),
                      width=1280,
                      height=720,
                      title=picked_asset.get("title", ""),
                      tags=picked_asset.get("title", ""),
                      license_name=picked_asset.get("license_name", "CC0"),
                      is_local=False,
                      author=picked_asset.get("author", ""),
                      attribution_url=picked_asset.get("attribution_url", ""),
                  )
                  AssetHubService(store=store).record_downloaded_candidate(cand, dl_dst)
                  assigned_p = dl_dst
              if assigned_p and os.path.isfile(assigned_p):
                s_obj["media_source"] = {
                    "source_path": assigned_p,
                    "media_type": "image",
                    "trim_start": 0.0,
                    "trim_end": None,
                    "audio_mode": "replace",
                    "fit_mode": "blur_pad",
                }
                s_obj["visual_query"] = picked_asset.get("title", s_obj.get("visual_query", ""))
                st.success(f"✅ تم تعيين `{os.path.basename(assigned_p)}`! اضغط حفظ التعديلات.")

          clip_upload = st.file_uploader(
              "🎞️ فيديو/صورة مخصصة للمشهد:",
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

        ms_dict = s_obj.get("media_source")
        if isinstance(ms_dict, dict) and ms_dict.get("source_path"):
          mc1, mc2, mc3, mc4 = st.columns(4)
          with mc1:
            ms_dict["fit_mode"] = st.selectbox(
                "ملاءمة المقاس:",
                ["blur_pad", "cover", "contain"],
                index=["blur_pad", "cover", "contain"].index(ms_dict.get("fit_mode", "blur_pad"))
                if ms_dict.get("fit_mode", "blur_pad") in ("blur_pad", "cover", "contain") else 0,
                key=f"smf_{project_key}_{sel_idx}_{s_i}",
            )
          with mc2:
            ms_dict["audio_mode"] = st.selectbox(
                "صوت المقطع:",
                ["replace", "mix", "mute"],
                index=["replace", "mix", "mute"].index(ms_dict.get("audio_mode", "replace"))
                if ms_dict.get("audio_mode", "replace") in ("replace", "mix", "mute") else 0,
                key=f"sma_{project_key}_{sel_idx}_{s_i}",
            )
          with mc3:
            ms_dict["trim_start"] = st.number_input(
                "بداية القص (ث):",
                min_value=0.0,
                value=float(ms_dict.get("trim_start") or 0.0),
                step=0.5,
                key=f"smts_{project_key}_{sel_idx}_{s_i}",
            )
          with mc4:
            cur_te = float(ms_dict.get("trim_end") or 0.0)
            new_te = st.number_input(
                "نهاية القص (0=تلقائي):",
                min_value=0.0,
                value=cur_te,
                step=0.5,
                key=f"smte_{project_key}_{sel_idx}_{s_i}",
            )
            ms_dict["trim_end"] = new_te if new_te > float(ms_dict["trim_start"]) else None
          if st.button("❌ إزالة المقطع/الصورة المرفقة", key=f"clr_m_{project_key}_{sel_idx}_{s_i}"):
            clear_slide_media(s_obj)
            _persist_plan_change(store, project_key, raw_base_name, content_mode, output_language, canvas_size, plan_path, existing_plan)
            st.rerun()

    if st.button("💾 حفظ تعديلات السيناريو وتحديث المدد", key=f"save_sb_{project_key}", use_container_width=True):
      for ep_it in lessons:
        recalculate_episode_duration(ep_it, tts_rate=tts_rate)
      _persist_plan_change(store, project_key, raw_base_name, content_mode, output_language, canvas_size, plan_path, existing_plan)
      st.success("✅ تم حفظ التعديلات وتحديث المدد التقديرية في SQLite! (فعّل استبدال الفيديو إذا تم إنتاجه مسبقاً)")
  return selected_indices


def render_brand_kits_sidebar_st(store, current_cfg: Dict[str, Any]) -> None:
  """Render sidebar drawer to save, load, and delete reusable Channel Brand Kits in SQLite."""
  with st.expander("🏷️ هويات القناة المحفوظة (Brand Kits)", expanded=False):
    kits = store.list_brand_kits() if hasattr(store, "list_brand_kits") else []
    if kits:
      kit_map = {f"{k['name']} ({k.get('watermark_text') or k.get('theme_id', 'auto')})": k for k in kits}
      sel_lbl = st.selectbox("اختر هوية محفوظة:", list(kit_map.keys()), key="sb_brand_kit_sel")
      kc1, kc2 = st.columns(2)
      with kc1:
        if st.button("✨ تطبيق الهوية", key="apply_brand_kit_btn", use_container_width=True):
          st.session_state["_pending_brand_kit"] = kit_map[sel_lbl]
          st.rerun()
      with kc2:
        if st.button("🗑️ حذف", key="del_brand_kit_btn", use_container_width=True):
          store.delete_brand_kit(kit_map[sel_lbl]["kit_id"])
          st.rerun()
    kit_name = st.text_input("اسم هوية جديدة للحفظ:", value="", placeholder="مثال: قناة البرمجة", key="new_brand_kit_name")
    if st.button("💾 حفظ الإعدادات الحالية كهوية قناة", key="save_brand_kit_btn", use_container_width=True):
      clean_n = kit_name.strip() or "My Brand Kit"
      kit_id = clean_n.lower().replace(" ", "_")[:32]
      store.upsert_brand_kit(kit_id=kit_id, name=clean_n, **current_cfg)
      st.success(f"✅ تم حفظ هوية القناة `{clean_n}`!")
      st.rerun()
