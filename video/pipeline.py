"""Parallel Lesson & Playlist Production Orchestrator."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import json
import os
import re
import shutil

from assets.cast import CastRegistry
from assets.library import AssetLibrary
from assets.providers.hub import get_default_license_policy
from assets.repo import StudioRepository
from audio.dialogue_synth import synthesize_dialogue_turns
from audio.tts_router import (
    generate_tts as _REAL_GENERATE_TTS,
    generate_tts_with_timings,
    get_audio_duration,
)

generate_tts = _REAL_GENERATE_TTS
from config import get_logger
from engine.cache import (
    compute_segment_fingerprint,
    get_cached_segment,
    prune_disk_caches,
    store_cached_segment,
)
from engine.events import ProgressEvent, StreamlitProgressAdapter
from engine.jobs import JobCancelledError
from planning.duration import normalize_duration_bounds
from schemas.plan import CONTENT_MODES, VIDEO_QUALITY_PRESETS
from video.easing import Keyframe
from video.manim_bridge import is_manim_available, render_manim_equation_clip
from video.master import build_video_ffmpeg_direct, ensure_bg_music_wav, format_srt_time
from video.motion_pipe import HAS_OPENCV_PIPE
from video.subtitles import burn_ass_subtitles_ffmpeg, write_ass_subtitles, write_srt_from_cues
from video.talking_head import is_talking_head_configured, synthesize_talking_head_clip
from video.timeline_builder import build_episode_timeline
from visuals.actors_rig import CUSTOM_AVATAR_PREFIX
from visuals.image_fetcher import fetch_illustration_sync
from visuals.layouts import draw_content_slide, draw_intro_outro_slide, render_floating_badge_rgba, render_watermark_rgba
from visuals.media_providers import fetch_broll_video_sync
from visuals.svg_cards import render_lower_third_rgba
from visuals.text_bidi import RLM, is_arabic, isolate_ltr_in_rtl
from visuals.thumbnail import build_publish_metadata, generate_episode_thumbnail

_LOGGER = get_logger("video.pipeline")


def _build_slide_extra_layers(
    sl_obj,
    s_num: int,
    mode_key: str,
    theme_spec,
    canvas_size,
    ar_lesson: bool,
    has_lower_third: bool,
    has_manim: bool,
    watermark_text: str = "",
):
  """Create optional keyframed floating badge + subtle channel watermark layers without chrome overlap."""
  if canvas_size[0] < 480:
    return []
  layers = []
  W, H = int(canvas_size[0]), int(canvas_size[1])
  is_vert = H > W
  accent_rgb = theme_spec.accent if theme_spec is not None else (56, 189, 248)

  wm_clean = str(watermark_text or "").strip()[:28]
  if wm_clean:
    ww = min(220, max(110, int(W * (0.28 if is_vert else 0.17))))
    wh = 30 if is_vert else 34
    wm_im = render_watermark_rgba(wm_clean, accent_rgb=accent_rgb, width=ww, height=wh)
    wm_cx = (max(18, int(W * 0.02)) + ww // 2) if (is_vert or not ar_lesson) else (W - max(18, int(W * 0.02)) - ww // 2)
    wm_cy = max(24, int(H * (0.04 if not is_vert else 0.085)))
    wm_kf = (
        Keyframe(0.0, x=0, y=0, alpha=0.82),
        Keyframe(1.0, x=0, y=0, alpha=0.82, curve="linear"),
    )
    layers.append((wm_im, wm_cx, wm_cy, wm_kf))

  if theme_spec is None:
    return layers
  badge = str(sl_obj.get("floating_badge") or sl_obj.get("badge_text") or "").strip()
  if not badge:
    if mode_key in ("shorts", "tips") and s_num == 1:
      badge = "🔥 تابع للنهاية" if ar_lesson else "🔥 WATCH THIS"
    elif s_num > 1 and str(sl_obj.get("pro_tip") or "").strip() and mode_key in ("shorts", "tips", "educational", "course"):
      badge = "💡 نصيحة مهمة" if ar_lesson else "💡 KEY TAKEAWAY"
  if not badge:
    return layers
  badge = badge[:30]
  bw = min(280 if is_vert else 300, max(160, int(W * (0.42 if is_vert else 0.24))))
  bh = 40 if is_vert else 48
  if is_vert:
    cx = W // 2
    cy = H - max(24, bh // 2 + 4)
  else:
    margin = max(24, int(W * 0.03))
    cy = H - 82
    prefer_left = bool(ar_lesson or not has_lower_third)
    if (not prefer_left) and has_manim:
      prefer_left = True
    cx = (margin + bw // 2) if prefer_left else (W - margin - bw // 2)
  badge_im = render_floating_badge_rgba(
      badge,
      accent_rgb=theme_spec.accent,
      bg_rgb=theme_spec.tip_bg,
      text_rgb=theme_spec.tip_text,
      rtl=ar_lesson,
      width=bw,
      height=bh,
  )
  kf_track = (
      Keyframe(0.0, x=0, y=22, alpha=0.0),
      Keyframe(0.14, x=0, y=0, alpha=1.0, curve="out_back"),
      Keyframe(0.88, x=0, y=0, alpha=1.0, curve="linear"),
      Keyframe(1.0, x=0, y=-10, alpha=0.0, curve="out_cubic"),
  )
  layers.append((badge_im, cx, cy, kf_track))
  return layers


async def _render_single_lesson(
    lesson,
    total,
    course_title,
    project_dir,
    ar_voice,
    en_voice,
    add_music,
    bg_wav_path,
    use_intro_outro,
    tts_rate,
    overwrite_videos,
    generate_srt,
    fetch_images,
    quality_preset,
    canvas_size,
    content_mode,
    sem,
    enable_characters=True,
    dual_voice=True,
    tts_engine="edge",
    use_motion_pipe=True,
    store=None,
    lesson_concurrency=3,
    project_key="",
    cancel_check=None,
    burn_captions=False,
    on_lesson_step=None,
    avatar_override=None,
    template_id="auto",
    theme_id="auto",
    enable_sfx=True,
    karaoke_captions=None,
    min_duration_sec=None,
    max_duration_sec=None,
    license_policy=None,
    used_assets_sink=None,
    watermark_text="",
):
  async with sem:
    en_voice = en_voice or ar_voice
    if cancel_check and cancel_check():
      raise JobCancelledError("Cancelled before lesson start")
    l_num = lesson["lesson_number"]
    safe_name = re.sub(r'[\\/*?:"<>|]', "", lesson["title"])[:35].strip()
    video_path = os.path.join(project_dir, f"Lesson_{l_num:02d}_{safe_name}.mp4")
    srt_path = os.path.join(project_dir, f"Lesson_{l_num:02d}_{safe_name}.srt")

    if not generate_srt and os.path.exists(srt_path):
      os.remove(srt_path)

    if not overwrite_videos and os.path.exists(video_path) and os.path.getsize(video_path) > 0:
      return l_num, lesson["title"], True

    def _step(frac: float, msg: str, extra: dict = None):
      if on_lesson_step:
        det = {"lesson_title": lesson["title"], "lesson_progress": frac, "lesson_status": "running", **(extra or {})}
        try:
          on_lesson_step(l_num, frac, msg, det)
        except TypeError:
          on_lesson_step(l_num, frac, msg)

    lesson_tmp = os.path.join(project_dir, f"_tmp_l{l_num}")
    os.makedirs(lesson_tmp, exist_ok=True)
    try:
      slides = lesson.get("slides", [])
      _step(
          0.05,
          f"🎙️ الحلقة {l_num}: توليد الصوت وجلب الوسائط ({len(slides)} مشاهد)...",
          {"phase": "tts_assets", "total_slides": len(slides), "tts_engine": tts_engine, "voice": ar_voice},
      )
      ar_lesson = is_arabic(lesson["title"]) or any(is_arabic(s.get("narration", "")) for s in slides)
      mode_cfg = CONTENT_MODES.get(content_mode, CONTENT_MODES["كورس احترافي (Course)"])
      default_cam = mode_cfg.get("default_camera", "zoom_in")

      tts_tasks = []
      slide_items = []
      word_timings_by_idx = {}

      async def _synth_with_words(item_idx, txt, aud_out):
        # Preserve test mock compatibility when video.pipeline.generate_tts is patched
        if generate_tts is not _REAL_GENERATE_TTS or tts_engine != "edge":
          await generate_tts(
              txt, aud_out, ar_voice, en_voice, rate=tts_rate, dual_voice=dual_voice, tts_engine=tts_engine
          )
          return
        words = await generate_tts_with_timings(
            txt, aud_out, ar_voice, en_voice, rate=tts_rate, dual_voice=dual_voice, tts_engine=tts_engine
        )
        if words:
          word_timings_by_idx[item_idx] = words

      if use_intro_outro:
        i_img_enter = os.path.join(lesson_tmp, "intro_enter.bmp")
        i_img = os.path.join(lesson_tmp, "intro.bmp")
        i_aud = os.path.join(lesson_tmp, "intro.mp3")
        i_txt = (
            f"مرحباً بكم في الحلقة رقم {l_num}: {lesson['title']}"
            if ar_lesson
            else f"Welcome to episode {l_num}: {lesson['title']}"
        )
        for stg, p_out in (("enter", i_img_enter), ("full", i_img)):
          draw_intro_outro_slide(
              course_title, lesson["title"], l_num, total, p_out,
              mode="intro", is_ar=ar_lesson, canvas_size=canvas_size,
              content_mode=content_mode, enable_characters=enable_characters, stage=stg,
              character_override=avatar_override,
          )
        slide_items.append(([i_img_enter, i_img], i_aud, i_txt, True, False, "static", None))
        tts_tasks.append(_synth_with_words(len(slide_items), i_txt, i_aud))

      cast_reg = CastRegistry()
      for s_idx, slide in enumerate(slides, 1):
        aud_p = os.path.join(lesson_tmp, f"s{s_idx}.mp3")
        d_turns = slide.get("dialogue_turns") or []
        cam = slide.get("camera_motion", "auto")
        if cam == "auto":
          cam = default_cam
        media_src = slide.get("media_source")
        slide_items.append(([], aud_p, slide["narration"], False, slide.get("layout") == "dialogue", cam, media_src))
        if d_turns:
          tts_tasks.append(
              synthesize_dialogue_turns(
                  d_turns,
                  aud_p,
                  cast_registry=cast_reg,
                  fallback_ar=ar_voice,
                  fallback_en=en_voice,
                  rate=tts_rate,
                  dual_voice=dual_voice,
                  tts_engine=tts_engine,
              )
          )
        else:
          tts_tasks.append(_synth_with_words(len(slide_items), slide["narration"], aud_p))

      if use_intro_outro:
        o_img_enter = os.path.join(lesson_tmp, "outro_enter.bmp")
        o_img = os.path.join(lesson_tmp, "outro.bmp")
        o_aud = os.path.join(lesson_tmp, "outro.mp3")
        o_txt = (
            "إلى هنا نصل للنهاية. نراكم في الفيديو القادم."
            if ar_lesson
            else "That wraps up this video. See you in the next one."
        )
        for stg, p_out in (("enter", o_img_enter), ("full", o_img)):
          draw_intro_outro_slide(
              course_title, lesson["title"], l_num, total, p_out,
              mode="outro", is_ar=ar_lesson, canvas_size=canvas_size,
              content_mode=content_mode, enable_characters=enable_characters, stage=stg,
              character_override=avatar_override,
          )
        slide_items.append(([o_img_enter, o_img], o_aud, o_txt, True, False, "static", None))
        tts_tasks.append(_synth_with_words(len(slide_items), o_txt, o_aud))

      loop = asyncio.get_running_loop()
      slide_illus = {}
      slide_brolls = {}
      used_assets = set()
      asset_lib = AssetLibrary(store=store, project_dir=project_dir)
      repo = StudioRepository()
      tmpl_spec = repo.get_template(template_id, mode_key=mode_cfg["key"])
      resolved_theme_id = (
          theme_id
          if (theme_id and theme_id != "auto")
          else (tmpl_spec.theme_id if tmpl_spec else "midnight_studio")
      )
      theme_spec = repo.get_theme(resolved_theme_id)

      # Pre-assign any user-uploaded image media_source directly without web search
      for s_idx, slide in enumerate(slides, 1):
        ms = slide.get("media_source")
        if isinstance(ms, dict) and ms.get("media_type") == "image" and ms.get("source_path") and os.path.exists(ms["source_path"]):
          slide_illus[s_idx] = ms["source_path"]
          used_assets.add(ms["source_path"])

      if fetch_images:
        img_tasks = []
        img_pool = ThreadPoolExecutor(max_workers=4)

        async def _fetch_slide_img(s_i, q):
          resolved_pol = license_policy or get_default_license_policy()
          slide_illus[s_i] = await loop.run_in_executor(
              img_pool,
              partial(
                  fetch_illustration_sync,
                  q,
                  None,
                  store,
                  canvas_size,
                  used_assets,
                  asset_lib,
                  style_hint=mode_cfg["key"],
                  license_policy=resolved_pol,
              ),
          )

        async def _fetch_slide_broll(s_i, bq):
          resolved_pol = license_policy or get_default_license_policy()
          vid_p = await loop.run_in_executor(
              img_pool,
              partial(
                  fetch_broll_video_sync,
                  bq,
                  canvas_size,
                  used_assets,
                  asset_lib,
                  store,
                  license_policy=resolved_pol,
              ),
          )
          if vid_p:
            slide_brolls[s_i] = vid_p

        for s_idx, slide in enumerate(slides, 1):
          if s_idx in slide_illus:
            continue
          ms = slide.get("media_source")
          if isinstance(ms, dict) and ms.get("media_type") == "video" and ms.get("source_path") and os.path.exists(ms["source_path"]):
            continue
          bq = (slide.get("broll_query") or slide.get("visual_query") or "").strip()
          if bq and (slide.get("shot_type") == "broll_fullscreen" or mode_cfg["key"] in ("cinema", "shorts", "educational", "tips", "course")):
            img_tasks.append(_fetch_slide_broll(s_idx, bq))
          # If slide already specifies a deterministic vector diagram and no photo query, skip web fetch
          if isinstance(slide.get("diagram"), dict) and not (slide.get("visual_query") or "").strip():
            continue
          q = (slide.get("visual_query") or slide.get("slide_title") or "").strip()
          if q:
            img_tasks.append(_fetch_slide_img(s_idx, q))
        try:
          await asyncio.gather(*(tts_tasks + img_tasks))
        finally:
          img_pool.shutdown(wait=False)
      else:
        await asyncio.gather(*tts_tasks)

      if cancel_check and cancel_check():
        raise JobCancelledError("Cancelled after TTS/image preparation")
      _step(
          0.35,
          f"🎨 الحلقة {l_num}: رسم المشاهد ({len(slides)}) | {len(slide_illus)} صورة + {len(slide_brolls)} B-Roll...",
          {
              "phase": "draw_slides",
              "total_slides": len(slides),
              "matched_assets": len(slide_illus),
              "broll_count": len(slide_brolls),
          },
      )

      active_pipe = bool(use_motion_pipe and HAS_OPENCV_PIPE)
      content_offset = 1 if use_intro_outro else 0
      tts_cfg = {
          "ar": ar_voice, "en": en_voice, "rate": tts_rate,
          "dual": bool(dual_voice), "engine": tts_engine,
      }
      render_cfg = {
          "canvas": list(canvas_size), "quality": quality_preset,
          "mode": content_mode, "chars": bool(enable_characters),
          "motion_pipe": active_pipe, "rtl": bool(ar_lesson),
          "avatar": avatar_override or "",
          "theme": resolved_theme_id,
          "template": tmpl_spec.template_id if tmpl_spec else "auto",
      }
      if str(watermark_text or "").strip():
        render_cfg["watermark"] = str(watermark_text).strip()

      slide_fingerprints = {}
      slide_cached_paths = {}
      for s_idx, slide in enumerate(slides, 1):
        fp = compute_segment_fingerprint(slide, tts_cfg, render_cfg, illus_path=slide_illus.get(s_idx))
        slide_fingerprints[s_idx] = fp
        if not overwrite_videos:
          slide_cached_paths[s_idx] = get_cached_segment(fp, store=store)
        else:
          slide_cached_paths[s_idx] = None
      lesson_cache_hits = sum(1 for v in slide_cached_paths.values() if v)
      if lesson_cache_hits:
        _step(
            0.44,
            f"⚡ الحلقة {l_num}: تطابق كاش ذكي لـ {lesson_cache_hits}/{len(slides)} مشهد!",
            {"phase": "cache_check", "cache_hits": lesson_cache_hits, "total_slides": len(slides)},
        )

      draw_jobs = []
      slide_frame_lists = {}
      slide_manim_clips = {}
      for s_idx, slide in enumerate(slides, 1):
        # Skip drawing slide frames on segment cache hit or direct video-clip slide
        ms = slide.get("media_source")
        is_video_clip = (
            isinstance(ms, dict)
            and ms.get("media_type") == "video"
            and ms.get("source_path")
            and os.path.exists(ms["source_path"])
        )
        if slide_cached_paths.get(s_idx) or is_video_clip:
          slide_frame_lists[s_idx] = []
          continue

        bullets = slide.get("bullet_points", [])
        pro_tip = slide.get("pro_tip", "")
        illus_p = slide_illus.get(s_idx)
        s_layout = slide.get("layout", "cards")
        s_char = (avatar_override or slide.get("character", "auto")) if enable_characters else "none"
        s_mood = slide.get("mood", "explaining")
        s_diagram = slide.get("diagram")
        s_theme = slide.get("background_theme", "auto")
        s_shot = slide.get("shot_type", "auto")
        skip_actor = bool(active_pipe)

        if slide.get("manim_formula") and is_manim_available():
          manim_clip = await loop.run_in_executor(
              None, render_manim_equation_clip, slide["manim_formula"]
          )
          if manim_clip:
            slide_manim_clips[s_idx] = manim_clip
            _LOGGER.info(
                "Compositing Manim clip %s into lesson %d slide %d",
                manim_clip, l_num, s_idx,
            )

        step_frames = []
        if len(bullets) <= 1:
          frame_p = os.path.join(lesson_tmp, f"s{s_idx}_0.bmp")
          draw_jobs.append((
              s_idx, lesson["title"], slide["slide_title"], bullets, illus_p,
              frame_p, s_idx, len(slides), pro_tip, l_num, None, True,
              s_layout, s_char, s_mood, skip_actor, s_diagram, s_theme, s_shot,
          ))
          step_frames.append(frame_p)
        else:
          for vis_k in range(1, len(bullets) + 1):
            frame_p = os.path.join(lesson_tmp, f"s{s_idx}_{vis_k}.bmp")
            draw_jobs.append((
                s_idx, lesson["title"], slide["slide_title"], bullets, illus_p,
                frame_p, s_idx, len(slides), pro_tip, l_num, vis_k, False,
                s_layout, s_char, s_mood, skip_actor, s_diagram, s_theme, s_shot,
            ))
            step_frames.append(frame_p)
          if pro_tip and str(pro_tip).strip():
            tip_frame_p = os.path.join(lesson_tmp, f"s{s_idx}_tip.bmp")
            draw_jobs.append((
                s_idx, lesson["title"], slide["slide_title"], bullets, illus_p,
                tip_frame_p, s_idx, len(slides), pro_tip, l_num, len(bullets), True,
                s_layout, s_char, s_mood, skip_actor, s_diagram, s_theme, s_shot,
            ))
            step_frames.append(tip_frame_p)
        slide_frame_lists[s_idx] = step_frames

      slide_beat_metas = {}

      def _run_draw_and_probes():
        def _draw_one(a):
          meta = draw_content_slide(
              a[1], a[2], a[3], a[4], a[5], a[6], a[7],
              pro_tip=a[8], lesson_num=a[9], visible_bullets=a[10], show_tip=a[11],
              canvas_size=canvas_size, content_mode=content_mode,
              layout=a[12], character=a[13], mood=a[14], skip_actor_overlay=a[15],
              diagram=a[16], background_theme=a[17], shot_type=a[18],
          )
          return a[0], meta

        if draw_jobs:
          with ThreadPoolExecutor(max_workers=4) as draw_pool:
            for s_i, meta in draw_pool.map(_draw_one, draw_jobs):
              if meta is not None:
                slide_beat_metas.setdefault(s_i, []).append(meta)
        with ThreadPoolExecutor(max_workers=4) as probe_pool:
          return list(probe_pool.map(get_audio_duration, [aud for _, aud, _, _, _, _, _ in slide_items]))

      durations = await loop.run_in_executor(None, _run_draw_and_probes)
      if cancel_check and cancel_check():
        raise JobCancelledError("Cancelled before video encoding")

      min_d, max_d = normalize_duration_bounds(min_duration_sec, max_duration_sec)
      q_cfg = VIDEO_QUALITY_PRESETS.get(
          quality_preset, VIDEO_QUALITY_PRESETS["متوازن (جودة عالية + سرعة ممتازة)"]
      )
      q_fps = q_cfg["fps"]
      t_trans_est = round(0.40 * q_fps) / q_fps if (q_cfg["preset"] != "ultrafast") else 0.0

      def _est_merged_total(durs_list):
        if not durs_list:
          return 0.0
        ov = sum(min(t_trans_est, durs_list[k] * 0.40, durs_list[k + 1] * 0.40) for k in range(len(durs_list) - 1)) if t_trans_est > 0 else 0.0
        return max(0.2, sum(durs_list) - ov)

      if max_d is not None and _est_merged_total(durations) > max_d + 0.25:
        while len(slides) > 1 and _est_merged_total(durations) > max_d + 0.25:
          drop_idx = content_offset + len(slides) - 1
          slides.pop()
          slide_items.pop(drop_idx)
          durations.pop(drop_idx)

        cur_total = _est_merged_total(durations)
        if cur_total > max_d + 0.25:
          import subprocess as _sp
          tempo = min(1.22, max(1.02, cur_total / max(1.0, float(max_d) - 0.15)))
          new_durations = []
          for idx_d, (item_tup, orig_d) in enumerate(zip(slide_items, durations)):
            aud_src = item_tup[1]
            fast_aud = os.path.join(lesson_tmp, f"_tempo_{idx_d}.mp3")
            try:
              _sp.run(
                  ["ffmpeg", "-y", "-i", aud_src, "-af", f"atempo={tempo:.4f}", "-c:a", "libmp3lame", "-q:a", "2", fast_aud],
                  stdout=_sp.DEVNULL, stderr=_sp.DEVNULL, check=True,
              )
              slide_items[idx_d] = (item_tup[0], fast_aud, *item_tup[2:])
              new_durations.append(get_audio_duration(fast_aud))
            except Exception:
              new_durations.append(orig_d)
          durations = new_durations

      seg_hold_pads = [0.0] * len(durations)
      if min_d is not None:
        cur_total = _est_merged_total(durations)
        if cur_total < float(min_d):
          deficit = float(min_d) - cur_total
          per_seg = deficit / max(1, len(durations))
          seg_hold_pads = [per_seg] * len(durations)

      _step(
          0.58,
          f"🎬 الحلقة {l_num}: مونتاج وتصدير الفيديو (FFmpeg{' + كاريوكي' if burn_captions else ''})...",
          {
              "phase": "ffmpeg_render",
              "cache_hits": lesson_cache_hits,
              "total_slides": len(slides),
              "matched_assets": len(slide_illus),
              "broll_count": len(slide_brolls),
          },
      )

      for s_idx in range(1, len(slides) + 1):
        _, aud_p, nar_txt, is_h, is_d, cam, media_src = slide_items[content_offset + s_idx - 1]
        slide_items[content_offset + s_idx - 1] = (
            slide_frame_lists[s_idx], aud_p, nar_txt, is_h, is_d, cam, media_src
        )

      srt_entries = []
      current_time = 0.0
      pairs = []
      seg_cache_hooks = []
      slide_sfx_cues = []
      segment_fx_opts = []
      for counter, ((frames_list, aud_p, nar_txt, is_h, is_d, cam, media_src), dur, hold_pad) in enumerate(zip(slide_items, durations, seg_hold_pads), 1):
        s_num = counter - content_offset
        beat_list = slide_beat_metas.get(s_num) or []
        if active_pipe and not is_h and beat_list:
          if is_d and isinstance(beat_list[-1], dict) and beat_list[-1].get("kind") == "dialogue":
            a_meta = beat_list[-1]
          else:
            a_meta = {"kind": "beats", "beats": [m for m in beat_list if isinstance(m, (list, tuple))]}
        else:
          a_meta = None
        m_clip = slide_manim_clips.get(s_num) if not is_h else None
        pairs.append((frames_list, aud_p, dur, is_h, is_d, cam, a_meta, media_src, m_clip))
        if not is_h and 1 <= s_num <= len(slides):
          sl_obj = slides[s_num - 1]
          slide_sfx_cues.append(sl_obj.get("sfx_cues") or [])
          lt_rgba = None
          if s_num == 1 and theme_spec is not None and active_pipe and canvas_size[0] >= 720:
            lt_w = min(560, int(canvas_size[0] * 0.48))
            lt_rgba = render_lower_third_rgba(
                lesson["title"],
                sl_obj.get("slide_title") or course_title,
                accent_rgb=theme_spec.accent,
                width=lt_w,
                height=86,
                rtl=ar_lesson,
                card_style=theme_spec.card_style,
            )
          extra_layers = (
              _build_slide_extra_layers(
                  sl_obj,
                  s_num=s_num,
                  mode_key=mode_cfg["key"],
                  theme_spec=theme_spec,
                  canvas_size=canvas_size,
                  ar_lesson=ar_lesson,
                  has_lower_third=(lt_rgba is not None),
                  has_manim=bool(m_clip),
                  watermark_text=watermark_text,
              )
              if active_pipe
              else []
          )
          th_clip = None
          if active_pipe and enable_characters and is_talking_head_configured():
            s_char_eff = avatar_override or sl_obj.get("character", "auto")
            if s_char_eff and s_char_eff != "none":
              portrait_p = None
              if isinstance(s_char_eff, str) and s_char_eff.startswith(CUSTOM_AVATAR_PREFIX):
                portrait_p = s_char_eff[len(CUSTOM_AVATAR_PREFIX) :]
              else:
                cp = repo.get_character_pack(s_char_eff)
                if cp and cp.portrait_path:
                  portrait_p = cp.portrait_path
              if portrait_p and os.path.isfile(portrait_p):
                th_clip = synthesize_talking_head_clip(portrait_p, aud_p)

          sl_shot = sl_obj.get("shot_type", "auto")
          sl_fullbleed = (sl_obj.get("layout") == "cinema") or (
              sl_shot == "broll_fullscreen" and sl_obj.get("layout") not in ("comparison", "dialogue")
          )
          segment_fx_opts.append({
              "theme_spec": theme_spec,
              "post_fx": sl_obj.get("post_fx") or (list(tmpl_spec.post_fx) if tmpl_spec else []),
              "broll_video_path": slide_brolls.get(s_num),
              "lower_third_rgba": lt_rgba,
              "extra_layers": extra_layers,
              "shot_type": sl_shot,
              "extra_hold_sec": hold_pad,
              "word_timings": word_timings_by_idx.get(counter),
              "talking_head_clip": th_clip,
              "is_fullbleed": sl_fullbleed,
          })
          fp = slide_fingerprints[s_num]
          cached_p = slide_cached_paths.get(s_num) if hold_pad <= 0.01 else None
          seg_cache_hooks.append((
              cached_p,
              lambda seg_p, s_dur, _fp=fp: store_cached_segment(_fp, project_key, l_num, seg_p, s_dur, store=store),
          ))
        else:
          slide_sfx_cues.append([])
          segment_fx_opts.append({"extra_hold_sec": hold_pad} if hold_pad > 0.01 else None)
          seg_cache_hooks.append((None, None))
        if generate_srt:
          srt_line = f"{RLM}{isolate_ltr_in_rtl(nar_txt)}" if is_arabic(nar_txt) else nar_txt
          srt_entries.append(
              f"{counter}\n{format_srt_time(current_time)} --> {format_srt_time(current_time + dur + hold_pad)}\n{srt_line}\n"
          )
        current_time += (dur + hold_pad)

      q_fps = VIDEO_QUALITY_PRESETS.get(
          quality_preset, VIDEO_QUALITY_PRESETS["متوازن (جودة عالية + سرعة ممتازة)"]
      )["fps"]
      is_vertical_canvas = canvas_size[1] > canvas_size[0]
      timeline = build_episode_timeline(
          lesson,
          slide_items,
          [d + p for d, p in zip(durations, seg_hold_pads)],
          canvas_size=canvas_size,
          fps=q_fps,
          bgm_path=bg_wav_path if add_music else None,
          word_timings_by_idx=word_timings_by_idx or None,
          max_words_per_cue=4 if is_vertical_canvas else 7,
      )
      timeline_path = os.path.join(project_dir, f"timeline_l{l_num:02d}.json")
      with open(timeline_path, "w", encoding="utf-8") as tf:
        json.dump(timeline.to_dict(), tf, ensure_ascii=False, indent=2)

      ass_path = None
      if burn_captions and timeline.subtitles:
        ass_path = os.path.join(lesson_tmp, f"l{l_num:02d}.ass")
        use_karaoke = (
            bool(karaoke_captions)
            if karaoke_captions is not None
            else bool(is_vertical_canvas or word_timings_by_idx)
        )
        write_ass_subtitles(timeline.subtitles, ass_path, canvas_size=canvas_size, karaoke=use_karaoke)

      await loop.run_in_executor(
          None,
          build_video_ffmpeg_direct,
          pairs,
          video_path,
          add_music,
          lesson_tmp,
          bg_wav_path,
          quality_preset,
          ar_lesson,
          active_pipe,
          lesson_concurrency,
          canvas_size,
          seg_cache_hooks,
          enable_sfx,
          slide_sfx_cues,
          segment_fx_opts,
          ass_path,
      )

      lesson["actual_duration_seconds"] = int(current_time)

      if generate_srt:
        write_srt_from_cues(timeline.subtitles, srt_path)

      try:
        thumb_path = os.path.join(project_dir, f"thumb_l{l_num:02d}.jpg")
        first_slide = slides[0] if slides else {}
        thumb_char = avatar_override or first_slide.get("character", "teacher") if enable_characters else "none"
        badge = f"{l_num}/{total}" if total > 1 else course_title[:24]
        generate_episode_thumbnail(
            lesson["title"],
            thumb_path,
            subtitle=str(first_slide.get("slide_title") or ""),
            badge_text=badge,
            character=thumb_char,
            theme_spec=theme_spec,
            canvas_size=canvas_size,
            is_ar=ar_lesson,
        )
        meta_path = os.path.join(project_dir, f"publish_meta_l{l_num:02d}.json")
        pub_meta = build_publish_metadata(course_title, lesson, timeline_dict=timeline.to_dict(), is_ar=ar_lesson)
        with open(meta_path, "w", encoding="utf-8") as mf:
          json.dump(pub_meta, mf, ensure_ascii=False, indent=2)
      except Exception as meta_err:
        _LOGGER.debug("Skipping thumbnail/metadata export for lesson %d: %s", l_num, meta_err)

      if used_assets_sink is not None:
        used_assets_sink.update(used_assets)

      _step(
          1.0,
          f"✅ الحلقة {l_num}: جاهز ({int(current_time)} ثانية)",
          {
              "phase": "ffmpeg_render",
              "lesson_status": "done",
              "duration_sec": int(current_time),
              "cache_hits": lesson_cache_hits,
              "total_slides": len(slides),
          },
      )
      return l_num, lesson["title"], False
    finally:
      shutil.rmtree(lesson_tmp, ignore_errors=True)


async def render_playlist_turbo(
    plan,
    project_dir,
    ar_voice,
    en_voice=None,
    add_music=True,
    use_intro_outro=True,
    progress_bar=None,
    status_box=None,
    tts_rate="+0%",
    overwrite_videos=False,
    generate_srt=False,
    fetch_images=False,
    quality_preset="متوازن (جودة عالية + سرعة ممتازة)",
    canvas_size=(1280, 720),
    content_mode="كورس احترافي (Course)",
    enable_characters=True,
    dual_voice=True,
    tts_engine="edge",
    use_motion_pipe=True,
    store=None,
    project_key=None,
    output_language=None,
    on_progress=None,
    cancel_check=None,
    burn_captions=False,
    avatar_override=None,
    template_id=None,
    theme_id=None,
    enable_sfx=True,
    karaoke_captions=None,
    min_duration_sec=None,
    max_duration_sec=None,
    license_policy=None,
    used_assets_sink=None,
    watermark_text="",
):
  en_voice = en_voice or ar_voice
  resolved_template_id = template_id or plan.get("template_id", "auto")
  resolved_theme_id = theme_id or plan.get("theme_id", "auto")
  resolved_watermark = str(watermark_text or plan.get("watermark_text") or "").strip()
  resolved_karaoke = plan.get("karaoke_captions") if karaoke_captions is None else karaoke_captions
  resolved_min_dur = min_duration_sec if min_duration_sec is not None else plan.get("min_duration_sec")
  resolved_max_dur = max_duration_sec if max_duration_sec is not None else plan.get("max_duration_sec")
  resolved_license_policy = license_policy or plan.get("license_policy") or get_default_license_policy()
  lessons = plan["lessons"]
  total = len(lessons)
  course_title = plan["playlist_title"]
  mode_cfg = CONTENT_MODES.get(content_mode, CONTENT_MODES["كورس احترافي (Course)"])
  default_mood = mode_cfg.get("bgm_mood", "calm")
  cpu_cnt = os.cpu_count() or 4
  lesson_concurrency = 1 if cpu_cnt <= 4 else min(3, max(1, cpu_cnt // 2))
  sem = asyncio.Semaphore(lesson_concurrency)
  emit = on_progress or StreamlitProgressAdapter(progress_bar=progress_bar, status_box=status_box)

  bg_wav_paths = {}
  if add_music:
    for lesson in lessons:
      mood = lesson.get("bgm_mood") or default_mood
      if mood != "none" and mood not in bg_wav_paths:
        bg_wav_paths[mood] = ensure_bg_music_wav(project_dir, bgm_mood=mood)

  emit(
      ProgressEvent(
          stage="render",
          message=f"⚡ جاري إنتاج {total} فيديو بسرعة فائقة (توليد متوازٍ للصوت والفيديو)...",
          progress=0.0,
          total_lessons=total,
          details={
              "phase": "prepare",
              "total_lessons": total,
              "tts_engine": tts_engine,
              "voice": ar_voice,
              "canvas": f"{canvas_size[0]}x{canvas_size[1]}",
              "content_mode": mode_cfg["key"],
              "total_slides": sum(len(l.get("slides") or []) for l in lessons),
          },
      )
  )
  completed_count = 0
  lesson_progress = {int(l["lesson_number"]): 0.0 for l in lessons}
  lesson_titles = {int(l["lesson_number"]): l.get("title", "") for l in lessons}
  lesson_durs = {int(l["lesson_number"]): l.get("estimated_duration_seconds") for l in lessons}
  project_used_assets = set()

  def _on_lesson_step(l_num: int, frac: float, msg: str, step_details=None):
    lesson_progress[int(l_num)] = max(lesson_progress.get(int(l_num), 0.0), float(frac))
    overall = sum(lesson_progress.values()) / max(total, 1)
    det = {
        "lesson_number": int(l_num),
        "lesson_title": lesson_titles.get(int(l_num), ""),
        "lesson_progress": lesson_progress[int(l_num)],
        "total_lessons": total,
        **(step_details or {}),
    }
    emit(
        ProgressEvent(
            stage="render",
            message=msg,
            progress=min(0.99, overall),
            lesson_number=l_num,
            total_lessons=total,
            details=det,
        )
    )

  try:
    tasks = [
        asyncio.create_task(
            _render_single_lesson(
                lesson, total, course_title, project_dir, ar_voice, en_voice,
                add_music and (lesson.get("bgm_mood") or default_mood) != "none",
                bg_wav_paths.get(lesson.get("bgm_mood") or default_mood),
                use_intro_outro, tts_rate, overwrite_videos,
                generate_srt, fetch_images, quality_preset, canvas_size, content_mode,
                sem, enable_characters=enable_characters, dual_voice=dual_voice,
                tts_engine=tts_engine, use_motion_pipe=use_motion_pipe, store=store,
                lesson_concurrency=lesson_concurrency,
                project_key=project_key or "",
                cancel_check=cancel_check,
                burn_captions=burn_captions,
                on_lesson_step=_on_lesson_step,
                avatar_override=avatar_override,
                template_id=resolved_template_id,
                theme_id=resolved_theme_id,
                enable_sfx=enable_sfx,
                karaoke_captions=resolved_karaoke,
                min_duration_sec=resolved_min_dur,
                max_duration_sec=resolved_max_dur,
                license_policy=resolved_license_policy,
                used_assets_sink=project_used_assets,
                watermark_text=resolved_watermark,
            )
        )
        for lesson in lessons
    ]

    for coro in asyncio.as_completed(tasks):
      l_num, l_title, skipped = await coro
      completed_count += 1
      lesson_progress[int(l_num)] = 1.0
      msg = (
          f"⏭️ تم تخطي الفيديو {l_num} (مكتمل مسبقاً) ({completed_count}/{total})"
          if skipped
          else f"✅ تم إنتاج الفيديو ({l_num}/{total}): {l_title}"
      )
      emit(
          ProgressEvent(
              stage="render",
              message=msg,
              progress=completed_count / max(total, 1),
              lesson_number=l_num,
              total_lessons=total,
              details={
                  "phase": "ffmpeg_render",
                  "lesson_number": int(l_num),
                  "lesson_title": l_title,
                  "lesson_progress": 1.0,
                  "lesson_status": "cached" if skipped else "done",
                  "completed_lessons": completed_count,
                  "total_lessons": total,
                  "duration_sec": lesson_durs.get(int(l_num)),
              },
          )
      )
  finally:
    for wav_p in bg_wav_paths.values():
      if wav_p and os.path.exists(wav_p):
        try:
          os.remove(wav_p)
        except OSError:
          pass

  with open(os.path.join(project_dir, "playlist_plan.json"), "w", encoding="utf-8") as jf:
    json.dump(plan, jf, ensure_ascii=False, indent=4)

  if store is not None and hasattr(store, "build_attributions_text") and project_used_assets:
    try:
      attr_text = store.build_attributions_text(sorted(project_used_assets))
      if attr_text and attr_text.strip():
        os.makedirs(project_dir, exist_ok=True)
        with open(os.path.join(project_dir, "attribution.txt"), "w", encoding="utf-8") as af:
          af.write(attr_text + "\n")
    except Exception as err:
      _LOGGER.debug("Skipping attribution.txt export: %s", err)

  if store is not None and project_key:
    resolved_lang = output_language
    if not resolved_lang:
      existing_proj = store.get_project(project_key)
      resolved_lang = existing_proj.get("output_language", "") if existing_proj else ""
    store.upsert_project(
        project_key, course_title, content_mode, resolved_lang, canvas_size, plan=plan
    )
  prune_disk_caches(store=store)
