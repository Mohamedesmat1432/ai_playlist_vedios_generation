"""Parallel Lesson & Playlist Production Orchestrator."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
import json
import os
import re
import shutil

from assets.cast import CastRegistry
from assets.library import AssetLibrary
from audio.dialogue_synth import synthesize_dialogue_turns
from audio.tts_router import generate_tts, get_audio_duration
from config import get_logger
from engine.cache import (
    compute_segment_fingerprint,
    get_cached_segment,
    prune_disk_caches,
    store_cached_segment,
)
from engine.events import ProgressEvent, StreamlitProgressAdapter
from engine.jobs import JobCancelledError
from schemas.plan import CONTENT_MODES, VIDEO_QUALITY_PRESETS
from video.manim_bridge import is_manim_available, render_manim_equation_clip
from video.master import build_video_ffmpeg_direct, ensure_bg_music_wav, format_srt_time
from video.motion_pipe import HAS_OPENCV_PIPE
from video.subtitles import burn_ass_subtitles_ffmpeg, write_ass_subtitles, write_srt_from_cues
from video.timeline_builder import build_episode_timeline
from visuals.image_fetcher import fetch_illustration_sync
from visuals.layouts import draw_content_slide, draw_intro_outro_slide
from visuals.text_bidi import RLM, is_arabic, isolate_ltr_in_rtl

_LOGGER = get_logger("video.pipeline")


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

    def _step(frac: float, msg: str):
      if on_lesson_step:
        on_lesson_step(l_num, frac, msg)

    lesson_tmp = os.path.join(project_dir, f"_tmp_l{l_num}")
    os.makedirs(lesson_tmp, exist_ok=True)
    try:
      _step(0.05, f"🎙️ الحلقة {l_num}: توليد الصوت وجلب الوسائط...")
      slides = lesson.get("slides", [])
      ar_lesson = is_arabic(lesson["title"]) or any(is_arabic(s.get("narration", "")) for s in slides)
      mode_cfg = CONTENT_MODES.get(content_mode, CONTENT_MODES["كورس احترافي (Course)"])
      default_cam = mode_cfg.get("default_camera", "zoom_in")

      tts_tasks = []
      slide_items = []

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
          )
        tts_tasks.append(
            generate_tts(i_txt, i_aud, ar_voice, en_voice, rate=tts_rate, dual_voice=dual_voice, tts_engine=tts_engine)
        )
        slide_items.append(([i_img_enter, i_img], i_aud, i_txt, True, False, "static", None))

      cast_reg = CastRegistry()
      for s_idx, slide in enumerate(slides, 1):
        aud_p = os.path.join(lesson_tmp, f"s{s_idx}.mp3")
        d_turns = slide.get("dialogue_turns") or []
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
          tts_tasks.append(
              generate_tts(
                  slide["narration"], aud_p, ar_voice, en_voice, rate=tts_rate, dual_voice=dual_voice, tts_engine=tts_engine
              )
          )
        cam = slide.get("camera_motion", "auto")
        if cam == "auto":
          cam = default_cam
        media_src = slide.get("media_source")
        slide_items.append(([], aud_p, slide["narration"], False, slide.get("layout") == "dialogue", cam, media_src))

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
          )
        tts_tasks.append(
            generate_tts(o_txt, o_aud, ar_voice, en_voice, rate=tts_rate, dual_voice=dual_voice, tts_engine=tts_engine)
        )
        slide_items.append(([o_img_enter, o_img], o_aud, o_txt, True, False, "static", None))

      loop = asyncio.get_running_loop()
      slide_illus = {}
      used_assets = set()
      asset_lib = AssetLibrary(store=store, project_dir=project_dir)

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
          slide_illus[s_i] = await loop.run_in_executor(
              img_pool,
              fetch_illustration_sync,
              q,
              None,
              store,
              canvas_size,
              used_assets,
              asset_lib,
          )

        for s_idx, slide in enumerate(slides, 1):
          if s_idx in slide_illus:
            continue
          ms = slide.get("media_source")
          if isinstance(ms, dict) and ms.get("media_type") == "video" and ms.get("source_path") and os.path.exists(ms["source_path"]):
            continue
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
      _step(0.35, f"🎨 الحلقة {l_num}: رسم المشاهد والرسومات التوضيحية...")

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
      }

      slide_fingerprints = {}
      slide_cached_paths = {}
      for s_idx, slide in enumerate(slides, 1):
        fp = compute_segment_fingerprint(slide, tts_cfg, render_cfg, illus_path=slide_illus.get(s_idx))
        slide_fingerprints[s_idx] = fp
        if not overwrite_videos:
          slide_cached_paths[s_idx] = get_cached_segment(fp, store=store)
        else:
          slide_cached_paths[s_idx] = None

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
        s_char = slide.get("character", "auto") if enable_characters else "none"
        s_mood = slide.get("mood", "explaining")
        s_diagram = slide.get("diagram")
        s_theme = slide.get("background_theme", "auto")
        skip_actor = bool(active_pipe and s_layout != "cinema")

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
              s_layout, s_char, s_mood, skip_actor, s_diagram, s_theme,
          ))
          step_frames.append(frame_p)
        else:
          for vis_k in range(1, len(bullets) + 1):
            frame_p = os.path.join(lesson_tmp, f"s{s_idx}_{vis_k}.bmp")
            draw_jobs.append((
                s_idx, lesson["title"], slide["slide_title"], bullets, illus_p,
                frame_p, s_idx, len(slides), pro_tip, l_num, vis_k, False,
                s_layout, s_char, s_mood, skip_actor, s_diagram, s_theme,
            ))
            step_frames.append(frame_p)
          if pro_tip and str(pro_tip).strip():
            tip_frame_p = os.path.join(lesson_tmp, f"s{s_idx}_tip.bmp")
            draw_jobs.append((
                s_idx, lesson["title"], slide["slide_title"], bullets, illus_p,
                tip_frame_p, s_idx, len(slides), pro_tip, l_num, len(bullets), True,
                s_layout, s_char, s_mood, skip_actor, s_diagram, s_theme,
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
              diagram=a[16], background_theme=a[17],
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
      _step(0.58, f"🎬 الحلقة {l_num}: مونتاج وتصدير الفيديو (FFmpeg)...")

      for s_idx in range(1, len(slides) + 1):
        _, aud_p, nar_txt, is_h, is_d, cam, media_src = slide_items[content_offset + s_idx - 1]
        slide_items[content_offset + s_idx - 1] = (
            slide_frame_lists[s_idx], aud_p, nar_txt, is_h, is_d, cam, media_src
        )

      srt_entries = []
      current_time = 0.0
      pairs = []
      seg_cache_hooks = []
      for counter, ((frames_list, aud_p, nar_txt, is_h, is_d, cam, media_src), dur) in enumerate(zip(slide_items, durations), 1):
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
          fp = slide_fingerprints[s_num]
          cached_p = slide_cached_paths.get(s_num)
          seg_cache_hooks.append((
              cached_p,
              lambda seg_p, s_dur, _fp=fp: store_cached_segment(_fp, project_key, l_num, seg_p, s_dur, store=store),
          ))
        else:
          seg_cache_hooks.append((None, None))
        if generate_srt:
          srt_line = f"{RLM}{isolate_ltr_in_rtl(nar_txt)}" if is_arabic(nar_txt) else nar_txt
          srt_entries.append(
              f"{counter}\n{format_srt_time(current_time)} --> {format_srt_time(current_time + dur)}\n{srt_line}\n"
          )
        current_time += dur

      q_fps = VIDEO_QUALITY_PRESETS.get(
          quality_preset, VIDEO_QUALITY_PRESETS["متوازن (جودة عالية + سرعة ممتازة)"]
      )["fps"]
      timeline = build_episode_timeline(
          lesson,
          slide_items,
          durations,
          canvas_size=canvas_size,
          fps=q_fps,
          bgm_path=bg_wav_path if add_music else None,
      )
      timeline_path = os.path.join(project_dir, f"timeline_l{l_num:02d}.json")
      with open(timeline_path, "w", encoding="utf-8") as tf:
        json.dump(timeline.to_dict(), tf, ensure_ascii=False, indent=2)

      raw_render_mp4 = os.path.join(lesson_tmp, "pre_burn.mp4") if burn_captions else video_path
      await loop.run_in_executor(
          None,
          build_video_ffmpeg_direct,
          pairs,
          raw_render_mp4,
          add_music,
          lesson_tmp,
          bg_wav_path,
          quality_preset,
          ar_lesson,
          active_pipe,
          lesson_concurrency,
          canvas_size,
          seg_cache_hooks,
      )
      if burn_captions and timeline.subtitles:
        ass_path = os.path.join(lesson_tmp, f"l{l_num:02d}.ass")
        write_ass_subtitles(timeline.subtitles, ass_path, canvas_size=canvas_size)
        await loop.run_in_executor(
            None, burn_ass_subtitles_ffmpeg, raw_render_mp4, ass_path, video_path
        )
      elif burn_captions and os.path.exists(raw_render_mp4):
        shutil.move(raw_render_mp4, video_path)

      lesson["actual_duration_seconds"] = int(current_time)

      if generate_srt:
        write_srt_from_cues(timeline.subtitles, srt_path)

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
):
  en_voice = en_voice or ar_voice
  lessons = plan["lessons"]
  total = len(lessons)
  course_title = plan["playlist_title"]
  mode_cfg = CONTENT_MODES.get(content_mode, CONTENT_MODES["كورس احترافي (Course)"])
  default_mood = mode_cfg.get("bgm_mood", "calm")
  lesson_concurrency = min(3, max(1, (os.cpu_count() or 4) // 2))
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
      )
  )
  completed_count = 0
  lesson_progress = {int(l["lesson_number"]): 0.0 for l in lessons}

  def _on_lesson_step(l_num: int, frac: float, msg: str):
    lesson_progress[int(l_num)] = max(lesson_progress.get(int(l_num), 0.0), float(frac))
    overall = sum(lesson_progress.values()) / max(total, 1)
    emit(
        ProgressEvent(
            stage="render",
            message=msg,
            progress=min(0.99, overall),
            lesson_number=l_num,
            total_lessons=total,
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

  if store is not None and project_key:
    resolved_lang = output_language
    if not resolved_lang:
      existing_proj = store.get_project(project_key)
      resolved_lang = existing_proj.get("output_language", "") if existing_proj else ""
    store.upsert_project(
        project_key, course_title, content_mode, resolved_lang, canvas_size, plan=plan
    )
  prune_disk_caches(store=store)
