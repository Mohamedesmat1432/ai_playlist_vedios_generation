"""Unit tests for UI/UX data adapters (1-click presets, episode gallery scanner, cache stats, store list_projects)."""

import json
import os
import tempfile
import unittest

from tests._stubs import install_optional_media_stubs

install_optional_media_stubs()

from assets.repo import ThemeSpec  # noqa: E402
from db.store import StudioStore  # noqa: E402
from schemas.plan import ASPECT_OPTIONS, CONTENT_MODES, VIDEO_QUALITY_PRESETS  # noqa: E402
from ui.studio_panels import (  # noqa: E402
    SOCIAL_CREATOR_PRESETS,
    add_storyboard_slide,
    apply_brand_kit_to_state,
    apply_creator_preset_to_state,
    build_live_telemetry_view_model,
    build_pipeline_phases_html,
    build_studio_stepper_html,
    build_theme_swatch_html,
    clear_disk_caches,
    clear_slide_media,
    compute_cache_stats,
    compute_plan_cache_hits,
    delete_storyboard_slide,
    filter_plan_selected_episodes,
    format_social_publish_package,
    load_episode_subtitle_rows,
    move_storyboard_slide,
    render_instant_slide_preview_png,
    save_and_reburn_episode_subtitles,
    scan_project_episodes,
    sync_shorts_creative_defaults,
)


class UIPanelsTests(unittest.TestCase):

  def test_creator_presets_match_exact_schema_keys(self):
    self.assertGreaterEqual(len(SOCIAL_CREATOR_PRESETS), 4)
    for pid, spec in SOCIAL_CREATOR_PRESETS.items():
      vals = spec["values"]
      self.assertIn(vals["ui_content_mode"], CONTENT_MODES, msg=f"Bad mode in {pid}")
      self.assertIn(vals["ui_aspect_choice"], ASPECT_OPTIONS, msg=f"Bad aspect in {pid}")
      self.assertIn(vals["ui_video_quality"], VIDEO_QUALITY_PRESETS, msg=f"Bad quality in {pid}")

    state = {}
    self.assertTrue(apply_creator_preset_to_state(state, "reels_tiktok"))
    self.assertTrue(state["ui_burn_captions"])
    self.assertTrue(state["ui_karaoke_captions"])
    self.assertEqual(state["ui_max_duration"], 55)
    self.assertFalse(apply_creator_preset_to_state(state, "nonexistent_preset"))

  def test_scan_project_episodes_matches_thumbs_srts_meta_and_attribution(self):
    with tempfile.TemporaryDirectory() as tmp:
      with open(os.path.join(tmp, "Lesson_01_Intro.mp4"), "wb") as fh:
        fh.write(b"0" * 4096)
      with open(os.path.join(tmp, "Lesson_01_Intro.srt"), "w", encoding="utf-8") as fh:
        fh.write("1\n00:00:00,000 --> 00:00:01,000\nHi\n")
      with open(os.path.join(tmp, "thumb_l01.jpg"), "wb") as fh:
        fh.write(b"jpgbytes")
      with open(os.path.join(tmp, "publish_meta_l01.json"), "w", encoding="utf-8") as fh:
        json.dump({"title": "Intro Episode", "description": "00:00 - Intro"}, fh)
      with open(os.path.join(tmp, "attribution.txt"), "w", encoding="utf-8") as fh:
        fh.write("- Asset by Bob (CC-BY 4.0)\n")

      scanned = scan_project_episodes(tmp)
      self.assertEqual(len(scanned["episodes"]), 1)
      ep = scanned["episodes"][0]
      self.assertEqual(ep["lesson_number"], 1)
      self.assertTrue(ep["srt_path"].endswith(".srt"))
      self.assertTrue(ep["thumb_path"].endswith("thumb_l01.jpg"))
      self.assertEqual(ep["publish_meta"]["title"], "Intro Episode")
      self.assertIn("CC-BY 4.0", scanned["attribution_text"])

  def test_compute_and_clear_disk_caches(self):
    with tempfile.TemporaryDirectory() as tmp:
      c_img = os.path.join(tmp, "img")
      c_tts = os.path.join(tmp, "tts")
      os.makedirs(c_img, exist_ok=True)
      os.makedirs(c_tts, exist_ok=True)
      with open(os.path.join(c_img, "a.jpg"), "wb") as fh:
        fh.write(b"x" * 2048)
      with open(os.path.join(c_tts, "b.mp3"), "wb") as fh:
        fh.write(b"y" * 2048)

      dirs = {"image_cache": c_img, "tts_cache": c_tts}
      stats = compute_cache_stats(cache_dirs=dirs)
      self.assertEqual(stats["total_files"], 2)
      cleared = clear_disk_caches(cache_dirs=dirs)
      self.assertEqual(cleared["removed_files"], 2)
      self.assertEqual(compute_cache_stats(cache_dirs=dirs)["total_files"], 0)

  def test_store_list_projects_excludes_src_cache(self):
    with tempfile.TemporaryDirectory() as tmp:
      store = StudioStore(db_path=os.path.join(tmp, "ui.db"))
      store.upsert_project("src_abc_ara", "Cache", "Course", "Arabic", (1280, 720), extracted_text="raw")
      store.upsert_project("my_course_1", "Python Course", "Course", "English", (1920, 1080), plan={"lessons": []})
      rows = store.list_projects()
      self.assertEqual(len(rows), 1)
      self.assertEqual(rows[0]["project_key"], "my_course_1")
      self.assertTrue(rows[0]["has_plan"])

  def test_theme_swatch_html_rendering(self):
    html = build_theme_swatch_html(ThemeSpec(theme_id="neon", name_ar="نيون", name_en="Neon"))
    self.assertIn("neon", html)
    self.assertIn("نيون", html)

  def test_storyboard_slide_crud_reordering_and_selective_episodes(self):
    base_plan = {
        "schema_version": 2,
        "playlist_title": "Tier1 Studio",
        "content_mode": "shorts",
        "lessons": [
            {
                "lesson_number": 1,
                "title": "Ep One",
                "estimated_duration_seconds": 30,
                "slides": [
                    {
                        "slide_title": "Hook",
                        "bullet_points": ["First"],
                        "narration": "Hook narration",
                        "floating_badge": "HOT TIP",
                        "media_source": {"source_path": "/tmp/a.mp4", "media_type": "video"},
                    }
                ],
            },
            {
                "lesson_number": 2,
                "title": "Ep Two",
                "estimated_duration_seconds": 30,
                "slides": [{"slide_title": "Outro", "bullet_points": ["End"], "narration": "End narration"}],
            },
        ],
    }
    p2 = add_storyboard_slide(base_plan, 0, after_idx=0, is_ar=False)
    self.assertEqual(len(p2["lessons"][0]["slides"]), 2)
    self.assertEqual(p2["lessons"][0]["slides"][0]["floating_badge"], "HOT TIP")

    p3 = move_storyboard_slide(p2, 0, 1, -1)
    self.assertEqual(p3["lessons"][0]["slides"][1]["slide_title"], "Hook")

    clear_slide_media(p3["lessons"][0]["slides"][1])
    self.assertIsNone(p3["lessons"][0]["slides"][1].get("media_source"))

    p4 = delete_storyboard_slide(p3, 0, 0)
    self.assertEqual(len(p4["lessons"][0]["slides"]), 1)
    # Deleting the last remaining slide is safely prevented
    p5 = delete_storyboard_slide(p4, 0, 0)
    self.assertEqual(len(p5["lessons"][0]["slides"]), 1)

    filtered = filter_plan_selected_episodes(p5, [1])
    self.assertEqual(filtered["total_lessons"], 1)
    self.assertEqual(filtered["lessons"][0]["title"], "Ep Two")

  def test_instant_slide_preview_png_supports_safe_zone_and_badge(self):
    import io
    from PIL import Image

    png_bytes = render_instant_slide_preview_png(
        {
            "slide_title": "Fast Hook Slide",
            "bullet_points": ["Step 1", "Step 2"],
            "floating_badge": "🔥 WATCH THIS",
            "pro_tip": "Use local preview",
            "layout": "cards",
        },
        lesson_title="Shorts Demo",
        slide_idx=1,
        total_slides=2,
        canvas_size=(720, 1280),
        content_mode="shorts",
        show_safe_zone=True,
        ar=False,
    )
    self.assertTrue(png_bytes.startswith(b"\x89PNG"))
    with Image.open(io.BytesIO(png_bytes)) as im:
      self.assertEqual(im.size, (720, 1280))

  def test_brand_kit_sqlite_crud_and_state_application(self):
    with tempfile.TemporaryDirectory() as tmp:
      store = StudioStore(db_path=os.path.join(tmp, "bk.db"))
      saved = store.upsert_brand_kit(
          kit_id="py_shorts",
          name="Python Shorts",
          watermark_text="@PyDaily",
          theme_id="midnight_studio",
          template_id="reels_viral",
          tts_rate="+10%",
          burn_captions=True,
      )
      self.assertEqual(saved["watermark_text"], "@PyDaily")
      self.assertEqual(len(store.list_brand_kits()), 1)

      state = {}
      ok = apply_brand_kit_to_state(
          state,
          store.get_brand_kit("py_shorts"),
          tmpl_labels=["تلقائي (auto)", "ريـلز سريع (reels_viral)"],
          theme_labels=["تلقائي (auto)", "الاستوديو الليلي (midnight_studio)"],
      )
      self.assertTrue(ok)
      self.assertEqual(state["ui_watermark_text"], "@PyDaily")
      self.assertEqual(state["ui_tts_rate"], "+10%")
      self.assertTrue(state["ui_burn_captions"])
      self.assertEqual(state["ui_template_sel"], "ريـلز سريع (reels_viral)")
      self.assertEqual(state["ui_theme_sel"], "الاستوديو الليلي (midnight_studio)")

      self.assertTrue(store.delete_brand_kit("py_shorts"))
      self.assertEqual(store.list_brand_kits(), [])

  def test_plan_cache_hits_and_pipeline_watermark_layer(self):
    from engine.cache import compute_segment_fingerprint, store_cached_segment  # noqa: E402
    from video.pipeline import _build_slide_extra_layers  # noqa: E402

    slide1 = {"slide_title": "S1", "bullet_points": ["A"], "narration": "One"}
    slide2 = {"slide_title": "S2", "bullet_points": ["B"], "narration": "Two"}
    plan = {"lessons": [{"lesson_number": 1, "title": "Ep1", "slides": [slide1, slide2]}]}
    t_cfg = {"ar": "v1"}
    r_cfg = {"canvas": [1280, 720]}

    with tempfile.TemporaryDirectory() as tmp:
      store = StudioStore(db_path=os.path.join(tmp, "cache.db"))
      seg_dir = os.path.join(tmp, "segs")
      os.makedirs(seg_dir, exist_ok=True)
      fake_mkv = os.path.join(tmp, "seg.mkv")
      with open(fake_mkv, "wb") as fh:
        fh.write(b"x" * 2048)

      fp1 = compute_segment_fingerprint(slide1, t_cfg, r_cfg)
      store_cached_segment(fp1, "p1", 1, fake_mkv, 4.0, store=store, cache_dir=seg_dir)
      stats = compute_plan_cache_hits(plan, [0], tts_cfg=t_cfg, render_cfg=r_cfg, store=store, cache_dir=seg_dir)
      self.assertEqual(stats["total_slides"], 2)
      self.assertEqual(stats["cached_slides"], 1)
      self.assertEqual(stats["fresh_slides"], 1)
      self.assertEqual(stats["cache_pct"], 50.0)

    layers = _build_slide_extra_layers(
        slide1,
        s_num=1,
        mode_key="shorts",
        theme_spec=ThemeSpec(theme_id="t", name_ar="ت", name_en="T"),
        canvas_size=(720, 1280),
        ar_lesson=False,
        has_lower_third=False,
        has_manim=False,
        watermark_text="@MyBrand",
    )
    self.assertEqual(len(layers), 2)

  def test_subtitle_edit_reburn_publish_package_and_stepper(self):
    import shutil
    import subprocess
    from video.subtitles import parse_srt_to_cues  # noqa: E402

    stepper_ar = build_studio_stepper_html(True, True, False, ui_lang="ar")
    self.assertIn("✅", stepper_ar)
    self.assertIn("🔵", stepper_ar)
    stepper_en = build_studio_stepper_html(True, False, False, ui_lang="en")
    self.assertIn("Source & Idea", stepper_en)

    pkg = format_social_publish_package(
        {
            "filename": "Lesson_01.mp4",
            "publish_meta": {
                "title": "Docker Quick Guide",
                "description": "Learn containers fast.\n00:00 - Intro",
                "hashtags": ["#docker", "#devops"],
                "chapters": [{"timestamp": "00:00", "title": "Intro"}],
            },
        },
        attribution_text="- BG by Alice (CC-BY 4.0)",
    )
    self.assertIn("Docker Quick Guide", pkg["youtube_body"])
    self.assertIn("Credits / Attributions:", pkg["youtube_body"])
    self.assertIn("#docker", pkg["short_caption"])
    self.assertIn("00:00 - Intro", pkg["chapters"])

    with tempfile.TemporaryDirectory() as tmp:
      srt_p = os.path.join(tmp, "Lesson_01_Test.srt")
      mp4_p = os.path.join(tmp, "Lesson_01_Test.mp4")
      with open(srt_p, "w", encoding="utf-8") as fh:
        fh.write("1\n00:00:00,100 --> 00:00:01,200\nOriginal Caption\n")
      rows = load_episode_subtitle_rows({"lesson_number": 1, "mp4_path": mp4_p, "srt_path": srt_p})
      self.assertEqual(len(rows), 1)
      self.assertEqual(rows[0]["text"], "Original Caption")

      edited = [{"index": 1, "start_sec": 0.1, "end_sec": 1.2, "text": "Edited Caption"}]
      res_srt = save_and_reburn_episode_subtitles({"lesson_number": 1, "mp4_path": "", "srt_path": srt_p}, edited, reburn=False)
      self.assertFalse(res_srt["reburned"])
      cues = parse_srt_to_cues(srt_p)
      self.assertEqual(cues[0].text, "Edited Caption")

      if shutil.which("ffmpeg"):
        chk = subprocess.run(["ffmpeg", "-filters"], capture_output=True, text=True)
        if " ass " in chk.stdout:
          subprocess.run(
              ["ffmpeg", "-y", "-f", "lavfi", "-i", "color=c=black:s=320x240:d=1.5", "-f", "lavfi", "-i", "anullsrc=r=44100:cl=mono", "-t", "1.5", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", mp4_p],
              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True,
          )
          res_burn = save_and_reburn_episode_subtitles(
              {"lesson_number": 1, "mp4_path": mp4_p, "srt_path": srt_p},
              edited,
              reburn=True,
              karaoke=True,
          )
          self.assertTrue(res_burn["reburned"])
          self.assertTrue(os.path.isfile(mp4_p))
          self.assertGreater(os.path.getsize(mp4_p), 500)

  def test_tiktok_creative_defaults_and_safe_zone_badge(self):
    from assets.repo import ThemeSpec  # noqa: E402
    from planning import PlanRequest, RuleBasedPlanner  # noqa: E402
    from video.pipeline import _build_slide_extra_layers  # noqa: E402

    self.assertFalse(SOCIAL_CREATOR_PRESETS["reels_tiktok"]["values"]["ui_use_intro_outro"])
    self.assertTrue(SOCIAL_CREATOR_PRESETS["youtube_course"]["values"]["ui_use_intro_outro"])

    state = {"ui_use_intro_outro": True, "ui_burn_captions": False, "ui_karaoke_captions": False}
    self.assertTrue(sync_shorts_creative_defaults(state, "فيديوهات قصيرة (Shorts / Reels 9:16)"))
    self.assertFalse(state["ui_use_intro_outro"])
    self.assertTrue(state["ui_burn_captions"])
    self.assertTrue(state["ui_karaoke_captions"])
    # Repeating same mode does not clobber explicit overrides
    state["ui_use_intro_outro"] = True
    self.assertFalse(sync_shorts_creative_defaults(state, "فيديوهات قصيرة (Shorts / Reels 9:16)"))
    self.assertTrue(state["ui_use_intro_outro"])

    plan = RuleBasedPlanner().plan(
        PlanRequest(
            source_text="",
            user_idea="3 Python tips for viral coding reels. Write clean list comprehensions. Use generators.",
            content_mode="فيديوهات قصيرة (Shorts / Reels 9:16)",
            output_language="English",
            target_videos=1,
            title="Python Reels",
            source_type="idea",
        )
    )
    self.assertFalse(plan.get("use_intro_outro"))
    self.assertTrue(plan.get("karaoke_captions"))
    self.assertEqual(plan["lessons"][0]["slides"][0]["camera_motion"], "punch_in")
    self.assertIn("pop", plan["lessons"][0]["slides"][0].get("sfx_cues", []))

    layers = _build_slide_extra_layers(
        {"pro_tip": "Use generators", "floating_badge": "🔥 WATCH THIS"},
        s_num=1,
        mode_key="shorts",
        theme_spec=ThemeSpec(theme_id="neon", name_ar="نيون", name_en="Neon"),
        canvas_size=(1080, 1920),
        ar_lesson=False,
        has_lower_third=False,
        has_manim=False,
        watermark_text="@Creator",
    )
    # Floating badge renders cleanly in bottom strip below Shorts ASS captions (<80% safe band reserved for card)
    self.assertEqual(len(layers), 2)
    badge_cy = layers[1][2]
    self.assertGreater(badge_cy, int(1920 * 0.85))

  def test_rich_telemetry_store_view_model_and_duplicate_job_guard(self):
    from engine.jobs import JobManager  # noqa: E402

    with tempfile.TemporaryDirectory() as tmp:
      store = StudioStore(db_path=os.path.join(tmp, "tele.db"))
      jm = JobManager(store=store)
      job_id = jm.submit_render_job(
          "proj_tele",
          {"lessons": []},
          {"project_dir": tmp},
          auto_start_worker=False,
      )
      active = jm.get_active_project_job("proj_tele")
      self.assertIsNotNone(active)
      self.assertEqual(active["job_id"], job_id)

      store.update_job_progress(
          job_id,
          0.45,
          "⚡ Episode 1: segment cache hit",
          details={
              "phase": "ffmpeg_render",
              "stage": "render",
              "lesson_number": 1,
              "lesson_title": "Hook Intro",
              "lesson_progress": 0.7,
              "lesson_status": "running",
              "total_lessons": 2,
              "total_slides": 4,
              "cache_hits": 2,
              "tts_engine": "edge",
              "canvas": "1080x1920",
          },
      )
      job = jm.get_job(job_id)
      vm = build_live_telemetry_view_model(
          job["telemetry"],
          progress=job["progress"],
          status="running",
          created_at=job["created_at"] - 10,
          now=job["created_at"],
          ui_lang="en",
      )
      self.assertEqual(vm["progress_pct"], 45)
      self.assertEqual(vm["total_lessons"], 2)
      self.assertEqual(vm["cache_hits"], 2)
      self.assertEqual(vm["total_slides"], 4)
      self.assertEqual(len(vm["episodes"]), 1)
      self.assertEqual(vm["episodes"][0]["title"], "Hook Intro")
      html = build_pipeline_phases_html(vm["phases"])
      self.assertIn("FFmpeg &amp; Captions", html)

      store.complete_job(job_id, result={"project_dir": tmp})
      self.assertIsNone(jm.get_active_project_job("proj_tele"))

  def test_mode_adaptive_prompt_engine_and_sprite_filtering(self):
    from unittest import mock  # noqa: E402
    from PIL import Image  # noqa: E402
    from assets.library import AssetLibrary  # noqa: E402
    from llm.prompts import compile_director_prompts  # noqa: E402
    from planning.rule_planner import _derive_visual_query  # noqa: E402
    from visuals import image_fetcher  # noqa: E402

    sys_sh, usr_sh = compile_director_prompts(
        content_mode="فيديوهات قصيرة (Shorts / Reels 9:16)",
        output_language="English",
        user_idea="Database Indexing",
        canvas_size=(1080, 1920),
        min_duration_sec=20,
        max_duration_sec=45,
        enable_characters=False,
    )
    sys_cin, usr_cin = compile_director_prompts(
        content_mode="فيلم قصصي / وثائقي سينمائي (Cinema Film)",
        output_language="English",
        user_idea="Silk Road Caravans",
        canvas_size=(1920, 1080),
        single_video=True,
    )
    self.assertIn("TikTok", sys_sh)
    self.assertIn("9:16", usr_sh)
    self.assertIn("character': 'none'", usr_sh)
    self.assertIn("Documentary", sys_cin)
    self.assertIn("SINGLE MERGED VIDEO", usr_cin)
    self.assertIn("layout='cinema'", usr_cin)
    self.assertNotEqual(usr_sh, usr_cin)

    # Header noise words like Chapter/Introduction/Overview are stripped from visual_query
    vq = _derive_visual_query("Chapter 1: Introduction to Neural Networks Overview", "Backpropagation weights.", "course")
    self.assertNotIn("Chapter", vq)
    self.assertNotIn("Introduction", vq)
    self.assertIn("Neural", vq)

    # Real-world course/shorts image lookup ignores Kenney/Tiddybub sprites while cartoon mode allows them
    with tempfile.TemporaryDirectory() as tmp:
      fake_assets = os.path.join(tmp, "assets")
      kenney_dir = os.path.join(fake_assets, "repo", "local_packs", "kenney", "ui")
      os.makedirs(kenney_dir, exist_ok=True)
      sprite_p = os.path.join(kenney_dir, "neural_network_button.png")
      Image.new("RGB", (256, 256), (90, 90, 200)).save(sprite_p)

      lib = AssetLibrary(assets_dir=fake_assets)
      self.assertIsNone(lib.find_best_local_asset("neural network", allow_sprites=False))
      self.assertEqual(lib.find_best_local_asset("neural network", allow_sprites=True), os.path.abspath(sprite_p))

      with mock.patch("visuals.image_fetcher._collect_ddgs_candidates", return_value=[]), \
           mock.patch("visuals.image_fetcher._collect_wikimedia_candidates", return_value=[]), \
           mock.patch("visuals.image_fetcher.collect_pexels_image_candidates", return_value=[]), \
           mock.patch("visuals.image_fetcher.collect_pixabay_image_candidates", return_value=[]), \
           mock.patch("assets.providers.hub.AssetHubService.search", return_value=[]) as hub_mock:
        hit_course = image_fetcher.fetch_illustration_sync(
            "neural network",
            asset_library=lib,
            style_hint="course",
            license_policy="commercial_ok",
        )
        self.assertIsNone(hit_course)
        self.assertNotIn("kenney", hub_mock.call_args.kwargs.get("provider", ""))

      hit_cartoon = image_fetcher.fetch_illustration_sync(
          "neural network",
          asset_library=lib,
          style_hint="cartoon",
          license_policy="commercial_ok",
      )
      self.assertEqual(hit_cartoon, os.path.abspath(sprite_p))


if __name__ == "__main__":
  unittest.main()
