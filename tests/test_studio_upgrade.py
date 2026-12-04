"""Comprehensive tests for Studio Repo, Media Providers, Post-FX, 6-Viseme Puppet, SFX, and Pipeline."""

import asyncio
from io import BytesIO
import os
import subprocess
import tempfile
import unittest
from unittest import mock

from PIL import Image

from tests._stubs import install_optional_media_stubs

install_optional_media_stubs()

from api.server import StudioService  # noqa: E402
from assets.library import AssetLibrary  # noqa: E402
from assets.pack_manager import PackManager, ensure_starter_repo_assets  # noqa: E402
from assets.repo import StudioRepository  # noqa: E402
from audio.lip_sync import extract_viseme_timeline  # noqa: E402
from audio.sfx_engine import plan_sfx_events, render_sfx_track_wav  # noqa: E402
from db.store import StudioStore  # noqa: E402
from ingest.media_probe import probe_media_file  # noqa: E402
from schemas.plan import ASPECT_OPTIONS, VIDEO_QUALITY_PRESETS, normalize_and_validate_plan  # noqa: E402
from video.compositor import LayerCompositor  # noqa: E402
from video.easing import Keyframe, ease_out_back, sample_keyframe_track  # noqa: E402
from video.motion_pipe import HAS_OPENCV_PIPE, encode_animated_segment_pipe  # noqa: E402
from video.pipeline import render_playlist_turbo  # noqa: E402
from video.post_fx import HAS_CV2_FX, apply_post_fx_pipeline, load_cube_lut, parse_cube_lut_entries  # noqa: E402
from video.subtitles import build_phrase_cues, write_ass_subtitles  # noqa: E402
from video.talking_head import synthesize_talking_head_clip  # noqa: E402
from visuals.character_engine import Puppet2DRigBackend, resolve_character_backend  # noqa: E402
from visuals.cutout import remove_background_rgba  # noqa: E402
from visuals.media_providers import (  # noqa: E402
    build_pollinations_image_url,
    collect_nasa_video_candidates,
    collect_pexels_video_candidates,
    collect_wikimedia_video_candidates,
)
from visuals.svg_cards import render_lower_third_rgba  # noqa: E402


def _make_speech_like_mp3(path: str, dur: float = 0.8) -> None:
  subprocess.run(
      [
          "ffmpeg", "-y", "-f", "lavfi",
          "-i", f"sine=frequency=480:sample_rate=44100:duration={dur}",
          "-c:a", "libmp3lame", "-q:a", "4", path,
      ],
      stdout=subprocess.DEVNULL,
      stderr=subprocess.DEVNULL,
      check=True,
  )


def _make_broll_mp4(path: str, w: int = 480, h: int = 270, dur: float = 0.8) -> None:
  subprocess.run(
      [
          "ffmpeg", "-y", "-f", "lavfi",
          "-i", f"testsrc=size={w}x{h}:rate=12:duration={dur}",
          "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", path,
      ],
      stdout=subprocess.DEVNULL,
      stderr=subprocess.DEVNULL,
      check=True,
  )


class TestStudioUpgrade(unittest.TestCase):
  def test_phase0_presets_and_karaoke_ass_generation(self):
    self.assertIn((1920, 1080), ASPECT_OPTIONS.values())
    self.assertIn((1080, 1920), ASPECT_OPTIONS.values())
    self.assertTrue(any(cfg["fps"] >= 30 for cfg in VIDEO_QUALITY_PRESETS.values()))

    cues = build_phrase_cues(
        "Fast viral reels",
        start_sec=0.0,
        duration_sec=1.5,
        word_timings=[
            {"text": "Fast", "offset_sec": 0.0, "duration_sec": 0.4},
            {"text": "viral", "offset_sec": 0.45, "duration_sec": 0.4},
            {"text": "reels", "offset_sec": 0.9, "duration_sec": 0.5},
        ],
        max_words_per_cue=4,
    )
    self.assertEqual(len(cues[0].words), 3)
    with tempfile.TemporaryDirectory() as tmp:
      ass_p = os.path.join(tmp, "k.ass")
      write_ass_subtitles(cues, ass_p, canvas_size=(1080, 1920), karaoke=True)
      with open(ass_p, "r", encoding="utf-8") as fh:
        content = fh.read()
      self.assertIn("PlayResX: 1080", content)
      self.assertIn("{\\kf", content)

  def test_repo_templates_themes_pack_manager_and_db(self):
    ensure_starter_repo_assets()
    repo = StudioRepository()
    tmpls = repo.list_templates()
    themes = repo.list_themes()
    self.assertGreaterEqual(len(tmpls), 5)
    self.assertGreaterEqual(len(themes), 5)
    warm = repo.get_theme("warm_cinema")
    self.assertIsNotNone(warm)
    self.assertTrue(os.path.isfile(warm.lut_file))
    self.assertTrue(os.path.isfile(repo.resolve_sfx_path("whoosh")))

    with tempfile.TemporaryDirectory() as tmp:
      store = StudioStore(db_path=os.path.join(tmp, "repo.db"))
      pm = PackManager(store=store, packs_dir=tmp)
      res = pm.install_pack("starter_studio_bundle")
      self.assertTrue(os.path.isdir(res))
      bg_res = pm.install_pack("studio_hd_backdrops")
      self.assertTrue(os.path.isfile(os.path.join(bg_res, "aurora_space_hd.jpg")))

      import requests as _req
      with mock.patch("assets.pack_manager.requests.get", side_effect=_req.exceptions.ConnectionError("NameResolutionError")):
        fb_path = pm.install_pack("wikimedia_earth_space_bg")
        self.assertTrue(os.path.isfile(fb_path))
      self.assertEqual(len(store.list_repo_packs()), 3)

      svc = StudioService(db_path=os.path.join(tmp, "api.db"))
      self.assertGreaterEqual(len(svc.list_templates()), 5)
      self.assertGreaterEqual(len(svc.list_themes()), 5)
      self.assertGreaterEqual(len(svc.list_packs()), 3)

  def test_media_providers_cutout_and_broll_library(self):
    url = build_pollinations_image_url("desert caravan sunset", target_aspect=(1280, 720), seed=77)
    self.assertIn("seed=77", url)
    self.assertIn("width=1280", url)

    fake_resp = mock.MagicMock()
    fake_resp.status_code = 200
    fake_resp.json.return_value = {
        "videos": [
            {
                "url": "https://pexels.com/v1",
                "video_files": [
                    {"file_type": "video/mp4", "width": 1080, "height": 1920, "link": "https://cdn.example/reel.mp4"}
                ],
            }
        ]
    }
    fake_resp.__enter__.return_value = fake_resp
    with mock.patch.dict(os.environ, {"PEXELS_API_KEY": "test_key"}), \
         mock.patch("visuals.media_providers.requests.get", return_value=fake_resp) as m_get:
      cands = collect_pexels_video_candidates("coding workspace", target_aspect=(1080, 1920))
      self.assertEqual(len(cands), 1)
      self.assertEqual(m_get.call_args.kwargs["params"]["orientation"], "portrait")

    wiki_resp = mock.MagicMock()
    wiki_resp.status_code = 200
    wiki_resp.json.return_value = {
        "query": {
            "pages": {
                "1": {
                    "title": "File:Earth_rotation.webm",
                    "imageinfo": [
                        {
                            "url": "https://upload.wikimedia.org/earth.webm",
                            "mime": "video/webm",
                            "size": 500000,
                            "width": 1280,
                            "height": 720,
                            "extmetadata": {"LicenseShortName": {"value": "CC0"}},
                        }
                    ],
                }
            }
        }
    }
    wiki_resp.__enter__.return_value = wiki_resp
    with mock.patch("visuals.media_providers.requests.get", return_value=wiki_resp):
      w_cands = collect_wikimedia_video_candidates("earth space")
      self.assertEqual(len(w_cands), 1)
      self.assertEqual(w_cands[0].source_kind, "wikimedia_video")

    nasa_search = mock.MagicMock()
    nasa_search.status_code = 200
    nasa_search.json.return_value = {
        "collection": {
            "items": [{"href": "https://images-assets.nasa.gov/video/v1/collection.json", "data": [{"title": "Mars Rover"}]}]
        }
    }
    nasa_search.__enter__.return_value = nasa_search
    nasa_manifest = mock.MagicMock()
    nasa_manifest.status_code = 200
    nasa_manifest.json.return_value = ["https://images-assets.nasa.gov/video/v1/v1~medium.mp4"]
    nasa_manifest.__enter__.return_value = nasa_manifest
    with mock.patch("visuals.media_providers.requests.get", side_effect=[nasa_search, nasa_manifest]):
      n_cands = collect_nasa_video_candidates("mars rover")
      self.assertEqual(len(n_cands), 1)
      self.assertEqual(n_cands[0].source_kind, "nasa_video")

    im = Image.new("RGB", (120, 120), (30, 80, 140))
    buf = BytesIO()
    im.save(buf, format="PNG")
    cut = remove_background_rgba(buf.getvalue(), add_shadow=True)
    self.assertEqual(cut.mode, "RGBA")
    self.assertGreater(cut.width, 120)

    with tempfile.TemporaryDirectory() as tmp:
      up_dir = os.path.join(tmp, "_uploaded_media")
      os.makedirs(up_dir, exist_ok=True)
      _make_broll_mp4(os.path.join(up_dir, "ocean_waves.mp4"))
      lib = AssetLibrary(project_dir=tmp)
      brolls = lib.list_video_broll_candidates()
      self.assertEqual(len(brolls), 1)

  def test_easing_postfx_lower_third_and_compositor_pipe(self):
    self.assertGreater(ease_out_back(0.6), 0.9)
    kf = sample_keyframe_track(
        (Keyframe(0.0, x=-40, alpha=0.0), Keyframe(1.0, x=0, alpha=1.0, curve="out_back")),
        0.5,
    )
    self.assertGreater(kf.alpha, 0.4)

    ensure_starter_repo_assets()
    repo = StudioRepository()
    warm = repo.get_theme("warm_cinema")
    lut_sz, lut_entries = parse_cube_lut_entries(warm.lut_file)
    self.assertEqual(lut_sz, 17)
    self.assertEqual(len(lut_entries), 17 ** 3)

    lt = render_lower_third_rgba("Lesson 1", "AI Studio", accent_rgb=warm.accent, width=380, height=76, rtl=False)
    self.assertEqual(lt.size, (380, 76))

    if not (HAS_OPENCV_PIPE and HAS_CV2_FX):
      return

    lut = load_cube_lut(warm.lut_file)
    self.assertIsNotNone(lut)

    import numpy as np
    dummy = np.full((270, 480, 3), 120, dtype=np.uint8)
    fx_out = apply_post_fx_pipeline(dummy, lut_bgr=lut, vignette_strength=0.25, grain_strength=0.03, frame_idx=1)
    self.assertEqual(fx_out.shape, dummy.shape)

    with tempfile.TemporaryDirectory() as tmp:
      frame_p = os.path.join(tmp, "bg.bmp")
      Image.new("RGB", (480, 270), (20, 30, 50)).save(frame_p)
      aud_p = os.path.join(tmp, "a.mp3")
      _make_speech_like_mp3(aud_p, dur=0.5)
      broll_p = os.path.join(tmp, "broll.mp4")
      _make_broll_mp4(broll_p, w=480, h=270, dur=0.5)
      seg_mkv = os.path.join(tmp, "seg.mkv")

      ok = encode_animated_segment_pipe(
          0, [frame_p], aud_p, 0.5, seg_mkv,
          fps=12, preset="ultrafast", crf=22, exact_dur=0.5, n_frames=6, pad_sec=0.0,
          camera_motion="zoom_in", theme_spec=warm, post_fx=["lut", "vignette", "film_grain"],
          broll_video_path=broll_p, lower_third_rgba=lt, rtl=False, shot_type="broll_fullscreen",
      )
      self.assertTrue(ok)
      self.assertGreater(os.path.getsize(seg_mkv), 1000)

  def test_6viseme_lipsync_character_engine_and_talking_head_fallback(self):
    with tempfile.TemporaryDirectory() as tmp:
      aud_p = os.path.join(tmp, "sp.mp3")
      _make_speech_like_mp3(aud_p, dur=0.6)
      visemes = extract_viseme_timeline(aud_p, fps=12, total_frames=7)
      self.assertEqual(len(visemes), 7)
      self.assertTrue(all(0 <= v <= 5 for v, _ in visemes))

    backend = resolve_character_backend("teacher")
    self.assertIsInstance(backend, Puppet2DRigBackend)
    im = backend.render_frame_rgba(size=128, viseme=3, blink=False)
    self.assertEqual(im.size, (128, 128))
    self.assertEqual(im.mode, "RGBA")

    self.assertIsNone(synthesize_talking_head_clip("/nonexistent.png", "/nonexistent.mp3"))

    repo = StudioRepository()
    chars = {c.character_id: c for c in repo.list_characters()}
    for cid in ("teacher", "hero", "student", "presenter_f"):
      self.assertIn(cid, chars)
      self.assertTrue(os.path.isfile(chars[cid].portrait_path))
    from visuals.actors_rig import get_character_sprite
    pf0 = get_character_sprite("presenter_f", "explaining", (56, 189, 248), (14, 48, 78), size=128, mouth_state=0, blink=False)
    pf2 = get_character_sprite("presenter_f", "explaining", (56, 189, 248), (14, 48, 78), size=128, mouth_state=2, blink=False)
    pfb = get_character_sprite("presenter_f", "explaining", (56, 189, 248), (14, 48, 78), size=128, mouth_state=0, blink=True)
    self.assertNotEqual(pf0.tobytes(), pf2.tobytes())
    self.assertNotEqual(pf0.tobytes(), pfb.tobytes())

  def test_sfx_engine_and_pipeline_template_theme_smoke(self):
    ensure_starter_repo_assets()
    events = plan_sfx_events([1.2, 1.4], slide_cues_per_seg=[["pop"], ["chime"]], t_trans=0.3)
    self.assertTrue(any(e.cue == "whoosh" for e in events))
    self.assertTrue(any(e.cue == "pop" for e in events))

    with tempfile.TemporaryDirectory() as tmp:
      sfx_wav = os.path.join(tmp, "sfx.wav")
      out_wav = render_sfx_track_wav(events, 2.3, sfx_wav)
      self.assertEqual(out_wav, sfx_wav)
      self.assertGreater(os.path.getsize(sfx_wav), 2000)

      plan = normalize_and_validate_plan({
          "playlist_title": "Cinema Smoke",
          "content_mode": "فيلم قصصي / وثائقي سينمائي (Cinema Film)",
          "template_id": "cinema_doc_noir",
          "theme_id": "warm_cinema",
          "karaoke_captions": True,
          "lessons": [
              {
                  "lesson_number": 1,
                  "title": "Scene One",
                  "bgm_mood": "cinematic",
                  "slides": [
                      {
                          "slide_title": "Opening Shot",
                          "bullet_points": ["Dark sky over ancient city."],
                          "narration": "Dark sky over ancient city.",
                          "layout": "cinema",
                          "shot_type": "wide_stage",
                          "post_fx": ["lut", "vignette"],
                          "sfx_cues": ["pop"],
                          "character": "none",
                      },
                      {
                          "slide_title": "Second Shot",
                          "bullet_points": ["The journey begins now."],
                          "narration": "The journey begins now.",
                          "layout": "cinema",
                          "shot_type": "close_up_speaker",
                          "post_fx": ["lut", "vignette"],
                          "sfx_cues": ["chime"],
                          "character": "none",
                      },
                  ],
              }
          ],
      })

      async def _fake_tts(text, out_p, *a, **kw):
        _make_speech_like_mp3(out_p, dur=0.7)

      with mock.patch("video.pipeline.generate_tts", side_effect=_fake_tts), \
           mock.patch("engine.cache.SEGMENT_CACHE_DIR", os.path.join(tmp, "scache")):
        asyncio.run(
            render_playlist_turbo(
                plan,
                tmp,
                "en-US-GuyNeural",
                "en-US-GuyNeural",
                add_music=True,
                use_intro_outro=False,
                quality_preset="متوازن (جودة عالية + سرعة ممتازة)",
                canvas_size=(480, 270),
                content_mode=plan["content_mode"],
                fetch_images=False,
                use_motion_pipe=True,
                burn_captions=True,
                enable_sfx=True,
            )
        )
      mp4s = [f for f in os.listdir(tmp) if f.endswith(".mp4")]
      self.assertEqual(len(mp4s), 1)
      meta = probe_media_file(os.path.join(tmp, mp4s[0]))
      self.assertEqual((meta.width, meta.height), (480, 270))
      self.assertTrue(meta.has_audio)

  def test_min_and_max_duration_bounds_planning_and_render(self):
    from planning import PlanRequest, RuleBasedPlanner

    md = (
        "# Course\n## Intro\n- Short point.\n"
        "## Deep Dive\n- First long explanation about distributed systems and consensus.\n"
        "- Second detailed explanation about replication and fault tolerance.\n"
        "- Third explanation about partitioning and sharding strategies.\n"
    )
    plan_long = RuleBasedPlanner().plan(
        PlanRequest(source_text=md, target_videos=1, min_duration_sec=65, max_duration_sec=85, output_language="English")
    )
    for ep in plan_long["lessons"]:
      self.assertGreaterEqual(ep["estimated_duration_seconds"], 65)
      self.assertLessEqual(ep["estimated_duration_seconds"], 85)

    plan_short = RuleBasedPlanner().plan(
        PlanRequest(source_text=md, target_videos=1, min_duration_sec=15, max_duration_sec=25, output_language="English")
    )
    for ep in plan_short["lessons"]:
      self.assertGreaterEqual(ep["estimated_duration_seconds"], 15)
      self.assertLessEqual(ep["estimated_duration_seconds"], 25)

    async def _fake_tts(text, out_p, *a, **kw):
      _make_speech_like_mp3(out_p, dur=0.7)

    # Render min_duration_sec enforcement (0.7s speech padded to >= 5s)
    with tempfile.TemporaryDirectory() as tmp_min:
      p_min = normalize_and_validate_plan({
          "playlist_title": "MinBound",
          "min_duration_sec": 5,
          "lessons": [{"lesson_number": 1, "title": "Short", "bgm_mood": "none", "slides": [
              {"slide_title": "S1", "bullet_points": ["Hi"], "narration": "Hi.", "character": "none"}
          ]}],
      })
      with mock.patch("video.pipeline.generate_tts", side_effect=_fake_tts), \
           mock.patch("engine.cache.SEGMENT_CACHE_DIR", os.path.join(tmp_min, "sc")):
        asyncio.run(render_playlist_turbo(
            p_min, tmp_min, "en-US-GuyNeural", add_music=False, use_intro_outro=False,
            quality_preset="أقصى سرعة (Ultra Fast)", canvas_size=(480, 270),
            fetch_images=False, use_motion_pipe=False, enable_sfx=False,
        ))
      mp4_min = [f for f in os.listdir(tmp_min) if f.endswith(".mp4")][0]
      meta_min = probe_media_file(os.path.join(tmp_min, mp4_min))
      self.assertGreaterEqual(meta_min.duration_sec, 4.8)

    # Render max_duration_sec enforcement (4 slides x 0.7s = 2.8s trimmed/tempo-fit <= 2.2s? No, use max_duration_sec=8? Keep min clamp >=5 so test max=8 on 14s raw)
    async def _fake_tts_3s(text, out_p, *a, **kw):
      _make_speech_like_mp3(out_p, dur=3.0)

    with tempfile.TemporaryDirectory() as tmp_max:
      p_max = normalize_and_validate_plan({
          "playlist_title": "MaxBound",
          "max_duration_sec": 8,
          "lessons": [{"lesson_number": 1, "title": "Long", "bgm_mood": "none", "slides": [
              {"slide_title": "S1", "bullet_points": ["One"], "narration": "One.", "character": "none"},
              {"slide_title": "S2", "bullet_points": ["Two"], "narration": "Two.", "character": "none"},
              {"slide_title": "S3", "bullet_points": ["Three"], "narration": "Three.", "character": "none"},
              {"slide_title": "S4", "bullet_points": ["Four"], "narration": "Four.", "character": "none"},
          ]}],
      })
      with mock.patch("video.pipeline.generate_tts", side_effect=_fake_tts_3s), \
           mock.patch("engine.cache.SEGMENT_CACHE_DIR", os.path.join(tmp_max, "sc")):
        asyncio.run(render_playlist_turbo(
            p_max, tmp_max, "en-US-GuyNeural", add_music=False, use_intro_outro=False,
            quality_preset="أقصى سرعة (Ultra Fast)", canvas_size=(480, 270),
            fetch_images=False, use_motion_pipe=False, enable_sfx=False,
        ))
      mp4_max = [f for f in os.listdir(tmp_max) if f.endswith(".mp4")][0]
      meta_max = probe_media_file(os.path.join(tmp_max, mp4_max))
      self.assertLessEqual(meta_max.duration_sec, 8.1)

  def test_single_video_action_merges_full_document_and_requirements(self):
    from planning import PlanRequest, RuleBasedPlanner
    from api.server import StudioService

    # Multi-section document (> 5 sections, would normally split into 2+ episodes)
    sections = "\n".join(
        f"## Section {i}\n- Key point {i} covering architecture and deployment details."
        for i in range(1, 9)
    )
    plan_doc = RuleBasedPlanner().plan(
        PlanRequest(
            source_text=f"# Full Course\n{sections}",
            target_videos=5,
            single_video=True,
            output_language="English",
        )
    )
    self.assertEqual(plan_doc["total_lessons"], 1)
    self.assertEqual(len(plan_doc["lessons"]), 1)
    self.assertEqual(len(plan_doc["lessons"][0]["slides"]), 8)

    # Multi-requirement idea prompt combined into 1 unified video
    plan_req = RuleBasedPlanner().plan(
        PlanRequest(
            user_idea="Authentication, Database Indexing, Caching, Rate Limiting, Monitoring, Deployment",
            target_videos=4,
            single_video=True,
            output_language="English",
        )
    )
    self.assertEqual(plan_req["total_lessons"], 1)
    self.assertEqual(len(plan_req["lessons"][0]["slides"]), 6)

    with tempfile.TemporaryDirectory() as tmp:
      svc = StudioService(db_path=os.path.join(tmp, "single.db"))
      api_plan = svc.create_plan(
          user_idea="Intro, Core Engine, Testing, Release",
          target_videos=4,
          single_video=True,
      )
      self.assertEqual(api_plan["total_lessons"], 1)
      self.assertEqual(len(api_plan["lessons"][0]["slides"]), 4)


if __name__ == "__main__":
  unittest.main()
