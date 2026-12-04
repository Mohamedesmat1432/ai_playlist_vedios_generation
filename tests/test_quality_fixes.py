"""Regression tests for content depth, watermark rejection, non-cropping framing, realistic avatars, and editing fixes."""

import asyncio
import os
import subprocess
import tempfile
import unittest
from unittest import mock

from PIL import Image

from tests._stubs import install_optional_media_stubs, install_stub_if_missing

install_optional_media_stubs()
install_stub_if_missing("openai", {"OpenAI": object})

from assets.relevance import VisualCandidate, is_watermarked_candidate  # noqa: E402
from llm.prompts import compile_director_prompts  # noqa: E402
from video.pipeline import render_playlist_turbo  # noqa: E402
from visuals import image_fetcher  # noqa: E402
from visuals.character_engine import Puppet2DRigBackend  # noqa: E402
from visuals.layouts import draw_content_slide  # noqa: E402


def _make_dummy_mp3(path: str, dur: float = 0.7) -> None:
  subprocess.run(
      [
          "ffmpeg", "-y", "-f", "lavfi",
          "-i", f"sine=frequency=440:sample_rate=44100:duration={dur}",
          "-c:a", "libmp3lame", "-q:a", "4", path,
      ],
      stdout=subprocess.DEVNULL,
      stderr=subprocess.DEVNULL,
      check=True,
  )


class TestQualityFixes(unittest.TestCase):

  def test_watermarked_candidates_hard_rejected_even_when_only_web_match(self):
    wm = VisualCandidate(
        path_or_url="https://thumbs.dreamstime.com/z/stem-cells-303075909.jpg",
        source_kind="web",
        width=1200,
        height=800,
        title="Stem cells 3D illustration",
        tags="stem cell",
    )
    self.assertTrue(is_watermarked_candidate(wm))

    with tempfile.TemporaryDirectory() as tmp:
      out_jpg = os.path.join(tmp, "picked.jpg")
      with mock.patch("visuals.image_fetcher._collect_ddgs_candidates", return_value=[wm]), \
           mock.patch("visuals.image_fetcher._collect_wikimedia_candidates", return_value=[]), \
           mock.patch("visuals.image_fetcher._collect_wikipedia_candidates", return_value=[]), \
           mock.patch("visuals.image_fetcher.AssetHubService.search", return_value=[]), \
           mock.patch("visuals.image_fetcher.download_candidate_image") as mock_dl:
        picked = image_fetcher.fetch_illustration_sync(
            "undifferentiated stem cell",
            save_path=out_jpg,
            used_assets=set(),
            allow_ai_fallback=False,
        )
        self.assertIsNone(picked)
        mock_dl.assert_not_called()

  def test_prepare_framed_image_preserves_diagrams_without_cropping(self):
    with tempfile.TemporaryDirectory() as tmp:
      diag_p = os.path.join(tmp, "diag.png")
      # White-background diagram with colored marker near extreme left/right edge
      im = Image.new("RGB", (1000, 500), (255, 255, 255))
      for x in range(10, 40):
        for y in range(200, 300):
          im.putpixel((x, y), (220, 40, 40))
      im.save(diag_p)

      framed = image_fetcher.prepare_framed_image(diag_p, 400, 400, (56, 189, 248))
      self.assertEqual(framed.mode, "RGBA")
      # Left-edge red marker must still be visible inside contained box (not cropped out by ImageOps.fit)
      has_red = any(
          framed.getpixel((x, y))[0] > 180 and framed.getpixel((x, y))[1] < 80
          for x in range(10, 60)
          for y in range(150, 260)
      )
      self.assertTrue(has_red)

  def test_photorealistic_puppet_does_not_paint_cartoon_red_mouth(self):
    backend = Puppet2DRigBackend(char_id="teacher")
    im = backend.render_frame_rgba(size=220, viseme=4, blink=False)
    # Center mouth region should not contain flat cartoon (124, 30, 42) or bright white bar
    cx, my = im.width // 2, int(im.height * 0.48)
    px = im.getpixel((cx, my))[:3]
    self.assertNotEqual(px, (124, 30, 42))
    self.assertNotEqual(px, (250, 252, 255))

  def test_prompts_enforce_substantive_narration_and_broll_variety(self):
    sys_p, usr_p = compile_director_prompts(
        content_mode="محتوى تعليمي مشوّق (Educational)",
        user_idea="Stem Cells",
    )
    self.assertIn("55-90", usr_p)
    self.assertIn("broll_fullscreen", usr_p)
    self.assertIn("Documentary-Style", sys_p)

  def test_fullbleed_shot_and_talking_head_wiring(self):
    with tempfile.TemporaryDirectory() as tmp:
      illus_p = os.path.join(tmp, "scene.jpg")
      Image.new("RGB", (800, 450), (30, 60, 90)).save(illus_p)
      out_full = os.path.join(tmp, "full.png")
      draw_content_slide(
          "عنوان الدرس",
          "مشهد بصري كامل",
          ["النقطة الرئيسية في المشهد"],
          illus_p,
          out_full,
          1,
          2,
          pro_tip="خلاصة سريعة",
          shot_type="broll_fullscreen",
          character="teacher",
      )
      self.assertTrue(os.path.isfile(out_full))

      plan = {
          "schema_version": 2,
          "playlist_title": "TH Smoke",
          "content_mode": "محتوى تعليمي مشوّق (Educational)",
          "lessons": [{
              "lesson_number": 1,
              "title": "Lesson One",
              "bgm_mood": "none",
              "slides": [{
                  "slide_title": "Scene One",
                  "bullet_points": ["Point A"],
                  "narration": "Point A narration.",
                  "layout": "cards",
                  "shot_type": "broll_fullscreen",
                  "character": "teacher",
              }],
          }],
      }

      async def _fake_tts(text, out_p, *a, **kw):
        _make_dummy_mp3(out_p, dur=0.6)

      fake_th_mp4 = os.path.join(tmp, "th.mp4")
      with open(fake_th_mp4, "wb") as fh:
        fh.write(b"0" * 3000)

      seg_cache = os.path.join(tmp, "seg_cache")
      captured_opts = []

      def _fake_build(pairs, output_mp4, *args, **kwargs):
        fx_list = kwargs.get("segment_fx_opts")
        if fx_list is None and len(args) > 11:
          fx_list = args[11]
        captured_opts.extend(fx_list or [])
        with open(output_mp4, "wb") as mf:
          mf.write(b"mp4")

      with mock.patch("video.pipeline.generate_tts", side_effect=_fake_tts), \
           mock.patch("video.pipeline.HAS_OPENCV_PIPE", True), \
           mock.patch("video.pipeline.is_talking_head_configured", return_value=True), \
           mock.patch("video.pipeline.synthesize_talking_head_clip", return_value=fake_th_mp4) as mock_th, \
           mock.patch("video.pipeline.build_video_ffmpeg_direct", side_effect=_fake_build), \
           mock.patch("engine.cache.SEGMENT_CACHE_DIR", seg_cache):
        asyncio.run(
            render_playlist_turbo(
                plan, tmp, "ar-SA-ZariyahNeural",
                add_music=False, use_intro_outro=False,
                fetch_images=False, use_motion_pipe=True,
                quality_preset="أقصى سرعة (Ultra Fast)",
                canvas_size=(640, 360),
            )
        )
      mock_th.assert_called_once()
      self.assertTrue(any(isinstance(o, dict) and o.get("talking_head_clip") == fake_th_mp4 for o in captured_opts))


if __name__ == "__main__":
  unittest.main()
