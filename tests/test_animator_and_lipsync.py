"""Tests for CastRegistry, SVG actor state rigs, dialogue animation metadata, and Manim PiP."""

import asyncio
import os
import subprocess
import tempfile
import unittest
from unittest import mock

from tests._stubs import install_optional_media_stubs

install_optional_media_stubs()

from assets.cast import CastRegistry  # noqa: E402
from audio.lip_sync import extract_active_speaker_envelope  # noqa: E402
from config import ASSETS_DIR  # noqa: E402
from video.animator import compute_camera_transform, ease_in_out  # noqa: E402
from video.master import build_video_ffmpeg_direct  # noqa: E402
from video.pipeline import render_playlist_turbo  # noqa: E402
from visuals.actors_rig import _apply_svg_actor_states, get_character_sprite  # noqa: E402
from visuals.layouts import draw_content_slide  # noqa: E402


def _make_sine_audio(path: str, dur: float = 1.0) -> None:
  subprocess.run(
      [
          "ffmpeg", "-y", "-f", "lavfi", "-i", f"sine=frequency=440:sample_rate=44100:duration={dur}",
          "-c:a", "libmp3lame", "-q:a", "4", path,
      ],
      stdout=subprocess.DEVNULL,
      stderr=subprocess.DEVNULL,
      check=True,
  )


def _make_manim_dummy_mp4(path: str, dur: float = 0.8) -> None:
  subprocess.run(
      [
          "ffmpeg", "-y", "-f", "lavfi", "-i", f"color=c=black:size=320x180:rate=12:duration={dur}",
          "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", path,
      ],
      stdout=subprocess.DEVNULL,
      stderr=subprocess.DEVNULL,
      check=True,
  )


class TestAnimatorCastAndManim(unittest.TestCase):
  def test_cast_registry_consistency_and_voices(self):
    reg = CastRegistry()
    p1, partner1 = reg.resolve_episode_cast("cartoon", episode_num=1)
    self.assertEqual(p1.character_id, "hero")
    self.assertEqual(partner1.character_id, "student")
    ar_v, en_v = reg.get_voices_for_character("robot")
    self.assertIn("ar-", ar_v)
    self.assertIn("en-", en_v)

  def test_bundled_svg_rigs_exist_and_toggle_states(self):
    for cid in ("teacher", "student", "robot", "hero"):
      svg_path = os.path.join(ASSETS_DIR, "actors_svg", cid, "default.svg")
      self.assertTrue(os.path.exists(svg_path))
      with open(svg_path, "r", encoding="utf-8") as fh:
        raw = fh.read()
      toggled = _apply_svg_actor_states(raw, mouth_state=2, blink=True)
      self.assertIn('id="eyes_open" style="display:none"', toggled)
      self.assertNotIn('id="eyes_blink" style="display:none"', toggled)
      self.assertIn('id="mouth_0" style="display:none"', toggled)
      self.assertNotIn('id="mouth_2" style="display:none"', toggled)

    sp0 = get_character_sprite("teacher", "explaining", (56, 189, 248), (14, 48, 78), size=120, mouth_state=0, blink=False)
    sp2 = get_character_sprite("teacher", "explaining", (56, 189, 248), (14, 48, 78), size=120, mouth_state=2, blink=True)
    self.assertEqual(sp0.size, (120, 120))
    self.assertEqual(sp2.size, (120, 120))

  def test_dialogue_layout_returns_multi_actor_metadata_when_skipped(self):
    with tempfile.TemporaryDirectory() as tmp:
      out_bmp = os.path.join(tmp, "dlg.bmp")
      meta = draw_content_slide(
          "Story Ep",
          "Dialogue Scene",
          ["Hello student!", "Hi teacher, tell me more!"],
          None,
          out_bmp,
          1,
          2,
          layout="dialogue",
          character="teacher",
          skip_actor_overlay=True,
      )
      self.assertIsInstance(meta, dict)
      self.assertEqual(meta.get("kind"), "dialogue")
      self.assertEqual(len(meta.get("actors", [])), 2)

  def test_animator_easing_camera_and_active_speaker_envelope(self):
    self.assertEqual(ease_in_out(0.0), 0.0)
    self.assertEqual(ease_in_out(1.0), 1.0)
    s0, tx0, _ = compute_camera_transform(0.0, "pan_lr", 1280, 720)
    s1, tx1, _ = compute_camera_transform(1.0, "pan_lr", 1280, 720)
    self.assertGreater(s0, 1.0)
    self.assertLess(tx0, tx1)

    with tempfile.TemporaryDirectory() as tmp:
      wav = os.path.join(tmp, "speech.mp3")
      _make_sine_audio(wav, dur=1.0)
      env = extract_active_speaker_envelope(
          wav, fps=10, total_frames=10, num_speakers=2, speaker_turns=[(0, 0.0, 0.45), (1, 0.5, 1.0)]
      )
      self.assertEqual(len(env), 10)
      self.assertEqual(env[0][0], 0)
      self.assertEqual(env[7][0], 1)

  def test_manim_clip_wired_into_pipeline_and_ffmpeg_pip(self):
    with tempfile.TemporaryDirectory() as tmp:
      manim_mp4 = os.path.join(tmp, "manim_eq.mp4")
      _make_manim_dummy_mp4(manim_mp4, dur=0.7)

      plan = {
          "schema_version": 2,
          "playlist_title": "Math Demo",
          "content_mode": "كورس احترافي (Course)",
          "lessons": [
              {
                  "lesson_number": 1,
                  "title": "Equations",
                  "bgm_mood": "none",
                  "slides": [
                      {
                          "slide_title": "Pythagoras",
                          "bullet_points": ["a^2 + b^2 = c^2"],
                          "narration": "Notice the equation overlay.",
                          "layout": "cards",
                          "character": "none",
                          "manim_formula": "a^2 + b^2 = c^2",
                      }
                  ],
              }
          ],
      }

      async def _fake_tts(text, out_p, *a, **kw):
        _make_sine_audio(out_p, dur=0.8)

      seg_cache = os.path.join(tmp, "seg_cache")
      with mock.patch("video.pipeline.generate_tts", side_effect=_fake_tts), \
           mock.patch("video.pipeline.is_manim_available", return_value=True), \
           mock.patch("video.pipeline.render_manim_equation_clip", return_value=manim_mp4) as mock_manim, \
           mock.patch("engine.cache.SEGMENT_CACHE_DIR", seg_cache):
        asyncio.run(
            render_playlist_turbo(
                plan,
                tmp,
                "ar-SA-ZariyahNeural",
                "en-US-AriaNeural",
                add_music=False,
                use_intro_outro=False,
                quality_preset="أقصى سرعة (Ultra Fast)",
                canvas_size=(640, 360),
                fetch_images=False,
                use_motion_pipe=False,
            )
        )
        mock_manim.assert_called_once_with("a^2 + b^2 = c^2")

      mp4s = [f for f in os.listdir(tmp) if f.startswith("Lesson_") and f.endswith(".mp4")]
      self.assertEqual(len(mp4s), 1)

  def test_custom_avatar_generation_preview_and_slide_usage(self):
    from io import BytesIO
    from PIL import Image
    from visuals.actors_rig import (
        CUSTOM_AVATAR_PREFIX,
        DEFAULT_AVATAR_IDS,
        generate_avatar_from_image,
        get_avatar_preview_bytes,
        get_character_sprite,
    )
    from visuals.layouts import draw_content_slide, draw_intro_outro_slide

    for cid in DEFAULT_AVATAR_IDS:
      preview = get_avatar_preview_bytes(cid, size=64)
      self.assertTrue(preview.startswith(b"\x89PNG"))

    with tempfile.TemporaryDirectory() as tmp:
      buf = BytesIO()
      Image.new("RGB", (320, 240), (70, 130, 180)).save(buf, format="JPEG")
      av_path = os.path.join(tmp, "me.png")
      out_path = generate_avatar_from_image(buf.getvalue(), av_path, size=128)
      self.assertTrue(os.path.exists(out_path))

      char_id = f"{CUSTOM_AVATAR_PREFIX}{out_path}"
      sp_quiet = get_character_sprite(char_id, "explaining", (56, 189, 248), (14, 48, 78), size=96, mouth_state=0)
      sp_talk = get_character_sprite(char_id, "explaining", (56, 189, 248), (14, 48, 78), size=96, mouth_state=2)
      self.assertEqual(sp_quiet.mode, "RGBA")
      self.assertEqual(sp_quiet.size, (96, 96))
      # Corners outside circular mask remain transparent
      self.assertEqual(sp_quiet.getpixel((0, 0))[3], 0)
      self.assertNotEqual(sp_quiet.tobytes(), sp_talk.tobytes())

      intro_png = os.path.join(tmp, "intro.png")
      slide_png = os.path.join(tmp, "slide.png")
      draw_intro_outro_slide("Demo", "Lesson 1", 1, 1, intro_png, canvas_size=(640, 360), enable_characters=True, character_override=char_id)
      draw_content_slide("Demo", "Topic", ["Point 1"], None, slide_png, 1, 1, canvas_size=(640, 360), character=char_id)
      self.assertTrue(os.path.exists(intro_png))
      self.assertTrue(os.path.exists(slide_png))

  def test_3d_actor_pack_lipsync_blink_and_slide_with_found_image(self):
    from PIL import Image
    from visuals.actors_rig import DEFAULT_AVATAR_IDS, get_character_sprite
    from visuals.layouts import draw_content_slide

    for cid in DEFAULT_AVATAR_IDS:
      s0 = get_character_sprite(cid, "explaining", (56, 189, 248), (14, 48, 78), size=128, mouth_state=0, blink=False)
      s2 = get_character_sprite(cid, "explaining", (56, 189, 248), (14, 48, 78), size=128, mouth_state=2, blink=False)
      sb = get_character_sprite(cid, "explaining", (56, 189, 248), (14, 48, 78), size=128, mouth_state=0, blink=True)
      self.assertNotEqual(s0.tobytes(), s2.tobytes())
      self.assertNotEqual(s0.tobytes(), sb.tobytes())

    with tempfile.TemporaryDirectory() as tmp:
      illus = os.path.join(tmp, "topic.jpg")
      Image.new("RGB", (800, 600), (45, 95, 145)).save(illus)
      out_slide = os.path.join(tmp, "slide_with_img_and_3d.png")
      actor_meta = draw_content_slide(
          "Demo", "Topic", ["Point 1", "Point 2"], illus, out_slide, 1, 1,
          canvas_size=(1280, 720), character="teacher", skip_actor_overlay=True,
      )
      self.assertTrue(os.path.exists(out_slide))
      self.assertIsNotNone(actor_meta)
      self.assertEqual(actor_meta[3], "teacher")


if __name__ == "__main__":
  unittest.main()
