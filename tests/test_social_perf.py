"""Unit & integration tests for CPU-friendly social video upgrades (single-pass ASS burn, 48kHz audio, 6-viseme WordBoundary, silence trim, safe zones)."""

import os
import subprocess
import tempfile
import unittest

from PIL import Image

from tests._stubs import install_optional_media_stubs

install_optional_media_stubs()

from audio.lip_sync import extract_word_visemes  # noqa: E402
from audio.tts_router import _trim_trailing_silence_sync, get_audio_duration  # noqa: E402
from schemas.plan import VIDEO_QUALITY_PRESETS, normalize_and_validate_plan  # noqa: E402
from schemas.timeline import SubtitleCue  # noqa: E402
from video.animator import compute_camera_transform  # noqa: E402
from video.ffmpeg_utils import calc_segment_worker_budget  # noqa: E402
from video.master import build_video_ffmpeg_direct  # noqa: E402
from video.subtitles import write_ass_subtitles  # noqa: E402


class SocialPerfTests(unittest.TestCase):

  def test_word_visemes_maps_arabic_and_english_to_6_states(self):
    timings = [
        {"text": "فو", "offset_sec": 0.0, "duration_sec": 0.4},
        {"text": "سا", "offset_sec": 0.6, "duration_sec": 0.4},
    ]
    env = extract_word_visemes(timings, fps=10, total_frames=12)
    self.assertEqual(len(env), 12)
    vis_set = {v for v, _ in env}
    # Expect silence rest (0), F/V (4), O/U (3), S/SH (5), wide A (2)
    self.assertIn(0, vis_set)
    self.assertIn(4, vis_set)
    self.assertIn(3, vis_set)
    self.assertIn(5, vis_set)
    self.assertIn(2, vis_set)

  def test_spring_camera_motions_and_social_presets(self):
    s_hook, _, _ = compute_camera_transform(0.15, "punch_in", 1080, 1920)
    self.assertGreater(s_hook, 1.0)
    s_snap0, _, _ = compute_camera_transform(0.0, "snap_zoom", 1080, 1920)
    s_snap1, _, _ = compute_camera_transform(1.0, "snap_zoom", 1080, 1920)
    self.assertGreater(s_snap0, s_snap1)

    self.assertIn("سوشيال ريلز / تيك توك (30fps سريع)", VIDEO_QUALITY_PRESETS)
    self.assertEqual(VIDEO_QUALITY_PRESETS["سوشيال ريلز / تيك توك (30fps سريع)"]["fps"], 30)
    self.assertEqual(VIDEO_QUALITY_PRESETS["سوشيال فائق النعومة (60fps Motion)"]["fps"], 60)

    plan = normalize_and_validate_plan({
        "playlist_title": "Social Hook",
        "lessons": [{
            "lesson_number": 1,
            "title": "Ep 1",
            "slides": [{
                "slide_title": "Hook",
                "bullet_points": ["Fast cut"],
                "narration": "Quick hook",
                "camera_motion": "punch_in",
            }],
        }],
    })
    self.assertEqual(plan["lessons"][0]["slides"][0]["camera_motion"], "punch_in")

  def test_vertical_ass_subtitles_respects_social_safe_zone(self):
    with tempfile.TemporaryDirectory() as tmp:
      ass_p = os.path.join(tmp, "shorts.ass")
      write_ass_subtitles(
          [SubtitleCue(index=1, start_sec=0.0, end_sec=1.5, text="تعلم بسرعة", is_rtl=True)],
          ass_p,
          canvas_size=(1080, 1920),
          karaoke=True,
      )
      with open(ass_p, "r", encoding="utf-8") as fh:
        raw = fh.read()
      # Style line includes MarginL=86, MarginR=86, MarginV=384
      self.assertIn(",86,86,384,1", raw)

  def test_trailing_silence_trim_tightens_dead_air(self):
    with tempfile.TemporaryDirectory() as tmp:
      raw_mp3 = os.path.join(tmp, "speech_tail.mp3")
      subprocess.run(
          [
              "ffmpeg", "-y",
              "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=44100:duration=0.6",
              "-f", "lavfi", "-i", "anullsrc=r=44100:cl=mono:d=0.7",
              "-filter_complex", "[0:a][1:a]concat=n=2:v=0:a=1[aout]",
              "-map", "[aout]", "-c:a", "libmp3lame", "-q:a", "4", raw_mp3,
          ],
          stdout=subprocess.DEVNULL,
          stderr=subprocess.DEVNULL,
          check=True,
      )
      orig_d = get_audio_duration(raw_mp3)
      _trim_trailing_silence_sync(raw_mp3)
      new_d = get_audio_duration(raw_mp3)
      self.assertGreater(orig_d, 1.15)
      self.assertLess(new_d, 0.85)
      self.assertGreaterEqual(new_d, 0.5)

  def test_single_pass_inline_ass_burn_and_48khz_audio(self):
    w_cap, th_cap = calc_segment_worker_budget(10, lesson_concurrency=1)
    self.assertGreaterEqual(w_cap, 1)
    self.assertGreaterEqual(th_cap, 1)

    with tempfile.TemporaryDirectory() as tmp:
      img1 = os.path.join(tmp, "f1.png")
      img2 = os.path.join(tmp, "f2.png")
      Image.new("RGB", (320, 180), (20, 40, 80)).save(img1)
      Image.new("RGB", (320, 180), (30, 60, 100)).save(img2)

      aud1 = os.path.join(tmp, "a1.mp3")
      aud2 = os.path.join(tmp, "a2.mp3")
      for ap in (aud1, aud2):
        subprocess.run(
            ["ffmpeg", "-y", "-f", "lavfi", "-i", "sine=frequency=330:sample_rate=44100:duration=0.8", "-c:a", "libmp3lame", ap],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=True,
        )

      ass_p = os.path.join(tmp, "burn.ass")
      write_ass_subtitles(
          [SubtitleCue(index=1, start_sec=0.0, end_sec=1.2, text="Fast Hook", is_rtl=False)],
          ass_p,
          canvas_size=(320, 180),
          karaoke=True,
      )

      out_mp4 = os.path.join(tmp, "out_social.mp4")
      build_video_ffmpeg_direct(
          [([img1], aud1, 0.8), ([img2], aud2, 0.8)],
          out_mp4,
          add_music=False,
          temp_dir=tmp,
          quality_preset="أقصى جودة + حركة ناعمة (Studio 24fps)",
          use_motion_pipe=False,
          canvas_size=(320, 180),
          enable_sfx=False,
          ass_subtitles_path=ass_p,
      )
      self.assertTrue(os.path.isfile(out_mp4))
      self.assertGreater(os.path.getsize(out_mp4), 2000)

      probe = subprocess.run(
          ["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries", "stream=sample_rate,channels", "-of", "csv=p=0", out_mp4],
          stdout=subprocess.PIPE,
          stderr=subprocess.DEVNULL,
          text=True,
          check=True,
      )
      self.assertEqual(probe.stdout.strip(), "48000,2")


if __name__ == "__main__":
  unittest.main()
