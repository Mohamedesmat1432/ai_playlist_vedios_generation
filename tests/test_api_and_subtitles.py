"""Tests for phrase/ASS Shorts captions, GPU encoder probe, and headless StudioService API."""

import os
import subprocess
import tempfile
import unittest

from tests._stubs import install_optional_media_stubs

install_optional_media_stubs()

from api.server import StudioService  # noqa: E402
from ingest.media_probe import probe_media_file  # noqa: E402
from video.ffmpeg_utils import detect_hardware_encoder, get_video_encode_args  # noqa: E402
from video.subtitles import (  # noqa: E402
    build_phrase_cues,
    burn_ass_subtitles_ffmpeg,
    write_ass_subtitles,
    write_srt_from_cues,
)


class TestApiAndSubtitles(unittest.TestCase):
  def test_phrase_cues_with_word_timings_and_proportional_fallback(self):
    cues_prop = build_phrase_cues(
        "One two three four five six seven eight nine ten",
        start_sec=1.0,
        duration_sec=5.0,
        max_words_per_cue=5,
    )
    self.assertEqual(len(cues_prop), 2)
    self.assertAlmostEqual(cues_prop[0].start_sec, 1.0)
    self.assertAlmostEqual(cues_prop[-1].end_sec, 6.0)

    cues_wb = build_phrase_cues(
        "Hello world today",
        start_sec=0.0,
        duration_sec=3.0,
        word_timings=[
            {"text": "Hello", "offset_sec": 0.1, "duration_sec": 0.3},
            {"text": "world", "offset_sec": 0.5, "duration_sec": 0.4},
            {"text": "today", "offset_sec": 1.0, "duration_sec": 0.5},
        ],
        max_words_per_cue=2,
    )
    self.assertEqual(len(cues_wb), 2)
    self.assertEqual(cues_wb[0].text, "Hello world")
    self.assertAlmostEqual(cues_wb[0].start_sec, 0.1)

  def test_write_and_burn_ass_subtitles_on_shorts_mp4(self):
    with tempfile.TemporaryDirectory() as tmp:
      raw_mp4 = os.path.join(tmp, "raw.mp4")
      burned_mp4 = os.path.join(tmp, "burned.mp4")
      ass_p = os.path.join(tmp, "subs.ass")
      srt_p = os.path.join(tmp, "subs.srt")

      subprocess.run(
          [
              "ffmpeg", "-y",
              "-f", "lavfi", "-i", "color=c=navy:size=360x640:rate=12:duration=1.0",
              "-f", "lavfi", "-i", "anullsrc=r=44100:cl=mono", "-t", "1.0",
              "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
              "-c:a", "aac", raw_mp4,
          ],
          stdout=subprocess.DEVNULL,
          stderr=subprocess.DEVNULL,
          check=True,
      )
      cues = build_phrase_cues("Fast Shorts Captions Work", start_sec=0.0, duration_sec=1.0, max_words_per_cue=2)
      write_srt_from_cues(cues, srt_p)
      write_ass_subtitles(cues, ass_p, canvas_size=(360, 640))
      self.assertTrue(os.path.exists(srt_p))
      self.assertTrue(os.path.exists(ass_p))

      burn_ass_subtitles_ffmpeg(raw_mp4, ass_p, burned_mp4)
      meta = probe_media_file(burned_mp4)
      self.assertEqual((meta.width, meta.height), (360, 640))

  def test_hardware_encoder_defaults_safely_and_formats_args(self):
    self.assertEqual(detect_hardware_encoder(), "libx264")
    nv_args = get_video_encode_args("h264_nvenc", "veryfast", 19)
    self.assertIn("h264_nvenc", nv_args)
    cpu_args = get_video_encode_args("libx264", "veryfast", 19, threads=2)
    self.assertIn("libx264", cpu_args)

  def test_studio_service_plan_and_job_endpoints(self):
    with tempfile.TemporaryDirectory() as tmp:
      svc = StudioService(db_path=os.path.join(tmp, "api.db"))
      self.assertEqual(svc.health()["status"], "ok")

      plan = svc.create_plan(
          user_idea="Python packaging, Unit testing",
          content_mode="shorts",
          output_language="English",
          target_videos=2,
          planner_name="rule",
      )
      self.assertEqual(plan["total_lessons"], 2)

      submitted = svc.submit_job("api_proj", plan, render_options={"project_dir": tmp}, auto_start_worker=False)
      job_id = submitted["job_id"]
      self.assertEqual(svc.get_job(job_id)["status"], "queued")

      svc.cancel_job(job_id)
      self.assertEqual(svc.get_job(job_id)["status"], "cancelled")

  def test_api_containment_duplicate_guard_metrics_and_xss_escape(self):
    from assets.repo import ThemeSpec  # noqa: E402
    from ui.studio_panels import build_theme_swatch_html  # noqa: E402
    from video.ffmpeg_utils import run_ffmpeg  # noqa: E402

    with tempfile.TemporaryDirectory() as tmp:
      svc = StudioService(db_path=os.path.join(tmp, "sec.db"))
      plan = {"schema_version": 2, "playlist_title": "Sec", "lessons": []}

      with self.assertRaises(PermissionError):
        svc.submit_job(
            "sec_proj",
            plan,
            render_options={"project_dir": "/etc"},
            auto_start_worker=False,
            strict_output_root=True,
        )

      first = svc.submit_job("dup_proj", plan, render_options={"project_dir": tmp}, auto_start_worker=False)
      self.assertEqual(first["status"], "queued")
      with self.assertRaises(FileExistsError):
        svc.submit_job("dup_proj", plan, render_options={"project_dir": tmp}, auto_start_worker=False)

      forced = svc.submit_job(
          "dup_proj", plan, render_options={"project_dir": tmp}, auto_start_worker=False, force_new=True
      )
      self.assertNotEqual(forced["job_id"], first["job_id"])
      m = svc.metrics()
      self.assertGreaterEqual(m["jobs"]["queued"], 2)

    html_swatch = build_theme_swatch_html(ThemeSpec(theme_id="x", name_ar="<script>alert(1)</script>", name_en="X"))
    self.assertNotIn("<script>", html_swatch)
    self.assertIn("&lt;script&gt;", html_swatch)

    with self.assertRaises(RuntimeError):
      run_ffmpeg(
          ["python3", "-c", "import time; time.sleep(2)"],
          context="timeout_test",
          timeout=1,
      )


if __name__ == "__main__":
  unittest.main()
