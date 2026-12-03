"""Unit tests for video.pipeline temp cleanup and SQLite metadata preservation."""

import asyncio
import os
import tempfile
import unittest
from unittest import mock

from tests._stubs import install_optional_media_stubs

install_optional_media_stubs()

from db.store import StudioStore  # noqa: E402
from video import pipeline  # noqa: E402


class _DummyStatus:
  def info(self, msg):
    pass


class _DummyBar:
  def progress(self, val):
    pass


class TestPipelineCleanupAndPersistence(unittest.TestCase):
  def test_temp_dir_and_bgm_cleaned_up_on_render_failure(self):
    with tempfile.TemporaryDirectory() as tmp:
      plan = {
          "playlist_title": "Demo",
          "content_mode": "كورس احترافي (Course)",
          "lessons": [
              {
                  "lesson_number": 1,
                  "title": "Lesson 1",
                  "bgm_mood": "calm",
                  "slides": [
                      {
                          "slide_title": "S1",
                          "bullet_points": ["P1"],
                          "narration": "Hello world",
                          "layout": "cards",
                          "character": "none",
                      }
                  ],
              }
          ],
      }

      async def _fail_tts(*args, **kwargs):
        raise RuntimeError("simulated TTS failure")

      with mock.patch("video.pipeline.generate_tts", side_effect=_fail_tts):
        with self.assertRaises(RuntimeError):
          asyncio.run(
              pipeline.render_playlist_turbo(
                  plan,
                  tmp,
                  "ar-SA-ZariyahNeural",
                  "en-US-AriaNeural",
                  add_music=True,
                  use_intro_outro=False,
                  progress_bar=_DummyBar(),
                  status_box=_DummyStatus(),
                  fetch_images=False,
              )
          )

      self.assertFalse(os.path.exists(os.path.join(tmp, "_tmp_l1")))
      self.assertFalse(os.path.exists(os.path.join(tmp, "_bg_pad_calm.wav")))

  def test_render_playlist_preserves_existing_output_language(self):
    with tempfile.TemporaryDirectory() as tmp:
      db_path = os.path.join(tmp, "studio.db")
      store = StudioStore(db_path=db_path)
      store.upsert_project(
          "proj_x",
          "Demo",
          "كورس احترافي (Course)",
          "English",
          (1280, 720),
          extracted_text="sample",
      )
      plan = {
          "playlist_title": "Demo",
          "content_mode": "كورس احترافي (Course)",
          "lessons": [
              {
                  "lesson_number": 1,
                  "title": "Lesson 1",
                  "bgm_mood": "none",
                  "slides": [],
              }
          ],
      }
      # Create pre-existing MP4 so lesson is skipped cleanly without calling ffmpeg/tts
      mp4_path = os.path.join(tmp, "Lesson_01_Lesson 1.mp4")
      with open(mp4_path, "wb") as f:
        f.write(b"12345")

      asyncio.run(
          pipeline.render_playlist_turbo(
              plan,
              tmp,
              "ar-SA-ZariyahNeural",
              "en-US-AriaNeural",
              add_music=False,
              use_intro_outro=False,
              progress_bar=_DummyBar(),
              status_box=_DummyStatus(),
              overwrite_videos=False,
              fetch_images=False,
              store=store,
              project_key="proj_x",
              output_language=None,
          )
      )
      proj = store.get_project("proj_x")
      self.assertEqual(proj["output_language"], "English")


if __name__ == "__main__":
  unittest.main()
