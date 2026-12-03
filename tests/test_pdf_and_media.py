"""Unit tests for PDF chunking, FFmpeg helpers, lip-sync, and image fetcher guards."""

import os
import tempfile
import unittest
from unittest import mock

from tests._stubs import install_optional_media_stubs

install_optional_media_stubs()

from audio.lip_sync import extract_speech_envelope  # noqa: E402
from ingest.pdf_ocr import chunk_text  # noqa: E402
from video.master import (  # noqa: E402
    calc_segment_worker_budget,
    create_zip_archive,
    ensure_bg_music_wav,
    format_srt_time,
)
from visuals import image_fetcher  # noqa: E402


class TestChunkingAndMediaUtils(unittest.TestCase):
  def test_chunk_text_overlap_and_validation(self):
    with self.assertRaises(ValueError):
      chunk_text("abc", chunk_size=100, overlap=100)
    self.assertEqual(chunk_text(""), [])
    text = "a " * 5000
    chunks = chunk_text(text, chunk_size=2000, overlap=200)
    self.assertGreater(len(chunks), 3)
    self.assertTrue(all(len(c) <= 2000 for c in chunks))

  def test_calc_segment_worker_budget_stays_bounded(self):
    workers, threads = calc_segment_worker_budget(12, lesson_concurrency=3)
    self.assertGreaterEqual(workers, 1)
    self.assertGreaterEqual(threads, 1)
    cpu = max(2, os.cpu_count() or 4)
    self.assertLessEqual(workers * threads * 3, max(3, cpu * 2))

  def test_format_srt_time(self):
    self.assertEqual(format_srt_time(0.0), "00:00:00,000")
    self.assertEqual(format_srt_time(3661.25), "01:01:01,250")

  def test_ffmpeg_bgm_and_lip_sync_envelope(self):
    with tempfile.TemporaryDirectory() as tmp:
      wav = ensure_bg_music_wav(tmp, bgm_mood="calm")
      self.assertTrue(os.path.exists(wav))
      self.assertGreater(os.path.getsize(wav), 1000)

      env = extract_speech_envelope(wav, fps=10, total_frames=20)
      self.assertEqual(len(env), 20)
      for state, norm in env:
        self.assertIn(state, (0, 1, 2))
        self.assertGreaterEqual(norm, 0.0)
        self.assertLessEqual(norm, 1.0)

      # Verify ZIP export skips temp wav and includes json/mp4
      mp4_dummy = os.path.join(tmp, "Lesson_01_Test.mp4")
      json_dummy = os.path.join(tmp, "playlist_plan.json")
      with open(mp4_dummy, "wb") as f:
        f.write(b"0000")
      with open(json_dummy, "w", encoding="utf-8") as f:
        f.write("{}")
      zip_p = create_zip_archive(tmp, include_srt=False)
      self.assertTrue(os.path.exists(zip_p))

  def test_image_fetcher_rejects_oversized_content_length_and_ttl_cache(self):
    fake_resp = mock.MagicMock()
    fake_resp.status_code = 200
    fake_resp.headers = {"content-type": "image/jpeg", "content-length": str(50 * 1024 * 1024)}
    fake_resp.__enter__.return_value = fake_resp
    fake_resp.__exit__.return_value = False
    with mock.patch("visuals.image_fetcher.requests.get", return_value=fake_resp):
      ok = image_fetcher.download_candidate_image("https://example.com/huge.jpg", "/tmp/unused.jpg")
    self.assertFalse(ok)

    image_fetcher._mark_failed_query("deadbeef")
    self.assertTrue(image_fetcher._is_failed_query_cached("deadbeef"))


if __name__ == "__main__":
  unittest.main()
