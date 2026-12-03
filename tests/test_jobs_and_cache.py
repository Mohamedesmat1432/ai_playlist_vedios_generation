"""Tests for SQLite background job queue, worker execution, cancellation, and segment cache."""

import os
import subprocess
import tempfile
import time
import unittest
from unittest import mock

from tests._stubs import install_optional_media_stubs

install_optional_media_stubs()

from db.store import StudioStore  # noqa: E402
from engine.cache import (  # noqa: E402
    compute_segment_fingerprint,
    get_cached_segment,
    prune_disk_caches,
    store_cached_segment,
)
from engine.jobs import JobManager  # noqa: E402
from engine.worker import run_worker_loop  # noqa: E402


async def _fake_tts_mp3(text, out_path, *args, **kwargs):
  subprocess.run(
      [
          "ffmpeg", "-y", "-f", "lavfi", "-i", "anullsrc=r=44100:cl=mono",
          "-t", "0.6", "-c:a", "libmp3lame", "-q:a", "4", out_path,
      ],
      stdout=subprocess.DEVNULL,
      stderr=subprocess.DEVNULL,
      check=True,
  )


class TestJobsAndCache(unittest.TestCase):
  def test_job_store_claim_and_cancel_lifecycle(self):
    with tempfile.TemporaryDirectory() as tmp:
      store = StudioStore(db_path=os.path.join(tmp, "jobs.db"))
      j1 = store.create_job("p1", "render_playlist", {"k": 1})
      j2 = store.create_job("p1", "render_playlist", {"k": 2})

      claimed = store.claim_next_job()
      self.assertIsNotNone(claimed)
      self.assertEqual(claimed["job_id"], j1)
      self.assertEqual(claimed["status"], "running")

      # Cancel queued j2 immediately
      store.request_cancel_job(j2)
      self.assertEqual(store.get_job(j2)["status"], "cancelled")
      self.assertIsNone(store.claim_next_job())

      store.update_job_progress(j1, 0.5, "Halfway")
      self.assertAlmostEqual(store.get_job(j1)["progress"], 0.5)
      store.complete_job(j1, result={"zip_path": "/tmp/z.zip"})
      self.assertEqual(store.get_job(j1)["status"], "completed")

  def test_worker_executes_queued_render_job_and_populates_segment_cache(self):
    with tempfile.TemporaryDirectory() as tmp:
      db_path = os.path.join(tmp, "studio.db")
      proj_dir = os.path.join(tmp, "proj")
      seg_cache_dir = os.path.join(tmp, "seg_cache")
      store = StudioStore(db_path=db_path)
      mgr = JobManager(store=store)
      plan = {
          "schema_version": 2,
          "playlist_title": "Worker Demo",
          "content_mode": "كورس احترافي (Course)",
          "total_lessons": 1,
          "lessons": [
              {
                  "lesson_number": 1,
                  "title": "Episode One",
                  "bgm_mood": "none",
                  "slides": [
                      {
                          "slide_title": "Slide A",
                          "bullet_points": ["Point 1"],
                          "narration": "Slide A narration",
                          "layout": "cards",
                          "character": "none",
                      }
                  ],
              }
          ],
      }
      job_id = mgr.submit_render_job(
          "proj_demo",
          plan,
          {
              "project_dir": proj_dir,
              "add_music": False,
              "use_intro_outro": False,
              "fetch_images": False,
              "generate_srt": True,
              "quality_preset": "أقصى سرعة (Ultra Fast)",
              "canvas_size": [480, 270],
              "use_motion_pipe": False,
          },
          auto_start_worker=False,
      )
      with mock.patch("video.pipeline.generate_tts", side_effect=_fake_tts_mp3), \
           mock.patch("engine.cache.SEGMENT_CACHE_DIR", seg_cache_dir):
        processed = run_worker_loop(db_path=db_path, once=True, idle_timeout=1.0)
      self.assertEqual(processed, 1)
      job = store.get_job(job_id)
      self.assertEqual(job["status"], "completed")
      self.assertTrue(os.path.exists(job["result"]["zip_path"]))
      self.assertTrue(any(f.endswith(".mkv") for f in os.listdir(seg_cache_dir)))

  def test_segment_fingerprint_and_lru_cache_pruning(self):
    slide1 = {"slide_title": "A", "bullet_points": ["x"], "narration": "hello"}
    slide2 = {"slide_title": "B", "bullet_points": ["x"], "narration": "hello"}
    tts_cfg = {"ar": "a", "en": "e", "rate": "+0%", "dual": True, "engine": "edge"}
    ren_cfg = {"canvas": [1280, 720], "quality": "fast", "mode": "course", "chars": True, "motion_pipe": False, "rtl": False}
    fp1 = compute_segment_fingerprint(slide1, tts_cfg, ren_cfg)
    fp1_again = compute_segment_fingerprint(slide1, tts_cfg, ren_cfg)
    fp2 = compute_segment_fingerprint(slide2, tts_cfg, ren_cfg)
    self.assertEqual(fp1, fp1_again)
    self.assertNotEqual(fp1, fp2)

    with tempfile.TemporaryDirectory() as tmp:
      store = StudioStore(db_path=os.path.join(tmp, "c.db"))
      cdir = os.path.join(tmp, "cache")
      src = os.path.join(tmp, "seg.mkv")
      with open(src, "wb") as f:
        f.write(b"X" * 2048)
      stored = store_cached_segment(fp1, "p1", 1, src, 2.5, store=store, cache_dir=cdir)
      self.assertIsNotNone(stored)
      self.assertEqual(get_cached_segment(fp1, store=store, cache_dir=cdir), stored)

      # Test LRU pruning over > 1MB directory
      big_old = os.path.join(cdir, "old.bin")
      big_new = os.path.join(cdir, "new.bin")
      with open(big_old, "wb") as f:
        f.write(b"A" * (900 * 1024))
      with open(big_new, "wb") as f:
        f.write(b"B" * (900 * 1024))
      os.utime(big_old, (time.time() - 500, time.time() - 500))
      freed = prune_disk_caches(store=store, max_cache_mb=1, cache_dirs=[cdir])
      self.assertGreater(freed, 0)
      self.assertFalse(os.path.exists(big_old))
      self.assertTrue(os.path.exists(big_new))


if __name__ == "__main__":
  unittest.main()
