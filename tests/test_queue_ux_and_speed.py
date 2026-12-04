"""Tests for queue recovery, worker.log capture, full_pipeline worker jobs, and slide cache hits."""

import os
import subprocess
import tempfile
import unittest
from unittest import mock

from tests._stubs import install_optional_media_stubs

install_optional_media_stubs()

from db.store import StudioStore  # noqa: E402
from engine.jobs import JobManager  # noqa: E402
from engine.worker import run_worker_loop  # noqa: E402
from visuals.layouts import _build_slide_chrome_cached, draw_content_slide  # noqa: E402


async def _fake_tts_mp3(text, out_path, *args, **kwargs):
  subprocess.run(
      [
          "ffmpeg", "-y", "-f", "lavfi", "-i", "anullsrc=r=44100:cl=mono",
          "-t", "0.5", "-c:a", "libmp3lame", "-q:a", "4", out_path,
      ],
      stdout=subprocess.DEVNULL,
      stderr=subprocess.DEVNULL,
      check=True,
  )


class TestQueueUXAndSpeed(unittest.TestCase):
  def test_recover_stale_running_jobs_requeues_orphaned_jobs(self):
    with tempfile.TemporaryDirectory() as tmp:
      store = StudioStore(db_path=os.path.join(tmp, "q.db"))
      jid = store.create_job("p1", "render_playlist", {})
      claimed = store.claim_next_job()
      self.assertEqual(claimed["job_id"], jid)
      self.assertEqual(store.get_job(jid)["status"], "running")

      cnt = store.recover_stale_running_jobs(requeue=True)
      self.assertEqual(cnt, 1)
      self.assertEqual(store.get_job(jid)["status"], "queued")

  def test_worker_startup_failure_captures_worker_log_and_fails_job(self):
    with tempfile.TemporaryDirectory() as tmp:
      store = StudioStore(db_path=os.path.join(tmp, "q.db"))
      mgr = JobManager(store=store)
      jid = store.create_job("p1", "render_playlist", {})

      fake_proc = mock.MagicMock()
      fake_proc.pid = 99999
      fake_proc.poll.return_value = 1

      def _fake_popen(*args, **kwargs):
        with open(mgr.log_path, "a", encoding="utf-8") as lf:
          lf.write("Traceback: simulated ModuleNotFoundError\n")
        return fake_proc

      with mock.patch("engine.jobs.subprocess.Popen", side_effect=_fake_popen):
        ok = mgr.ensure_background_worker(verify_startup=True, fail_job_id=jid)

      self.assertFalse(ok)
      job = store.get_job(jid)
      self.assertEqual(job["status"], "failed")
      self.assertIn("simulated ModuleNotFoundError", job["error_msg"])
      self.assertIn("simulated ModuleNotFoundError", mgr.get_worker_log_tail())

  def test_full_pipeline_background_job_runs_end_to_end(self):
    with tempfile.TemporaryDirectory() as tmp:
      db_path = os.path.join(tmp, "studio.db")
      proj_dir = os.path.join(tmp, "proj")
      seg_cache = os.path.join(tmp, "seg_cache")
      store = StudioStore(db_path=db_path)
      mgr = JobManager(store=store)

      jid = mgr.submit_full_pipeline_job(
          "full_p",
          pipeline_options={
              "pdf_path": None,
              "cached_text": "",
              "title": "Queue Full Demo",
              "user_idea": "Python automation, FastAPI testing",
              "target_videos": 1,
              "planner": "rule",
          },
          render_options={
              "project_dir": proj_dir,
              "add_music": False,
              "use_intro_outro": False,
              "fetch_images": False,
              "generate_srt": True,
              "quality_preset": "أقصى سرعة (Ultra Fast)",
              "canvas_size": [480, 270],
              "content_mode": "كورس احترافي (Course)",
              "output_language": "English",
              "use_motion_pipe": False,
          },
          auto_start_worker=False,
      )
      with mock.patch("video.pipeline.generate_tts", side_effect=_fake_tts_mp3), \
           mock.patch("engine.cache.SEGMENT_CACHE_DIR", seg_cache):
        processed = run_worker_loop(db_path=db_path, once=True, idle_timeout=1.0)
      self.assertEqual(processed, 1)
      job = store.get_job(jid)
      self.assertEqual(job["status"], "completed")
      self.assertTrue(os.path.exists(job["result"]["plan_path"]))
      self.assertTrue(os.path.exists(job["result"]["zip_path"]))

  def test_slide_chrome_cache_reuses_base_across_reveal_steps(self):
    _build_slide_chrome_cached.cache_clear()
    bullets = ["First point", "Second point", "Third point"]
    with tempfile.TemporaryDirectory() as tmp:
      for vis_k in (1, 2, 3):
        draw_content_slide(
            "Course",
            "Cached Slide",
            bullets,
            None,
            os.path.join(tmp, f"f_{vis_k}.bmp"),
            1,
            3,
            visible_bullets=vis_k,
            show_tip=(vis_k == 3),
            pro_tip="Remember to cache!",
            canvas_size=(640, 360),
        )
      info = _build_slide_chrome_cached.cache_info()
      self.assertGreaterEqual(info.hits, 2)

  def test_cross_container_heartbeat_and_old_job_pruning(self):
    with tempfile.TemporaryDirectory() as tmp:
      store = StudioStore(db_path=os.path.join(tmp, "hb.db"))
      mgr = JobManager(store=store)
      self.assertFalse(mgr.is_worker_alive())

      store.upsert_worker_heartbeat("worker-container:1", hostname="worker-container", pid=999999, current_job_id="j1")
      self.assertTrue(mgr.is_worker_alive())
      self.assertEqual(store.count_active_workers(max_age_sec=20.0), 1)
      store.remove_worker_heartbeat("worker-container:1")
      self.assertFalse(mgr.is_worker_alive())

      jid = store.create_job("old_p", "render_playlist", {})
      store.complete_job(jid, result={"project_dir": tmp})
      # Backdate completion > 40 days to verify retention cleanup
      import sqlite3
      with sqlite3.connect(store.db_path) as conn:
        conn.execute("UPDATE jobs SET updated_at=1000.0 WHERE job_id=?", (jid,))
      pruned = store.prune_old_jobs(max_age_days=30)
      self.assertEqual(pruned, 1)
      self.assertIsNone(store.get_job(jid))


if __name__ == "__main__":
  unittest.main()
