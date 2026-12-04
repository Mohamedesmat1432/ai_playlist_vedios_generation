"""Unit tests for security hardening, --doctor diagnostics, API artifact routes, and thumbnail/metadata export."""

import os
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image

from tests._stubs import install_optional_media_stubs

install_optional_media_stubs()

from api.server import StudioService  # noqa: E402
from engine.cli import main as cli_main  # noqa: E402
from engine.doctor import format_doctor_report, run_doctor_checks  # noqa: E402
from video.talking_head import synthesize_talking_head_clip  # noqa: E402
from visuals.thumbnail import build_publish_metadata, generate_episode_thumbnail  # noqa: E402


class SeniorUpgradesTests(unittest.TestCase):

  def test_talking_head_uses_shell_false_and_tokenizes_paths(self):
    with tempfile.TemporaryDirectory() as tmp:
      img_p = os.path.join(tmp, "face portrait.png")
      aud_p = os.path.join(tmp, "voice clip.mp3")
      out_mp4 = os.path.join(tmp, "out head.mp4")
      Image.new("RGB", (32, 32), (10, 20, 30)).save(img_p)
      with open(aud_p, "wb") as fh:
        fh.write(b"ID3dummy")

      def _fake_run(cmd_args, **kwargs):
        self.assertIsInstance(cmd_args, list)
        self.assertIs(kwargs.get("shell"), False)
        self.assertIn(img_p, cmd_args)
        self.assertIn(aud_p, cmd_args)
        self.assertIn(out_mp4, cmd_args)
        with open(out_mp4, "wb") as ofh:
          ofh.write(b"0" * 3000)

      with patch.dict(os.environ, {"TALKING_HEAD_LOCAL_CMD": "python -m head --in {image} --audio {audio} --out {output}"}):
        with patch("video.talking_head.subprocess.run", side_effect=_fake_run):
          res = synthesize_talking_head_clip(img_p, aud_p, out_mp4=out_mp4)
      self.assertEqual(res, out_mp4)

  def test_api_import_path_validation_and_job_artifacts(self):
    with tempfile.TemporaryDirectory() as tmp:
      db_p = os.path.join(tmp, "api.db")
      svc = StudioService(db_path=db_p)

      # Reject importing from unapproved system paths
      with self.assertRaises(PermissionError):
        svc.import_pack("/etc/passwd", pack_id="bad_pack")

      # Allow importing from explicitly allowed dir
      allowed_dir = os.path.join(tmp, "allowed_packs")
      src_pack = os.path.join(allowed_dir, "demo_pack")
      os.makedirs(src_pack, exist_ok=True)
      Image.new("RGBA", (32, 32), (255, 0, 0, 255)).save(os.path.join(src_pack, "icon.png"))
      with patch.dict(os.environ, {"COURSE_IMPORT_ALLOW_DIRS": allowed_dir}):
        with patch("assets.pack_manager.REPO_PACKS_DIR", os.path.join(tmp, "packs")):
          imp = svc.import_pack(src_pack, pack_id="demo_pack")
          self.assertEqual(imp["indexed_count"], 1)

      # Verify job artifacts listing + traversal protection
      proj_dir = os.path.join(tmp, "proj_out")
      os.makedirs(proj_dir, exist_ok=True)
      mp4_p = os.path.join(proj_dir, "Lesson_01.mp4")
      with open(mp4_p, "wb") as fh:
        fh.write(b"12345")
      job_id = svc.store.create_job("pk1", "render_playlist", {"plan": {}, "render_options": {"project_dir": proj_dir}})
      svc.store.complete_job(job_id, result={"project_dir": proj_dir}, message="done")

      listed = svc.list_job_artifacts(job_id)
      self.assertEqual(listed["artifacts"][0]["filename"], "Lesson_01.mp4")
      resolved = svc.resolve_job_artifact_path(job_id, "Lesson_01.mp4")
      self.assertEqual(resolved, os.path.abspath(mp4_p))
      with self.assertRaises(ValueError):
        svc.resolve_job_artifact_path(job_id, "../api.db")

  def test_doctor_checks_and_cli_doctor_flag(self):
    with tempfile.TemporaryDirectory() as tmp:
      rep = run_doctor_checks(db_path=os.path.join(tmp, "doc.db"))
      self.assertTrue(rep["ok"])
      self.assertTrue(rep["ffmpeg_filters"]["loudnorm"])
      self.assertTrue(rep["ffmpeg_filters"]["ass"])
      self.assertTrue(rep["ffmpeg_filters"]["lut3d"])
      txt = format_doctor_report(rep)
      self.assertIn("AI Playlist Studio Doctor", txt)

      rc = cli_main(["--doctor"])
      self.assertEqual(rc, 0)

  def test_thumbnail_and_publish_metadata_generation(self):
    with tempfile.TemporaryDirectory() as tmp:
      t16 = os.path.join(tmp, "thumb_16_9.jpg")
      t9 = os.path.join(tmp, "thumb_9_16.jpg")
      generate_episode_thumbnail(
          "شرح Python المتقدم",
          t16,
          subtitle="أفضل الممارسات",
          badge_text="الحلقة 1",
          character="teacher",
          canvas_size=(1280, 720),
          is_ar=True,
      )
      generate_episode_thumbnail(
          "3 AI Productivity Hacks",
          t9,
          subtitle="Fast Shorts Guide",
          badge_text="SHORTS",
          character="hero",
          canvas_size=(720, 1280),
          is_ar=False,
      )
      self.assertTrue(os.path.isfile(t16))
      self.assertGreater(os.path.getsize(t16), 3000)
      self.assertTrue(os.path.isfile(t9))
      self.assertGreater(os.path.getsize(t9), 3000)

      meta = build_publish_metadata(
          "AI Course",
          {
              "title": "Lesson 1: Neural Nets",
              "slides": [{"slide_title": "Perceptron"}, {"slide_title": "Backprop"}],
          },
          timeline_dict={
              "video_clips": [
                  {"kind": "intro", "start_sec": 0.0},
                  {"kind": "slide", "start_sec": 3.5},
                  {"kind": "slide", "start_sec": 65.0},
                  {"kind": "outro", "start_sec": 95.0},
              ]
          },
          is_ar=False,
      )
      self.assertEqual(meta["chapters"][0]["timestamp"], "00:00")
      self.assertEqual(meta["chapters"][1]["timestamp"], "00:04")
      self.assertEqual(meta["chapters"][2]["timestamp"], "01:05")
      self.assertIn("01:05 - Backprop", meta["description"])
      self.assertTrue(any(h.startswith("#") for h in meta["hashtags"]))


if __name__ == "__main__":
  unittest.main()
