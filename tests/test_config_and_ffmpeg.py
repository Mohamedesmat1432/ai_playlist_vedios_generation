"""Unit tests for config env overrides and FFmpeg stderr error reporting."""

import logging
import os
import subprocess
import tempfile
import unittest
from unittest import mock

from tests._stubs import install_optional_media_stubs

install_optional_media_stubs()

import config  # noqa: E402
from video.master import _run_ffmpeg  # noqa: E402


class TestConfigAndFfmpegErrors(unittest.TestCase):
  def test_configure_logging_respects_log_level(self):
    with mock.patch.dict(os.environ, {"LOG_LEVEL": "DEBUG"}):
      logger = config.configure_logging()
      self.assertEqual(logger.level, logging.DEBUG)
    with mock.patch.dict(os.environ, {"LOG_LEVEL": "INFO"}):
      logger = config.configure_logging()
      self.assertEqual(logger.level, logging.INFO)

  def test_ensure_writable_dir_falls_back_when_unwritable(self):
    with mock.patch("config.os.makedirs", side_effect=[PermissionError("denied"), None]):
      fb = config.ensure_writable_dir("/root/forbidden_dir", "phase0_test_fb")
      self.assertTrue(fb.endswith("phase0_test_fb"))

  def test_run_ffmpeg_surfaces_stderr_on_failure(self):
    with tempfile.TemporaryDirectory() as tmp:
      missing_in = os.path.join(tmp, "does_not_exist.wav")
      out_mp4 = os.path.join(tmp, "out.mp4")
      with self.assertRaises(subprocess.CalledProcessError) as ctx:
        _run_ffmpeg(["ffmpeg", "-y", "-i", missing_in, out_mp4], context="unit_test_fail")
      self.assertTrue(ctx.exception.stderr)

  def test_load_local_env_respects_precedence(self):
    with tempfile.TemporaryDirectory() as tmp:
      with open(os.path.join(tmp, ".env"), "w", encoding="utf-8") as ef:
        ef.write('# comment\nGROQ_API_KEY=gsk_from_dotenv\nexport GROQ_MODEL="custom-model"\n')

      with mock.patch.dict(os.environ, {}, clear=True):
        config.load_local_env(tmp)
        self.assertEqual(os.environ.get("GROQ_API_KEY"), "gsk_from_dotenv")
        self.assertEqual(os.environ.get("GROQ_MODEL"), "custom-model")

      with mock.patch.dict(os.environ, {"GROQ_API_KEY": "gsk_from_env"}, clear=True):
        config.load_local_env(tmp)
        self.assertEqual(os.environ.get("GROQ_API_KEY"), "gsk_from_env")


if __name__ == "__main__":
  unittest.main()
