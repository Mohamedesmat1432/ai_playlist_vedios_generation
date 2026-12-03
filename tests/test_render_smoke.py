"""End-to-end smoke test: RuleBasedPlanner -> Pillow slides -> FFmpeg MP4 + SRT + ZIP."""

import asyncio
import json
import os
import subprocess
import tempfile
import unittest
from unittest import mock

from tests._stubs import install_optional_media_stubs

install_optional_media_stubs()

from engine.events import ProgressEvent  # noqa: E402
from planning import PlanRequest, RuleBasedPlanner  # noqa: E402
from video.master import create_zip_archive  # noqa: E402
from video.pipeline import render_playlist_turbo  # noqa: E402


async def _fake_generate_tts(text, out_path, *args, **kwargs):
  """Generate a valid 0.7s silent MP3 locally via FFmpeg (no internet needed)."""
  subprocess.run(
      [
          "ffmpeg", "-y", "-f", "lavfi", "-i", "anullsrc=r=44100:cl=mono",
          "-t", "0.7", "-c:a", "libmp3lame", "-q:a", "4", out_path,
      ],
      stdout=subprocess.DEVNULL,
      stderr=subprocess.DEVNULL,
      check=True,
  )


class TestEducationalMVPSmoke(unittest.TestCase):
  def test_zero_ai_end_to_end_render_smoke(self):
    md = (
        "# Smoke Course\n"
        "## Core Principle\n"
        "- Deterministic planning builds reliable scenes.\n"
        "- Local rendering avoids external API limits.\n"
        "> Test every layer early.\n\n"
        "## Execution Steps\n"
        "1. Parse document structure cleanly.\n"
        "2. Render slides, audio, and FFmpeg timeline.\n"
    )
    planner = RuleBasedPlanner()
    plan = planner.plan(
        PlanRequest(
            source_text=md,
            content_mode="educational",
            output_language="English",
            trial_mode=True,
            title="Smoke Course",
            source_type="markdown",
        )
    )
    events = []
    with tempfile.TemporaryDirectory() as tmp:
      with mock.patch("video.pipeline.generate_tts", side_effect=_fake_generate_tts):
        asyncio.run(
            render_playlist_turbo(
                plan,
                tmp,
                "ar-SA-ZariyahNeural",
                "en-US-AriaNeural",
                add_music=True,
                use_intro_outro=False,
                quality_preset="أقصى سرعة (Ultra Fast)",
                canvas_size=(640, 360),
                content_mode=plan["content_mode"],
                generate_srt=True,
                fetch_images=False,
                enable_characters=True,
                use_motion_pipe=False,
                on_progress=events.append,
            )
        )
      zip_path = create_zip_archive(tmp, include_srt=True)
      self.assertTrue(os.path.exists(zip_path))

      mp4s = [f for f in os.listdir(tmp) if f.endswith(".mp4")]
      srts = [f for f in os.listdir(tmp) if f.endswith(".srt")]
      self.assertEqual(len(mp4s), 1)
      self.assertEqual(len(srts), 1)
      self.assertTrue(os.path.exists(os.path.join(tmp, "playlist_plan.json")))
      self.assertTrue(any(isinstance(e, ProgressEvent) and e.progress == 1.0 for e in events))

      # Probe generated MP4 streams via ffprobe
      probe = subprocess.run(
          [
              "ffprobe", "-v", "error", "-show_entries", "stream=codec_type,codec_name",
              "-of", "json", os.path.join(tmp, mp4s[0]),
          ],
          stdout=subprocess.PIPE,
          stderr=subprocess.PIPE,
          text=True,
          check=True,
      )
      streams = json.loads(probe.stdout).get("streams", [])
      codecs = {s["codec_type"]: s["codec_name"] for s in streams}
      self.assertEqual(codecs.get("video"), "h264")
      self.assertEqual(codecs.get("audio"), "aac")


if __name__ == "__main__":
  unittest.main()
