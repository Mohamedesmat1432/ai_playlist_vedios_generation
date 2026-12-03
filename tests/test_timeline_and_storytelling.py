"""Tests for StoryBible continuity, multi-speaker dialogue synthesis, and EpisodeTimeline IR."""

import asyncio
import json
import os
import subprocess
import tempfile
import unittest
from unittest import mock

from tests._stubs import install_optional_media_stubs

install_optional_media_stubs()

from assets.cast import CastRegistry  # noqa: E402
from audio.dialogue_synth import synthesize_dialogue_turns  # noqa: E402
from planning import PlanRequest, RuleBasedPlanner  # noqa: E402
from video.pipeline import render_playlist_turbo  # noqa: E402
from video.timeline_builder import build_episode_timeline  # noqa: E402


def _make_tone_mp3(path: str, freq: int = 350, dur: float = 0.5) -> None:
  subprocess.run(
      [
          "ffmpeg", "-y", "-f", "lavfi", "-i", f"sine=frequency={freq}:sample_rate=44100:duration={dur}",
          "-c:a", "libmp3lame", "-q:a", "4", path,
      ],
      stdout=subprocess.DEVNULL,
      stderr=subprocess.DEVNULL,
      check=True,
  )


class TestTimelineAndStorytelling(unittest.TestCase):
  def test_cartoon_planner_generates_story_bible_and_dialogue_turns(self):
    md = (
        "# The Robot Adventure\n"
        "## Meeting in the Lab\n"
        "- Welcome to the lab, young explorer!\n"
        "- Look at how the solar battery powers everything.\n"
        "> Curiosity sparks great discoveries.\n"
    )
    plan = RuleBasedPlanner().plan(
        PlanRequest(source_text=md, content_mode="cartoon", output_language="English", title="Robot Tale")
    )
    self.assertIsNotNone(plan.get("story_bible"))
    self.assertTrue(plan["story_bible"]["cast"])
    slide = plan["lessons"][0]["slides"][0]
    self.assertEqual(slide["layout"], "dialogue")
    self.assertEqual(len(slide["dialogue_turns"]), 2)
    self.assertNotEqual(slide["dialogue_turns"][0]["speaker"], slide["dialogue_turns"][1]["speaker"])

  def test_synthesize_dialogue_turns_uses_distinct_cast_voices_and_tracks_turns(self):
    called_voices = []

    async def _fake_tts(text, out_p, ar_v, en_v, **kwargs):
      called_voices.append((ar_v, en_v))
      _make_tone_mp3(out_p, freq=440 if len(called_voices) == 1 else 660, dur=0.5)

    turns = [
        {"speaker": "hero", "text": "Hello learner!"},
        {"speaker": "student", "text": "Ready to start!"},
    ]
    with tempfile.TemporaryDirectory() as tmp:
      out_mp3 = os.path.join(tmp, "dlg.mp3")
      path, sp_turns = asyncio.run(
          synthesize_dialogue_turns(turns, out_mp3, cast_registry=CastRegistry(), tts_fn=_fake_tts)
      )
      self.assertTrue(os.path.exists(path))
      self.assertEqual(len(sp_turns), 2)
      self.assertEqual(sp_turns[0][0], 0)
      self.assertEqual(sp_turns[1][0], 1)
      self.assertGreater(sp_turns[1][1], sp_turns[0][2])
      self.assertNotEqual(called_voices[0], called_voices[1])

  def test_build_episode_timeline_and_pipeline_exports_timeline_json(self):
    lesson = {"lesson_number": 1, "title": "Story Ep"}
    items = [
        (["/tmp/f1.bmp"], "/tmp/a1.mp3", "First scene narration text here.", False, True, "zoom_in", None),
        (["/tmp/f2.bmp"], "/tmp/a2.mp3", "Second scene wrap up text.", False, False, "static", None),
    ]
    tl = build_episode_timeline(lesson, items, [2.0, 1.5], canvas_size=(720, 1280), fps=15, bgm_path="/tmp/bgm.wav")
    self.assertEqual(tl.total_duration_sec, 3.5)
    self.assertEqual(len(tl.video_clips), 2)
    self.assertEqual(len(tl.audio_clips), 2)
    self.assertIsNotNone(tl.bgm_clip)
    self.assertGreaterEqual(len(tl.subtitles), 2)

    # Full pipeline render with dialogue turns writes timeline_l01.json
    plan = {
        "schema_version": 2,
        "playlist_title": "Story",
        "content_mode": "قصة / كرتون (Cartoon Story)",
        "lessons": [
            {
                "lesson_number": 1,
                "title": "Ep 1",
                "bgm_mood": "none",
                "slides": [
                    {
                        "slide_title": "Scene 1",
                        "bullet_points": ["Hi!", "Hello!"],
                        "narration": "Hi! Hello!",
                        "layout": "dialogue",
                        "character": "hero",
                        "dialogue_turns": [
                            {"speaker": "hero", "text": "Hi!"},
                            {"speaker": "student", "text": "Hello!"},
                        ],
                    }
                ],
            }
        ],
    }

    async def _fake_tts_simple(text, out_p, *a, **kw):
      _make_tone_mp3(out_p, dur=0.5)

    with tempfile.TemporaryDirectory() as tmp:
      seg_cache = os.path.join(tmp, "seg_cache")
      with mock.patch("audio.dialogue_synth.generate_tts", side_effect=_fake_tts_simple), \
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
                canvas_size=(480, 270),
                content_mode=plan["content_mode"],
                generate_srt=True,
                fetch_images=False,
                use_motion_pipe=False,
            )
        )
      tl_json = os.path.join(tmp, "timeline_l01.json")
      self.assertTrue(os.path.exists(tl_json))
      with open(tl_json, "r", encoding="utf-8") as fh:
        tl_data = json.load(fh)
      self.assertEqual(tl_data["episode_number"], 1)
      self.assertEqual(len(tl_data["video_clips"]), 1)


if __name__ == "__main__":
  unittest.main()
