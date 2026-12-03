"""Tests for uploaded short video ingestion, aspect adaptation, >14 xfade merge, and audio ducking."""

import asyncio
import json
import os
import subprocess
import tempfile
import unittest
from unittest import mock

from tests._stubs import install_optional_media_stubs

install_optional_media_stubs()

from ingest.media_probe import probe_media_file, save_uploaded_media  # noqa: E402
from schemas.plan import normalize_and_validate_plan  # noqa: E402
from video.ffmpeg_utils import merge_segments_hierarchical_xfade, normalize_video_clip_segment  # noqa: E402
from video.master import ensure_bg_music_wav  # noqa: E402
from video.pipeline import render_playlist_turbo  # noqa: E402


def _make_test_clip(path: str, width: int = 320, height: int = 180, dur: float = 0.8) -> None:
  subprocess.run(
      [
          "ffmpeg", "-y",
          "-f", "lavfi", "-i", f"testsrc2=size={width}x{height}:rate=15:duration={dur}",
          "-f", "lavfi", "-i", f"sine=frequency=440:sample_rate=44100:duration={dur}",
          "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
          "-c:a", "aac", "-b:a", "96k", path,
      ],
      stdout=subprocess.DEVNULL,
      stderr=subprocess.DEVNULL,
      check=True,
  )


def _make_test_audio(path: str, dur: float = 1.0) -> None:
  subprocess.run(
      [
          "ffmpeg", "-y", "-f", "lavfi", "-i", f"sine=frequency=330:sample_rate=44100:duration={dur}",
          "-c:a", "libmp3lame", "-q:a", "4", path,
      ],
      stdout=subprocess.DEVNULL,
      stderr=subprocess.DEVNULL,
      check=True,
  )


class TestVideoClipIngestAndXfade(unittest.TestCase):
  def test_schema_v2_media_source_validation(self):
    plan = normalize_and_validate_plan({
        "schema_version": 2,
        "playlist_title": "Clip Demo",
        "lessons": [
            {
                "title": "Ep 1",
                "slides": [
                    {
                        "slide_title": "Clip Scene",
                        "narration": "Watch this clip",
                        "media_source": {
                            "source_path": "/tmp/clip.mp4",
                            "media_type": "video",
                            "trim_start": 1.0,
                            "trim_end": 4.0,
                            "audio_mode": "mix",
                            "fit_mode": "blur_pad",
                        },
                    }
                ],
            }
        ],
    })
    ms = plan["lessons"][0]["slides"][0]["media_source"]
    self.assertEqual(ms["media_type"], "video")
    self.assertEqual(ms["audio_mode"], "mix")
    self.assertEqual(ms["fit_mode"], "blur_pad")

  def test_save_uploaded_media_and_normalize_clip_aspect_ratio(self):
    with tempfile.TemporaryDirectory() as tmp:
      src_mp4 = os.path.join(tmp, "landscape.mp4")
      aud_mp3 = os.path.join(tmp, "nar.mp3")
      out_mkv = os.path.join(tmp, "norm_vertical.mkv")
      _make_test_clip(src_mp4, width=320, height=180, dur=0.7)
      _make_test_audio(aud_mp3, dur=1.2)

      with open(src_mp4, "rb") as fh:
        meta = save_uploaded_media(fh.read(), "my_clip.mp4", os.path.join(tmp, "uploads"))
      self.assertEqual(meta.media_type, "video")
      self.assertEqual((meta.width, meta.height), (320, 180))
      self.assertTrue(meta.has_audio)

      # Reject unsupported extension
      with self.assertRaises(ValueError):
        save_uploaded_media(b"bad", "malware.exe", tmp)

      # Adapt 16:9 clip to 9:16 vertical target (240x426) with blur_pad + mix + tpad extension
      normalize_video_clip_segment(
          meta.path, aud_mp3, out_mkv,
          target_w=240, target_h=426, fps=12, preset="ultrafast", crf=24,
          exact_dur=1.25, n_frames=15, pad_sec=0.05, audio_mode="mix", fit_mode="blur_pad",
      )
      out_meta = probe_media_file(out_mkv)
      self.assertEqual((out_meta.width, out_meta.height), (240, 426))
      self.assertGreaterEqual(out_meta.duration_sec, 1.1)

  def test_pipeline_renders_video_clip_slide_end_to_end(self):
    with tempfile.TemporaryDirectory() as tmp:
      clip_mp4 = os.path.join(tmp, "broll.mp4")
      _make_test_clip(clip_mp4, width=320, height=180, dur=0.9)
      plan = normalize_and_validate_plan({
          "schema_version": 2,
          "playlist_title": "Mixed Media",
          "lessons": [
              {
                  "lesson_number": 1,
                  "title": "B-Roll Lesson",
                  "bgm_mood": "upbeat",
                  "slides": [
                      {
                          "slide_title": "Clip Slide",
                          "narration": "This scene uses an uploaded short video clip.",
                          "media_source": {
                              "source_path": clip_mp4,
                              "media_type": "video",
                              "audio_mode": "replace",
                              "fit_mode": "cover",
                          },
                      }
                  ],
              }
          ],
      })

      async def _fake_tts(text, out_p, *a, **kw):
        _make_test_audio(out_p, dur=0.8)

      seg_cache = os.path.join(tmp, "seg_cache")
      with mock.patch("video.pipeline.generate_tts", side_effect=_fake_tts), \
           mock.patch("engine.cache.SEGMENT_CACHE_DIR", seg_cache):
        asyncio.run(
            render_playlist_turbo(
                plan,
                tmp,
                "ar-SA-ZariyahNeural",
                "en-US-AriaNeural",
                add_music=True,
                use_intro_outro=False,
                quality_preset="أقصى سرعة (Ultra Fast)",
                canvas_size=(320, 180),
                fetch_images=False,
                use_motion_pipe=False,
            )
        )
      mp4s = [f for f in os.listdir(tmp) if f.startswith("Lesson_") and f.endswith(".mp4")]
      self.assertEqual(len(mp4s), 1)
      out_meta = probe_media_file(os.path.join(tmp, mp4s[0]))
      self.assertEqual((out_meta.width, out_meta.height), (320, 180))
      self.assertTrue(out_meta.has_audio)

  def test_hierarchical_xfade_supports_more_than_14_segments_with_ducking(self):
    with tempfile.TemporaryDirectory() as tmp:
      seg_src = os.path.join(tmp, "seg_base.mkv")
      aud_src = os.path.join(tmp, "aud.mp3")
      _make_test_clip(seg_src, width=240, height=136, dur=0.8)
      _make_test_audio(aud_src, dur=0.8)

      norm_seg = os.path.join(tmp, "seg_norm.mkv")
      normalize_video_clip_segment(
          seg_src, aud_src, norm_seg,
          target_w=240, target_h=136, fps=12, preset="ultrafast", crf=24,
          exact_dur=0.75, n_frames=9, pad_sec=0.0,
      )
      bg_wav = ensure_bg_music_wav(tmp, bgm_mood="calm")
      segs = [norm_seg] * 15
      durs = [0.75] * 15
      out_mp4 = os.path.join(tmp, "merged_15.mp4")

      merge_segments_hierarchical_xfade(
          segment_files=segs,
          seg_durs=durs,
          output_mp4=out_mp4,
          temp_dir=tmp,
          fps=12,
          preset="ultrafast",
          crf=24,
          rtl=False,
          t_trans=0.25,
          has_music=True,
          bg_wav_path=bg_wav,
          speech_filter="highpass=f=80,alimiter=limit=0.95",
          max_batch=8,
      )
      meta = probe_media_file(out_mp4)
      self.assertEqual((meta.width, meta.height), (240, 136))
      self.assertTrue(meta.has_audio)
      self.assertGreater(meta.duration_sec, 6.0)


if __name__ == "__main__":
  unittest.main()
