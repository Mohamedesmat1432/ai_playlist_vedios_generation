"""Unit tests for TTS text preparation, bilingual splitting, and BiDi helpers."""

import asyncio
import os
import subprocess
import tempfile
import unittest

from unittest import mock

from tests._stubs import install_optional_media_stubs

install_optional_media_stubs()

from assets.cast import CastRegistry  # noqa: E402
from audio.dialogue_synth import synthesize_dialogue_turns  # noqa: E402
from audio.tts_router import (  # noqa: E402
    DEFAULT_UNIFIED_VOICE,
    UNIFIED_VOICE_OPTIONS,
    _split_bilingual_tts_segments,
    _split_long_tts_text,
    _tts_save_single,
    prepare_tts_text,
)
from visuals.text_bidi import LRI, PDI, is_arabic, isolate_ltr_in_rtl  # noqa: E402


class TestTTSAndBidi(unittest.TestCase):
  def test_prepare_tts_text_cleans_markdown_and_separates_scripts(self):
    raw = "نشرح `API_Routing` -> والـMiddleware و $var"
    cleaned = prepare_tts_text(raw)
    self.assertNotIn("`", cleaned)
    self.assertNotIn("->", cleaned)
    self.assertNotIn("$", cleaned)
    self.assertIn("API Routing", cleaned)

  def test_split_bilingual_tts_segments_splits_ar_and_en(self):
    txt = "مرحباً بكم سنتعلم اليوم API Routing مع Python Scripts خطوة بخطوة"
    segs = _split_bilingual_tts_segments(txt, "ar-SA-ZariyahNeural", "en-US-AriaNeural", dual_voice=True)
    voices = [v for v, _ in segs]
    self.assertIn("ar-SA-ZariyahNeural", voices)
    self.assertIn("en-US-AriaNeural", voices)

  def test_split_bilingual_tts_segments_respects_dual_voice_false(self):
    txt = "مرحباً بكم في Middleware Parameters"
    segs = _split_bilingual_tts_segments(txt, "ar-SA-ZariyahNeural", "en-US-AriaNeural", dual_voice=False)
    self.assertEqual(len(segs), 1)
    self.assertEqual(segs[0][0], "ar-SA-ZariyahNeural")

  def test_unified_voice_keeps_same_voice_for_arabic_and_english(self):
    mixed = "مرحباً بكم سنتعلم اليوم API Routing مع Python Scripts"
    en_only = "API Routing and Middleware Parameters"
    segs_mixed = _split_bilingual_tts_segments(mixed, "ar-EG-SalmaNeural")
    segs_en = _split_bilingual_tts_segments(en_only, "ar-EG-SalmaNeural")
    self.assertEqual(segs_mixed, [("ar-EG-SalmaNeural", mixed)])
    self.assertEqual(segs_en, [("ar-EG-SalmaNeural", en_only)])
    self.assertIn(DEFAULT_UNIFIED_VOICE, UNIFIED_VOICE_OPTIONS.values())
    self.assertIn("ar-EG-SalmaNeural", UNIFIED_VOICE_OPTIONS.values())
    self.assertIn("en-US-AriaNeural", UNIFIED_VOICE_OPTIONS.values())

  def test_dialogue_synth_uses_same_voice_when_unified(self):
    called_voices = []

    async def _fake_tts(text, out_p, ar_v, en_v, **kwargs):
      called_voices.append((ar_v, en_v))
      subprocess.run(
          [
              "ffmpeg", "-y", "-f", "lavfi", "-i", "anullsrc=r=44100:cl=mono",
              "-t", "0.25", "-c:a", "libmp3lame", "-q:a", "4", out_p,
          ],
          stdout=subprocess.DEVNULL,
          stderr=subprocess.DEVNULL,
          check=True,
      )

    turns = [
        {"speaker": "hero", "text": "مرحباً بكم في API Design"},
        {"speaker": "student", "text": "Ready to start!"},
    ]
    with tempfile.TemporaryDirectory() as tmp:
      out_mp3 = os.path.join(tmp, "dlg_unified.mp3")
      asyncio.run(
          synthesize_dialogue_turns(
              turns,
              out_mp3,
              cast_registry=CastRegistry(),
              fallback_ar="ar-SA-ZariyahNeural",
              fallback_en="ar-SA-ZariyahNeural",
              dual_voice=False,
              tts_fn=_fake_tts,
          )
      )
      self.assertEqual(len(called_voices), 2)
      self.assertEqual(called_voices[0][0], called_voices[0][1])
      self.assertEqual(called_voices[1][0], called_voices[1][1])

  def test_is_arabic_and_ltr_isolation(self):
    self.assertTrue(is_arabic("مرحبا Python"))
    self.assertFalse(is_arabic("Hello Python 123"))
    isolated = isolate_ltr_in_rtl("تعلّم FastAPI هنا")
    self.assertIn(f"{LRI}FastAPI{PDI}", isolated)

  def test_tts_long_split_and_timeout_fallback(self):
    long_txt = " ".join(f"Sentence number {i} explains concepts." for i in range(60))
    chunks = _split_long_tts_text(long_txt, max_chars=300)
    self.assertGreater(len(chunks), 2)
    self.assertTrue(all(len(c) <= 300 for c in chunks))

    class _TimeoutComm:
      def __init__(self, *a, **kw):
        pass

      async def save(self, out_path):
        raise TimeoutError("simulated websocket timeout")

    with tempfile.TemporaryDirectory() as tmp:
      out_mp3 = os.path.join(tmp, "fb.mp3")
      with mock.patch("audio.tts_router._build_edge_communicate", side_effect=lambda *a, **kw: _TimeoutComm()), \
           mock.patch("audio.tts_router._synth_piper_sync", return_value=False), \
           mock.patch("audio.tts_router._synth_kokoro_sync", return_value=False), \
           mock.patch("audio.tts_router._synth_espeak_sync", return_value=False), \
           mock.patch.dict(os.environ, {"COURSE_ALLOW_SILENT_TTS_FALLBACK": "1"}):
        asyncio.run(_tts_save_single("Hello fallback", out_mp3, "en-US-GuyNeural", retries=1))
        self.assertTrue(os.path.exists(out_mp3))
        self.assertGreater(os.path.getsize(out_mp3), 300)


if __name__ == "__main__":
  unittest.main()
