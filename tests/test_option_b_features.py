"""Unit tests for Option B: Multi-LLM (Ollama/OpenAI) Director + Layered Animated Cards."""

import json
import os
import tempfile
import types
import unittest
from unittest.mock import patch

from PIL import Image

from tests._stubs import install_optional_media_stubs

install_optional_media_stubs()

from engine.cli import build_arg_parser  # noqa: E402
from planning.base import PlanRequest  # noqa: E402
from video.compositor import HAS_CV2_COMP, LayerCompositor  # noqa: E402
from visuals.layouts import render_floating_badge_rgba  # noqa: E402


class OptionBTests(unittest.TestCase):

  def test_cli_accepts_ollama_and_openai_planners(self):
    p = build_arg_parser()
    args = p.parse_args(["--idea", "Test", "--planner", "ollama", "--llm-model", "qwen2.5:1.5b"])
    self.assertEqual(args.planner, "ollama")
    self.assertEqual(args.llm_model, "qwen2.5:1.5b")

  def test_ollama_director_plans_without_api_key_and_applies_microbeats(self):
    # Stub openai module minimally when absent on host, or patch llm.director.OpenAI
    from tests._stubs import install_stub_if_missing

    install_stub_if_missing("openai", {"OpenAI": object})
    from llm.director import GroqDirectorPlanner  # noqa: E402

    dense_nar = " ".join(f"token{i}" for i in range(32))
    payload = {
        "lessons": [{
            "title": "Docker Tips",
            "estimated_duration_seconds": 40,
            "bgm_mood": "upbeat",
            "slides": [{
                "slide_title": "Cache Layers",
                "bullet_points": ["Order COPY", "Pin base"],
                "pro_tip": "Keep pip layer early.",
                "narration": dense_nar,
                "visual_query": "container terminal code",
                "broll_query": "server rack",
                "layout": "cards",
                "camera_motion": "zoom_in",
            }],
        }]
    }

    fake_resp = types.SimpleNamespace(
        choices=[types.SimpleNamespace(message=types.SimpleNamespace(content=json.dumps(payload)))]
    )

    class _FakeOpenAI:
      def __init__(self, **kwargs):
        self.api_key = kwargs.get("api_key")
        self.chat = types.SimpleNamespace(
            completions=types.SimpleNamespace(create=lambda **kw: fake_resp)
        )

    with patch("llm.director.OpenAI", _FakeOpenAI):
      planner = GroqDirectorPlanner(
          model_name="qwen2.5:1.5b",
          base_url="http://localhost:11434/v1",
          provider="ollama",
      )
      self.assertEqual(planner.provider, "ollama")
      self.assertEqual(planner.api_key, "ollama")
      plan = planner.plan(
          PlanRequest(
              user_idea="Docker caching tips",
              content_mode="shorts",
              output_language="English",
              target_videos=1,
              title="Docker Short",
          )
      )
    slides = plan["lessons"][0]["slides"]
    self.assertEqual(len(slides), 2)
    self.assertEqual(slides[0]["camera_motion"], "punch_in")
    self.assertEqual(slides[1]["camera_motion"], "snap_zoom")

  def test_floating_badge_layer_and_compositor_animation(self):
    badge = render_floating_badge_rgba("Pro Tip: Use Cache", rtl=False, width=300, height=52)
    self.assertIsInstance(badge, Image.Image)
    self.assertEqual(badge.size, (300, 52))
    self.assertEqual(badge.mode, "RGBA")

    if HAS_CV2_COMP:
      import numpy as np

      comp = LayerCompositor(width=400, height=240, post_fx_flags=["vignette"])
      comp.add_animated_layer(badge, cx=200, cy=120)
      frame = np.zeros((240, 400, 3), dtype=np.uint8)
      comp.composite_lower_third(frame, progress=0.25)
      # Layer composited visibly around center
      self.assertGreater(int(frame[100:140, 150:250].sum()), 0)
      comp.close()

  def test_pipeline_builds_animated_extra_layers_with_safe_placement(self):
    from assets.repo import ThemeSpec  # noqa: E402
    from video.pipeline import _build_slide_extra_layers  # noqa: E402

    theme = ThemeSpec(theme_id="neon_dark", name_ar="داكن", name_en="Dark")
    vertical_layers = _build_slide_extra_layers(
        {"slide_title": "Hook", "pro_tip": ""},
        s_num=1,
        mode_key="shorts",
        theme_spec=theme,
        canvas_size=(720, 1280),
        ar_lesson=False,
        has_lower_third=True,
        has_manim=False,
    )
    self.assertEqual(len(vertical_layers), 1)
    img_v, cx_v, cy_v, kf_v = vertical_layers[0]
    self.assertIsInstance(img_v, Image.Image)
    self.assertEqual(cx_v, 360)
    self.assertGreater(cy_v, 1200)  # placed inside bottom strip below Shorts ASS safe zone
    self.assertEqual(len(kf_v), 4)

    # Landscape slide 2 with Manim on right moves floating badge to left corner
    land_layers = _build_slide_extra_layers(
        {"slide_title": "Tip", "pro_tip": "Use cache"},
        s_num=2,
        mode_key="course",
        theme_spec=theme,
        canvas_size=(1280, 720),
        ar_lesson=False,
        has_lower_third=False,
        has_manim=True,
    )
    self.assertEqual(len(land_layers), 1)
    _, cx_l, cy_l, _ = land_layers[0]
    self.assertLess(cx_l, 320)
    self.assertEqual(cy_l, 720 - 82)

  def test_studio_service_supports_ollama_and_validates_openai_key(self):
    from tests._stubs import install_stub_if_missing

    install_stub_if_missing("openai", {"OpenAI": object})
    from api.server import StudioService  # noqa: E402

    payload = {
        "lessons": [{
            "title": "API Ollama Ep",
            "estimated_duration_seconds": 30,
            "bgm_mood": "calm",
            "slides": [{
                "slide_title": "Intro",
                "bullet_points": ["Fast local inference"],
                "narration": "Local models work great.",
                "visual_query": "server",
                "layout": "cards",
                "camera_motion": "auto",
            }],
        }]
    }

    class _DummyCompletions:
      def create(self, **kwargs):
        msg = types.SimpleNamespace(content=json.dumps(payload))
        return types.SimpleNamespace(choices=[types.SimpleNamespace(message=msg)])

    class _DummyClient:
      def __init__(self, *args, **kwargs):
        self.chat = types.SimpleNamespace(completions=_DummyCompletions())

    with tempfile.TemporaryDirectory() as td:
      svc = StudioService(db_path=os.path.join(td, "studio.db"))
      with patch.dict(os.environ, {"OPENAI_API_KEY": ""}, clear=False):
        with self.assertRaises(ValueError):
          svc.create_plan(user_idea="Test", planner_name="openai")
      with patch("llm.director.OpenAI", side_effect=_DummyClient):
        plan = svc.create_plan(
            user_idea="Local LLM overview",
            content_mode="shorts",
            output_language="English",
            planner_name="ollama",
            llm_model="qwen2.5:1.5b",
        )
    self.assertEqual(plan["planner_used"], "ollama")
    self.assertEqual(plan["lessons"][0]["title"], "API Ollama Ep")

  def test_motion_pipe_encodes_extra_layers_with_static_camera(self):
    from video.motion_pipe import HAS_OPENCV_PIPE, encode_animated_segment_pipe  # noqa: E402

    if not HAS_OPENCV_PIPE:
      self.skipTest("OpenCV pipe not available on minimal host")
    import shutil
    import wave
    if not shutil.which("ffmpeg"):
      self.skipTest("ffmpeg missing")

    with tempfile.TemporaryDirectory() as td:
      bg_p = os.path.join(td, "bg.png")
      wav_p = os.path.join(td, "aud.wav")
      out_mkv = os.path.join(td, "seg.mkv")
      Image.new("RGB", (320, 180), (15, 25, 45)).save(bg_p)
      with wave.open(wav_p, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(22050)
        wf.writeframes(b"\x00\x00" * 22050)
      badge = render_floating_badge_rgba("LIVE BADGE", width=180, height=40)
      ok = encode_animated_segment_pipe(
          0,
          [bg_p],
          wav_p,
          1.0,
          out_mkv,
          fps=10,
          preset="ultrafast",
          crf=28,
          exact_dur=1.0,
          n_frames=10,
          pad_sec=0.0,
          camera_motion="static",
          extra_layers=[(badge, 160, 90, None)],
      )
      self.assertTrue(ok)
      self.assertTrue(os.path.isfile(out_mkv))
      self.assertGreater(os.path.getsize(out_mkv), 500)


if __name__ == "__main__":
  unittest.main()
