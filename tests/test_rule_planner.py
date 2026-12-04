"""Unit tests for deterministic RuleBasedPlanner, duration estimation, and CLI."""

import json
import os
import tempfile
import unittest

from engine.cli import main as cli_main
from engine.events import ProgressEvent
from planning import PlanRequest, RuleBasedPlanner, estimate_episode_seconds, estimate_narration_seconds
from planning.rule_planner import _derive_visual_query
from schemas.plan import resolve_content_mode


class TestRuleBasedPlannerAndCLI(unittest.TestCase):
  def test_resolve_content_mode_supports_keys_and_labels(self):
    lbl, cfg = resolve_content_mode("shorts")
    self.assertEqual(cfg["key"], "shorts")
    self.assertEqual(cfg["default_aspect"], (720, 1280))
    lbl2, cfg2 = resolve_content_mode(lbl)
    self.assertEqual(lbl, lbl2)
    self.assertEqual(cfg2["key"], "shorts")

  def test_duration_estimation_scales_with_rate(self):
    text = " ".join(["word"] * 60)
    normal = estimate_narration_seconds(text, tts_rate="+0%", is_ar=False)
    fast = estimate_narration_seconds(text, tts_rate="+20%", is_ar=False)
    slow = estimate_narration_seconds(text, tts_rate="-10%", is_ar=False)
    self.assertGreater(slow, normal)
    self.assertGreater(normal, fast)
    ep_sec = estimate_episode_seconds([{"narration": text}, {"narration": text}])
    self.assertGreater(ep_sec, 40)

  def test_rule_planner_arabic_markdown_produces_valid_consistent_plan(self):
    md = (
        "# مقدمة في البرمجة\n"
        "## المتغيرات والبيانات\n"
        "- المتغير يخزن القيمة في الذاكرة.\n"
        "- اختيار اسم واضح يسهل قراءة الكود.\n"
        "> استخدم أسماء معبرة دائماً.\n\n"
        "## خطوات كتابة أول برنامج\n"
        "1. افتح المحرر واكتب دالة البداية.\n"
        "2. شغّل الكود وتحقق من النتيجة.\n"
    )
    events = []
    planner = RuleBasedPlanner()
    req = PlanRequest(
        source_text=md,
        content_mode="course",
        output_language="العربية (شرح عربي كامل)",
        title="كورس بايثون",
        source_type="markdown",
    )
    plan = planner.plan(req, on_progress=events.append)
    self.assertEqual(plan["planner_used"], "rule_based")
    self.assertEqual(plan["mode_key"], "course")
    self.assertEqual(plan["total_lessons"], 1)
    slides = plan["lessons"][0]["slides"]
    self.assertEqual(len(slides), 2)
    self.assertEqual(slides[1]["layout"], "steps")
    # Character consistency across episode
    self.assertEqual(slides[0]["character"], slides[1]["character"])
    self.assertTrue(any(isinstance(e, ProgressEvent) and e.progress == 1.0 for e in events))

  def test_rule_planner_idea_only_shorts_clamps_duration(self):
    planner = RuleBasedPlanner()
    req = PlanRequest(
        user_idea="Python tips, FastAPI routing, Docker caching",
        content_mode="shorts",
        output_language="English",
        target_videos=3,
        title="Dev Shorts",
        source_type="idea",
    )
    plan = planner.plan(req)
    self.assertEqual(plan["total_lessons"], 3)
    for ep in plan["lessons"]:
      self.assertLessEqual(ep["estimated_duration_seconds"], 58)
      self.assertGreaterEqual(len(ep["slides"]), 3)

  def test_cli_plan_only_generates_json_without_api_key(self):
    with tempfile.TemporaryDirectory() as tmp:
      md_path = os.path.join(tmp, "lesson.md")
      out_dir = os.path.join(tmp, "out")
      with open(md_path, "w", encoding="utf-8") as f:
        f.write(
            "# Lesson One\n## Overview\nPython powers automation and data pipelines cleanly.\n"
            "## Comparison\nComparing compiled vs interpreted workflows shows trade-offs.\n"
        )
      rc = cli_main([
          "--input", md_path,
          "--planner", "rule",
          "--mode", "educational",
          "--lang", "en",
          "--out", out_dir,
          "--plan-only",
      ])
      self.assertEqual(rc, 0)
      plan_file = os.path.join(out_dir, "playlist_plan.json")
      self.assertTrue(os.path.exists(plan_file))
      with open(plan_file, "r", encoding="utf-8") as pf:
        data = json.load(pf)
      self.assertEqual(data["planner_used"], "rule_based")
      self.assertEqual(data["mode_key"], "educational")
      self.assertGreaterEqual(data["total_lessons"], 1)

  def test_derive_visual_query_maps_diverse_arabic_topics(self):
    q_med = _derive_visual_query("تشريح القلب", "يعمل القلب على ضخ الدم في الجسم", "educational")
    self.assertIn("heart", q_med.lower())
    q_space = _derive_visual_query("استكشاف الفضاء", "دراسة الكواكب والمجرات في علم الفلك", "cinema")
    self.assertIn("space", q_space.lower())


if __name__ == "__main__":
  unittest.main()
