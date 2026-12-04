"""Tests for Shorts/Tips hook & micro-beat splitting and bilingual AR/EN UI strings."""

import unittest

from tests._stubs import install_optional_media_stubs

install_optional_media_stubs()

from planning import PlanRequest, RuleBasedPlanner  # noqa: E402
from planning.rule_planner import apply_social_microbeat_pacing  # noqa: E402
from ui.i18n import UI_STRINGS, t  # noqa: E402


class UxAndHooksTests(unittest.TestCase):

  def test_social_microbeat_splitting_preserves_course_and_enhances_shorts(self):
    dense_nar = " ".join(f"word{i}" for i in range(34))
    slides = [{
        "slide_title": "FastAPI Caching",
        "bullet_points": ["Cache hit", "Low latency", "Redis TTL", "Clean API"],
        "narration": dense_nar,
        "broll_query": "server rack",
        "camera_motion": "zoom_in",
        "layout": "cards",
        "mood": "excited",
    }]

    # Non-social course mode stays untouched
    course_res = apply_social_microbeat_pacing(slides, "course")
    self.assertEqual(len(course_res), 1)

    # Shorts splits dense narration into 2 fast visual beats with hook camera moves
    shorts_res = apply_social_microbeat_pacing(slides, "shorts")
    self.assertEqual(len(shorts_res), 2)
    self.assertEqual(shorts_res[0]["camera_motion"], "punch_in")
    self.assertEqual(shorts_res[0]["sfx_cues"], ["pop"])
    self.assertEqual(shorts_res[1]["camera_motion"], "snap_zoom")
    self.assertEqual(shorts_res[1]["shot_type"], "broll_fullscreen")
    self.assertEqual(shorts_res[1]["sfx_cues"], ["whoosh"])

  def test_rule_planner_shorts_sets_hook_lead_and_punch_in_camera(self):
    plan = RuleBasedPlanner().plan(
        PlanRequest(
            user_idea="Python Async Speed",
            content_mode="shorts",
            output_language="English",
            target_videos=1,
            title="Async Short",
            source_type="idea",
        )
    )
    first_slide = plan["lessons"][0]["slides"][0]
    self.assertEqual(first_slide["camera_motion"], "punch_in")
    self.assertTrue(first_slide["narration"].startswith("Why "))

  def test_bilingual_ui_i18n_keys_complete(self):
    self.assertEqual(set(UI_STRINGS["ar"].keys()), set(UI_STRINGS["en"].keys()))
    for k in UI_STRINGS["ar"]:
      self.assertTrue(t(k, "ar").strip())
      self.assertTrue(t(k, "en").strip())
    self.assertEqual(t("nonexistent_key", "en"), "nonexistent_key")


if __name__ == "__main__":
  unittest.main()
