"""Unit tests for schemas.plan normalization and validation."""

import unittest

from schemas.plan import CONTENT_MODES, normalize_and_validate_plan, normalize_lessons_list


class TestPlanSchemas(unittest.TestCase):
  def test_normalize_lessons_list_coerces_invalid_enums_and_clamps_duration(self):
    raw = [
        {
            "title": "Lesson Alpha",
            "estimated_duration_seconds": 3,
            "bgm_mood": "INVALID_MOOD",
            "slides": [
                {
                    "slide_title": "S1",
                    "bullet_points": ["a", "b", "c", "d", "e", "f"],
                    "layout": "NOT_A_LAYOUT",
                    "character": "UNKNOWN_CHAR",
                    "mood": "UNKNOWN_MOOD",
                    "camera_motion": "SPIN_360",
                }
            ],
        }
    ]
    out = normalize_lessons_list(raw, content_mode="قصة / كرتون (Cartoon Story)")
    self.assertEqual(len(out), 1)
    ep = out[0]
    self.assertEqual(ep["estimated_duration_seconds"], 15)
    self.assertEqual(ep["bgm_mood"], CONTENT_MODES["قصة / كرتون (Cartoon Story)"]["bgm_mood"])
    slide = ep["slides"][0]
    self.assertEqual(len(slide["bullet_points"]), 5)
    self.assertEqual(slide["layout"], CONTENT_MODES["قصة / كرتون (Cartoon Story)"]["default_layout"])
    self.assertEqual(slide["character"], "auto")
    self.assertEqual(slide["mood"], "explaining")
    self.assertEqual(slide["camera_motion"], "auto")

  def test_normalize_lessons_list_creates_fallback_slide_when_empty(self):
    out = normalize_lessons_list([{"title": "Empty Slides", "slides": []}])
    self.assertEqual(len(out[0]["slides"]), 1)
    self.assertEqual(out[0]["slides"][0]["slide_title"], "Empty Slides")
    self.assertEqual(out[0]["slides"][0]["bullet_points"], ["Empty Slides"])

  def test_normalize_and_validate_plan_reindexes_and_sums_durations(self):
    raw_plan = {
        "playlist_title": "Test Playlist",
        "content_mode": "كورس احترافي (Course)",
        "lessons": [
            {"lesson_number": 9, "title": "One", "estimated_duration_seconds": 40, "slides": []},
            {"lesson_number": 12, "title": "Two", "estimated_duration_seconds": 60, "slides": []},
        ],
    }
    plan = normalize_and_validate_plan(raw_plan)
    self.assertEqual(plan["total_lessons"], 2)
    self.assertEqual(plan["total_estimated_duration_seconds"], 100)
    self.assertEqual([ep["lesson_number"] for ep in plan["lessons"]], [1, 2])


if __name__ == "__main__":
  unittest.main()
