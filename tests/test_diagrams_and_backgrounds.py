"""Tests for themed SVG/Pillow backgrounds, deterministic diagrams, and slide layout fitting."""

import os
import tempfile
import unittest

from PIL import Image

from tests._stubs import install_optional_media_stubs

install_optional_media_stubs()

from planning import PlanRequest, RuleBasedPlanner  # noqa: E402
from schemas.plan import normalize_and_validate_plan  # noqa: E402
from visuals.backgrounds import render_themed_background, resolve_background_theme  # noqa: E402
from visuals.diagrams import render_diagram_image  # noqa: E402
from visuals.layouts import SLIDE_PALETTES, draw_content_slide  # noqa: E402


class TestDiagramsAndBackgrounds(unittest.TestCase):
  def test_resolve_and_render_themed_background(self):
    self.assertEqual(resolve_background_theme("course", "stem cell dna lab"), "lab")
    self.assertEqual(resolve_background_theme("cartoon", "kids adventure"), "storybook")
    self.assertEqual(resolve_background_theme("cinema", "historical city"), "cinema_night")

    pal = SLIDE_PALETTES[0]
    im = render_themed_background(640, 360, pal["bg_top"], pal["bg_bot"], pal["accent"], theme_name="lab")
    self.assertEqual(im.size, (640, 360))
    self.assertEqual(im.mode, "RGB")

  def test_render_all_four_diagram_types_and_compose_onto_slide(self):
    pal = SLIDE_PALETTES[1]
    specs = [
        {
            "diagram_type": "flowchart",
            "title": "Build Pipeline",
            "items": [{"label": "Ingest"}, {"label": "Plan"}, {"label": "Render"}],
        },
        {
            "diagram_type": "timeline",
            "title": "Roadmap",
            "items": [{"label": "Phase 1: MVP"}, {"label": "Phase 2: Jobs"}],
        },
        {
            "diagram_type": "bar_chart",
            "title": "Speedup Metrics",
            "items": [{"label": "CPU", "value": 45}, {"label": "Pipe", "value": 92}],
        },
        {
            "diagram_type": "code_block",
            "title": "Example",
            "language": "python",
            "code": "def hello(name):\n    return f'Hi {name}'",
        },
    ]
    for spec in specs:
      im = render_diagram_image(spec, 396, 320, pal, rtl=False)
      self.assertEqual(im.size, (396, 320))
      self.assertEqual(im.mode, "RGBA")

    # Compose slide with diagram & dynamic font auto-fitting on long bullets
    with tempfile.TemporaryDirectory() as tmp:
      out_bmp = os.path.join(tmp, "diag_slide.bmp")
      long_bullets = [f"Point {i}: " + ("detailed educational explanation " * 4) for i in range(1, 5)]
      draw_content_slide(
          "Demo Lesson",
          "Flowchart Overview",
          long_bullets,
          None,
          out_bmp,
          1,
          2,
          canvas_size=(1280, 720),
          layout="steps",
          character="none",
          diagram=specs[0],
          background_theme="lab",
      )
      self.assertTrue(os.path.exists(out_bmp))
      with Image.open(out_bmp) as rendered:
        self.assertEqual(rendered.size, (1280, 720))

  def test_rule_planner_populates_diagram_for_steps_and_schema_validates(self):
    md = (
        "# Steps Course\n"
        "## How to Deploy\n"
        "1. Build the container image.\n"
        "2. Run automated unit tests.\n"
        "3. Start the worker process.\n"
    )
    plan = RuleBasedPlanner().plan(
        PlanRequest(source_text=md, content_mode="tips", output_language="English")
    )
    slide = plan["lessons"][0]["slides"][0]
    self.assertEqual(slide["layout"], "steps")
    self.assertIsNotNone(slide["diagram"])
    self.assertEqual(slide["diagram"]["diagram_type"], "flowchart")

    revalidated = normalize_and_validate_plan(plan)
    self.assertEqual(revalidated["lessons"][0]["slides"][0]["diagram"]["diagram_type"], "flowchart")


if __name__ == "__main__":
  unittest.main()
