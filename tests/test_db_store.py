"""Unit tests for db.store.StudioStore SQLite persistence."""

import os
import tempfile
import unittest

from db.store import StudioStore


class TestStudioStore(unittest.TestCase):
  def setUp(self):
    self.tmp_dir = tempfile.TemporaryDirectory()
    self.db_path = os.path.join(self.tmp_dir.name, "test_studio.db")
    self.store = StudioStore(db_path=self.db_path)

  def tearDown(self):
    self.tmp_dir.cleanup()

  def test_upsert_and_get_project_preserves_extracted_text_and_language(self):
    self.store.upsert_project(
        "proj_1",
        "Course Title",
        "كورس احترافي (Course)",
        "العربية (شرح عربي كامل)",
        (1280, 720),
        extracted_text="hello world",
        plan=None,
    )
    self.store.upsert_project(
        "proj_1",
        "Course Title",
        "كورس احترافي (Course)",
        "العربية (شرح عربي كامل)",
        (1280, 720),
        extracted_text=None,
        plan={"lessons": [{"title": "L1"}]},
    )
    row = self.store.get_project("proj_1")
    self.assertIsNotNone(row)
    self.assertEqual(row["extracted_text"], "hello world")
    self.assertEqual(row["output_language"], "العربية (شرح عربي كامل)")
    self.assertEqual(row["plan"], {"lessons": [{"title": "L1"}]})

  def test_chunk_progress_save_load_clear(self):
    self.store.save_chunk("proj_2", 3, 1, [{"title": "L1"}])
    self.store.save_chunk("proj_2", 3, 3, [{"title": "L3"}])
    loaded = self.store.load_completed_chunks("proj_2", 3)
    self.assertEqual(set(loaded.keys()), {1, 3})
    self.assertEqual(loaded[1][0]["title"], "L1")

    self.store.clear_chunks("proj_2")
    self.assertEqual(self.store.load_completed_chunks("proj_2", 3), {})

  def test_asset_cache_roundtrip(self):
    self.store.record_asset("img:abc", "image", "/tmp/abc.jpg", "stem cell")
    self.assertEqual(self.store.get_asset_path("img:abc"), "/tmp/abc.jpg")
    self.assertIsNone(self.store.get_asset_path("img:missing"))


if __name__ == "__main__":
  unittest.main()
