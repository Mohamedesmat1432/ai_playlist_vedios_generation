"""Tests for AssetLibrary indexing, visual relevance scoring, deduplication, and fetcher ranking."""

import os
import tempfile
import unittest
from unittest import mock

from PIL import Image

from tests._stubs import install_optional_media_stubs

install_optional_media_stubs()

from assets.library import AssetLibrary  # noqa: E402
from assets.relevance import VisualCandidate, rank_candidates, score_candidate  # noqa: E402
from db.store import StudioStore  # noqa: E402
from visuals import image_fetcher  # noqa: E402


class TestRelevanceAndAssetLibrary(unittest.TestCase):
  def test_score_candidate_prefers_relevant_landscape_open_license_and_dedups(self):
    c_good = VisualCandidate(
        path_or_url="https://commons.wikimedia.org/cell.jpg",
        source_kind="wikimedia",
        width=1200,
        height=720,
        title="Stem Cell Biology Diagram",
        tags="stem cell biology",
        license_name="CC-BY-SA-4.0",
    )
    c_poor = VisualCandidate(
        path_or_url="https://example.com/unrelated.jpg",
        source_kind="web",
        width=300,
        height=600,
        title="Random Building Photo",
        tags="architecture",
        license_name="unknown",
    )
    s_good = score_candidate(c_good, "stem cell biology", target_aspect=(1280, 720))
    s_poor = score_candidate(c_poor, "stem cell biology", target_aspect=(1280, 720))
    self.assertGreater(s_good, s_poor)

    ranked = rank_candidates([c_poor, c_good], "stem cell biology", target_aspect=(1280, 720))
    self.assertEqual(ranked[0][1].path_or_url, c_good.path_or_url)

    # Deduplication penalty drops already-used asset below zero
    s_dup = score_candidate(c_good, "stem cell biology", used_assets={c_good.path_or_url})
    self.assertLess(s_dup, 0.0)

  def test_asset_library_matches_pdf_figure_with_caption_before_web_search(self):
    with tempfile.TemporaryDirectory() as tmp:
      fig_dir = os.path.join(tmp, "_pdf_figures")
      os.makedirs(fig_dir, exist_ok=True)
      fig_path = os.path.join(fig_dir, "fig_p1_10.jpg")
      Image.new("RGB", (800, 500), (40, 120, 200)).save(fig_path)

      store = StudioStore(db_path=os.path.join(tmp, "s.db"))
      lib = AssetLibrary(store=store, project_dir=tmp)
      lib.register_pdf_figures([{"path": fig_path, "caption_text": "Neural network architecture layers"}])

      used = set()
      with mock.patch("visuals.image_fetcher._collect_wikimedia_candidates") as mock_wiki:
        hit = image_fetcher.fetch_illustration_sync(
            "neural network architecture",
            store=store,
            target_aspect=(1280, 720),
            used_assets=used,
            asset_library=lib,
        )
        mock_wiki.assert_not_called()
      self.assertEqual(hit, os.path.abspath(fig_path))
      self.assertIn(os.path.abspath(fig_path), used)

      # Unrelated query does not falsely match the neural network PDF figure
      unrelated = lib.find_best_local_asset("ancient roman aqueduct", used_assets=set())
      self.assertIsNone(unrelated)


if __name__ == "__main__":
  unittest.main()
