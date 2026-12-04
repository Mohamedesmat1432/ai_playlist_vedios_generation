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

  def test_relevance_penalizes_watermarks_and_fetcher_combines_ddg_and_wiki(self):
    c_watermark = VisualCandidate(
        path_or_url="https://www.shutterstock.com/preview-heart.jpg",
        source_kind="web",
        width=1200,
        height=800,
        title="Human Heart Anatomy Medical",
        tags="human heart anatomy",
    )
    c_clean = VisualCandidate(
        path_or_url="https://images.example.org/heart-real.jpg",
        source_kind="web",
        width=1200,
        height=800,
        title="Human Heart Anatomy Medical",
        tags="human heart anatomy",
    )
    self.assertGreater(
        score_candidate(c_clean, "human heart anatomy"),
        score_candidate(c_watermark, "human heart anatomy"),
    )

    with tempfile.TemporaryDirectory() as tmp:
      out_jpg = os.path.join(tmp, "picked.jpg")
      with mock.patch(
          "visuals.image_fetcher._collect_wikimedia_candidates",
          return_value=[
              VisualCandidate(
                  path_or_url="https://commons.wikimedia.org/unrelated_chart.jpg",
                  source_kind="wikimedia",
                  width=800,
                  height=600,
                  title="Random Old Map",
                  tags="map",
              )
          ],
      ), mock.patch(
          "visuals.image_fetcher._collect_ddgs_candidates",
          return_value=[c_clean],
      ), mock.patch(
          "visuals.image_fetcher.AssetHubService.search",
          return_value=[],
      ), mock.patch(
          "visuals.image_fetcher.download_candidate_image",
          return_value=True,
      ) as mock_dl:
        picked = image_fetcher.fetch_illustration_sync(
            "human heart anatomy", save_path=out_jpg, used_assets=set()
        )
        self.assertEqual(picked, out_jpg)
        mock_dl.assert_called_once()
        self.assertEqual(mock_dl.call_args[0][0], c_clean.path_or_url)


if __name__ == "__main__":
  unittest.main()
