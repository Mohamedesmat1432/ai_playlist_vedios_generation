"""Unit & integration tests for Unified Studio Asset Hub (Kenney, Tiddybub, Poly Haven, Openverse, Wikimedia, ZIP importer, License Policies)."""

import io
import json
import os
import tempfile
import unittest
from unittest.mock import MagicMock, patch
import wave
import zipfile

from PIL import Image

from tests._stubs import install_optional_media_stubs

install_optional_media_stubs()

from api.server import StudioService
from assets.library import AssetLibrary
from assets.pack_manager import PackManager, _safe_extract_zip
from assets.providers.base import AssetSearchQuery, is_license_allowed
from assets.providers.hub import AssetHubService
from assets.providers.kenney import KenneyProvider, resolve_kenney_zip_url
from assets.providers.openverse import OpenverseProvider
from assets.providers.polyhaven import PolyHavenProvider
from assets.providers.tiddybub import TiddybubProvider
from assets.repo import StudioRepository
from db.store import StudioStore
from engine.cli import build_arg_parser
from visuals.media_providers import collect_wikimedia_audio_candidates


def _make_png_bytes(color=(40, 120, 220)) -> bytes:
  buf = io.BytesIO()
  Image.new("RGBA", (64, 64), color + (255,)).save(buf, format="PNG")
  return buf.getvalue()


def _make_wav_bytes() -> bytes:
  buf = io.BytesIO()
  with wave.open(buf, "wb") as wf:
    wf.setnchannels(1)
    wf.setsampwidth(2)
    wf.setframerate(16000)
    wf.writeframes(b"\x00\x00" * 1600)
  return buf.getvalue()


class _FakeResponse:

  def __init__(self, status_code=200, json_data=None, text="", content=b""):
    self.status_code = status_code
    self._json = json_data
    self.text = text
    self._content = content
    self.content = content

  def json(self):
    return self._json

  def raise_for_status(self):
    if self.status_code >= 400:
      raise RuntimeError(f"HTTP {self.status_code}")

  def iter_content(self, chunk_size=65536):
    for i in range(0, len(self._content), chunk_size):
      yield self._content[i : i + chunk_size]

  def __enter__(self):
    return self

  def __exit__(self, exc_type, exc, tb):
    return False


class AssetHubTests(unittest.TestCase):

  def test_license_policy_filtering(self):
    self.assertTrue(is_license_allowed("CC0 1.0", "cc0_only"))
    self.assertTrue(is_license_allowed("PDM", "cc0_only"))
    self.assertTrue(is_license_allowed("Public Domain (NASA)", "cc0_only"))
    self.assertFalse(is_license_allowed("CC-BY 4.0", "cc0_only"))
    self.assertFalse(is_license_allowed("CC-BY-NC 4.0", "cc0_only"))

    self.assertTrue(is_license_allowed("CC-BY 4.0", "commercial_ok"))
    self.assertTrue(is_license_allowed("CC-BY-SA 4.0", "commercial_ok"))
    self.assertFalse(is_license_allowed("CC-BY-NC 4.0", "commercial_ok"))
    self.assertFalse(is_license_allowed("All Rights Reserved", "commercial_ok"))

    self.assertTrue(is_license_allowed("CC-BY-NC 4.0", "all"))
    self.assertFalse(is_license_allowed("Copyrighted", "all"))

  def test_openverse_images_and_audio_respect_license_policy(self):
    mock_payload = {
        "results": [
            {
                "title": "Public Domain Atom",
                "url": "https://cdn.example.org/atom.png",
                "license": "cc0",
                "license_version": "1.0",
                "creator": "Alice",
                "foreign_landing_url": "https://openverse.org/1",
                "width": 1200,
                "height": 800,
                "tags": [{"name": "science"}],
            },
            {
                "title": "Attributed Circuit",
                "url": "https://cdn.example.org/circuit.png",
                "license": "by",
                "license_version": "4.0",
                "creator": "Bob",
                "foreign_landing_url": "https://openverse.org/2",
                "width": 1000,
                "height": 700,
                "tags": [{"name": "circuit"}],
            },
            {
                "title": "NonCommercial Photo",
                "url": "https://cdn.example.org/nc.png",
                "license": "by-nc",
                "license_version": "4.0",
                "creator": "Carol",
            },
        ]
    }
    prov = OpenverseProvider()
    with patch("assets.providers.openverse.requests.get", return_value=_FakeResponse(200, json_data=mock_payload)):
      cc0_hits = prov.search(AssetSearchQuery(query="science", media_kind="image", license_policy="cc0_only"))
      self.assertEqual(len(cc0_hits), 1)
      self.assertEqual(cc0_hits[0].license_name, "CC0")

      comm_hits = prov.search(AssetSearchQuery(query="science", media_kind="audio", license_policy="commercial_ok"))
      self.assertEqual(len(comm_hits), 2)
      self.assertEqual(comm_hits[1].source_kind, "openverse_audio")
      self.assertEqual(comm_hits[1].author, "Bob")

  def test_polyhaven_index_cache_and_files_resolution(self):
    assets_idx = {
        "wooden_studio": {"name": "Wooden Studio", "type": 1, "categories": ["wood"], "tags": ["backdrop"]},
        "studio_hdri": {"name": "Studio Lighting", "type": 0, "categories": ["indoor"], "tags": ["hdri"]},
    }
    files_payload = {
        "Diffuse": {"1k": {"jpg": {"url": "https://dl.polyhaven.org/wooden_1k.jpg"}}},
    }
    with tempfile.TemporaryDirectory() as tmpdir:
      prov = PolyHavenProvider(cache_dir=tmpdir)
      with patch("assets.providers.polyhaven.requests.get") as mget:
        mget.return_value = _FakeResponse(200, json_data=assets_idx)
        hits = prov.search(AssetSearchQuery(query="wooden studio", media_kind="image"))
        self.assertGreaterEqual(len(hits), 1)
        self.assertEqual(hits[0].title, "Wooden Studio")
        self.assertEqual(hits[0].source_kind, "polyhaven")
        self.assertTrue(os.path.isfile(prov.index_path))

      # Second call uses 24h local cache without hitting network
      hits_cached = prov.search(AssetSearchQuery(query="hdri", media_kind="hdri"))
      self.assertEqual(len(hits_cached), 1)
      self.assertEqual(hits_cached[0].media_kind, "hdri")

      with patch("assets.providers.polyhaven.requests.get", return_value=_FakeResponse(200, json_data=files_payload)):
        dl_url = prov.resolve_download_url("wooden_studio", media_kind="texture")
        self.assertEqual(dl_url, "https://dl.polyhaven.org/wooden_1k.jpg")

  def test_tiddybub_tree_and_zip_extraction_with_zip_slip_guard(self):
    tree_payload = {
        "tree": [
            {"path": "characters/hero_knight.png", "type": "blob"},
            {"path": "sprites/star.png", "type": "blob"},
            {"path": "README.md", "type": "blob"},
        ]
    }
    with tempfile.TemporaryDirectory() as tmpdir:
      db_p = os.path.join(tmpdir, "studio.db")
      packs_dir = os.path.join(tmpdir, "packs")
      store = StudioStore(db_path=db_p)

      # 1. Verify GitHub tree indexing
      tprov = TiddybubProvider(cache_dir=packs_dir)
      with patch("assets.providers.tiddybub.requests.get", return_value=_FakeResponse(200, json_data=tree_payload)):
        hits = tprov.search(AssetSearchQuery(query="hero knight", media_kind="sprite"))
        self.assertEqual(len(hits), 1)
        self.assertTrue(hits[0].path_or_url.endswith("characters/hero_knight.png"))
        self.assertEqual(hits[0].license_name, "CC0 1.0")

      # 2. Verify ZIP download + strip_top_dir + include_prefixes + DB catalog indexing
      zbuf = io.BytesIO()
      png_b = _make_png_bytes()
      with zipfile.ZipFile(zbuf, "w") as zf:
        zf.writestr("2d-assets-main/characters/knight_walk.png", png_b)
        zf.writestr("2d-assets-main/docs/ignore.png", png_b)
      pm = PackManager(packs_dir=packs_dir, store=store)
      with patch("assets.pack_manager.requests.get", return_value=_FakeResponse(200, content=zbuf.getvalue())):
        extracted_dir = pm.install_pack("tiddybub_2d_characters")
      self.assertTrue(os.path.isfile(os.path.join(extracted_dir, "characters", "knight_walk.png")))
      self.assertFalse(os.path.exists(os.path.join(extracted_dir, "docs", "ignore.png")))
      cat_rows = store.search_catalog(query="knight", provider="tiddybub")
      self.assertEqual(len(cat_rows), 1)

      # 3. Verify Zip-Slip rejection
      bad_zip = os.path.join(tmpdir, "evil.zip")
      with zipfile.ZipFile(bad_zip, "w") as zf:
        zf.writestr("../../outside.txt", b"pwned")
      with self.assertRaises(ValueError):
        _safe_extract_zip(bad_zip, os.path.join(tmpdir, "safe_out"))

  def test_kenney_page_resolution_and_local_sfx_import(self):
    html = '<a href="https://kenney.nl/media/pages/assets/interface-sounds/999/interface-sounds.zip">Download</a>'
    with patch("assets.providers.kenney.requests.get", return_value=_FakeResponse(200, text=html)):
      resolved = resolve_kenney_zip_url("https://kenney.nl/assets/interface-sounds")
      self.assertEqual(resolved, "https://kenney.nl/media/pages/assets/interface-sounds/999/interface-sounds.zip")

    with tempfile.TemporaryDirectory() as tmpdir:
      packs_dir = os.path.join(tmpdir, "packs")
      store = StudioStore(db_path=os.path.join(tmpdir, "studio.db"))
      pm = PackManager(packs_dir=packs_dir, store=store)

      zpath = os.path.join(tmpdir, "kenney_interface.zip")
      with zipfile.ZipFile(zpath, "w") as zf:
        zf.writestr("Audio/click_001.wav", _make_wav_bytes())
        zf.writestr("PNG/button_blue.png", _make_png_bytes())

      info = pm.import_local_zip_or_dir(
          zpath, pack_id="kenney_interface_sounds", kind="audio", license_name="CC0 1.0", provider="kenney"
      )
      self.assertEqual(info["indexed_count"], 2)

      repo = StudioRepository(repo_dir=os.path.join(tmpdir, "isolated_repo"), packs_dir=packs_dir)
      sfx_path = repo.resolve_sfx_path("click")
      self.assertTrue(sfx_path.endswith("click_001.wav"))

      kprov = KenneyProvider(cache_dir=packs_dir)
      sfx_hits = kprov.search(AssetSearchQuery(query="click", media_kind="audio"))
      self.assertEqual(len(sfx_hits), 1)
      self.assertTrue(sfx_hits[0].is_local)

  def test_catalog_attribution_and_wikimedia_audio_filter(self):
    with tempfile.TemporaryDirectory() as tmpdir:
      store = StudioStore(db_path=os.path.join(tmpdir, "studio.db"))
      p_cc0 = os.path.join(tmpdir, "sprite.png")
      p_ccby = os.path.join(tmpdir, "photo.jpg")
      with open(p_cc0, "wb") as fh:
        fh.write(b"png")
      with open(p_ccby, "wb") as fh:
        fh.write(b"jpg")

      store.upsert_catalog_item(
          asset_id="k1", source_provider="kenney", media_kind="image", category="ui",
          title="UI Button", local_path=p_cc0, license_name="CC0 1.0", author="Kenney",
      )
      store.upsert_catalog_item(
          asset_id="o1", source_provider="openverse", media_kind="image", category="space",
          title="Galaxy Nebulae", local_path=p_ccby, license_name="CC-BY 4.0",
          author="Jane Doe", source_url="https://openverse.org/galaxy",
      )

      cc0_rows = store.search_catalog(cc0_only=True)
      self.assertEqual(len(cc0_rows), 1)
      self.assertEqual(cc0_rows[0]["asset_id"], "k1")

      attr_txt = store.build_attributions_text([p_cc0, p_ccby])
      self.assertIn("Galaxy Nebulae", attr_txt)
      self.assertIn("Jane Doe", attr_txt)
      self.assertNotIn("UI Button", attr_txt)

    wiki_audio_json = {
        "query": {
            "pages": {
                "1": {
                    "title": "File:Chime_CC0.ogg",
                    "imageinfo": [{
                        "url": "https://upload.wikimedia.org/chime.ogg",
                        "mime": "audio/ogg",
                        "size": 12000,
                        "extmetadata": {"LicenseShortName": {"value": "CC0"}, "Artist": {"value": "WikiUser"}},
                    }],
                },
                "2": {
                    "title": "File:Music_NC.ogg",
                    "imageinfo": [{
                        "url": "https://upload.wikimedia.org/nc.ogg",
                        "mime": "audio/ogg",
                        "size": 12000,
                        "extmetadata": {"LicenseShortName": {"value": "CC-BY-NC 4.0"}, "Artist": {"value": "NCArtist"}},
                    }],
                },
            }
        }
    }
    with patch("visuals.media_providers.requests.get", return_value=_FakeResponse(200, json_data=wiki_audio_json)):
      aud_hits = collect_wikimedia_audio_candidates("chime", license_policy="cc0_only")
      self.assertEqual(len(aud_hits), 1)
      self.assertEqual(aud_hits[0].source_kind, "wikimedia_audio")

  def test_api_service_and_cli_hub_wiring(self):
    parser = build_arg_parser()
    args = parser.parse_args(["--idea", "Test", "--asset-license", "commercial_ok"])
    self.assertEqual(args.asset_license, "commercial_ok")

    with tempfile.TemporaryDirectory() as tmpdir:
      svc = StudioService(db_path=os.path.join(tmpdir, "api.db"))
      pack_dir = os.path.join(tmpdir, "src_pack")
      os.makedirs(pack_dir, exist_ok=True)
      with open(os.path.join(pack_dir, "hero_avatar.png"), "wb") as fh:
        fh.write(_make_png_bytes())

      with patch("assets.library.REPO_PACKS_DIR", os.path.join(tmpdir, "packs")):
        pm = PackManager(packs_dir=os.path.join(tmpdir, "packs"), store=svc.store)
        imp = pm.import_local_zip_or_dir(pack_dir, pack_id="custom_heroes", kind="custom", license_name="CC0 1.0")
        self.assertEqual(imp["indexed_count"], 1)

      hits = svc.search_assets("hero", provider="local", media_kind="image", license_policy="cc0_only")
      self.assertEqual(len(hits), 1)
      self.assertEqual(hits[0]["license_name"], "CC0 1.0")

  def test_kenney_offline_fallback_and_github_mirror_with_svg_indexing(self):
    with tempfile.TemporaryDirectory() as tmpdir:
      packs_dir = os.path.join(tmpdir, "packs")
      store = StudioStore(db_path=os.path.join(tmpdir, "studio.db"))
      pm = PackManager(packs_dir=packs_dir, store=store)

      # 1. When kenney.nl returns JS popup HTML (no static .zip), offline_fallback installs SFX cleanly
      with patch("assets.providers.kenney.requests.get", return_value=_FakeResponse(200, text="<html><body>JS download only</body></html>")):
        sfx_dir = pm.install_pack("kenney_interface_sounds")
      self.assertTrue(os.path.isdir(sfx_dir))
      sfx_rows = store.search_catalog(media_kind="audio", provider="kenney")
      self.assertGreaterEqual(len(sfx_rows), 3)

      # 2. github_subpath mirror installs PNG + SVG assets cleanly when kenney.nl has no static .zip
      contents_resp = _FakeResponse(
          200,
          json_data=[
              {"type": "file", "name": "button_blue.png", "path": "ui/ui-pack/button_blue.png", "download_url": "https://raw.example/button_blue.png"},
              {"type": "file", "name": "icon_gear.svg", "path": "ui/ui-pack/icon_gear.svg", "download_url": "https://raw.example/icon_gear.svg"},
          ],
      )
      big_png = io.BytesIO()
      Image.new("RGBA", (256, 256), (10, 80, 180, 255)).save(big_png, format="PNG")
      tiny_png = _make_png_bytes()  # 64x64

      def _fake_get(url, **kwargs):
        if "kenney.nl" in url:
          return _FakeResponse(200, text="<html>No zip href</html>")
        if "api.github.com/repos" in url and url.endswith("ui/ui-pack?ref=main"):
          return contents_resp
        if "raw.example/icon_gear.svg" in url:
          return _FakeResponse(200, content=b"<svg xmlns='http://www.w3.org/2000/svg' width='64' height='64'></svg>")
        if "raw.example/button_blue.png" in url:
          return _FakeResponse(200, content=big_png.getvalue())
        return _FakeResponse(404)

      with patch("assets.providers.kenney.requests.get", side_effect=_fake_get), patch("assets.pack_manager.requests.get", side_effect=_fake_get):
        ui_dir = pm.install_pack("kenney_ui_pack")
      self.assertTrue(os.path.isfile(os.path.join(ui_dir, "icon_gear.svg")))
      self.assertTrue(os.path.isfile(os.path.join(ui_dir, "button_blue.png")))

      # SVG and real 256x256 PNG are indexed into asset_catalog and KenneyProvider reads real size
      kprov = KenneyProvider(cache_dir=packs_dir)
      k_hits = kprov.search(AssetSearchQuery(query="button blue", media_kind="image"))
      self.assertEqual(len(k_hits), 1)
      self.assertEqual((k_hits[0].width, k_hits[0].height), (256, 256))

      # AssetLibrary skips tiny <128px icons & spritesheets for main slide visuals while keeping 256x256
      tdir = os.path.join(packs_dir, "tiddybub", "demo")
      os.makedirs(tdir, exist_ok=True)
      with open(os.path.join(tdir, "tiny_tile.png"), "wb") as fh:
        fh.write(tiny_png)
      with open(os.path.join(tdir, "hero_spritesheet.png"), "wb") as fh:
        fh.write(big_png.getvalue())
      with patch("assets.library.REPO_PACKS_DIR", packs_dir):
        lib_cands = AssetLibrary(assets_dir=os.path.join(tmpdir, "app_assets"), store=None).list_local_candidates()
      paths = [c.path_or_url for c in lib_cands]
      self.assertTrue(any(p.endswith("button_blue.png") for p in paths))
      self.assertFalse(any(p.endswith("tiny_tile.png") for p in paths))
      self.assertFalse(any(p.endswith("hero_spritesheet.png") for p in paths))

  def test_tiddybub_truncated_tree_merges_catalog_and_filters_sheets(self):
    tree_payload = {
        "truncated": True,
        "tree": [
            {"path": "characters/hero_spritesheet.png", "type": "blob"},
            {"path": "characters/solo_wizard.png", "type": "blob"},
        ],
    }
    catalog_payload = {
        "assets": [
            {
                "id": "ui-pack",
                "title": "UI Pack",
                "genre": "ui",
                "tags": ["button", "panel", "interface"],
                "license": "CC0-1.0",
                "credit": "Kenney",
                "path": "ui/ui-pack",
            }
        ]
    }

    def _fake_tiddybub_get(url, **kwargs):
      if "git/trees" in url:
        return _FakeResponse(200, json_data=tree_payload)
      if "catalog.json" in url:
        return _FakeResponse(200, json_data=catalog_payload)
      return _FakeResponse(404)

    with tempfile.TemporaryDirectory() as tmpdir:
      tprov = TiddybubProvider(cache_dir=tmpdir)
      with patch("assets.providers.tiddybub.requests.get", side_effect=_fake_tiddybub_get):
        wizard_hits = tprov.search(AssetSearchQuery(query="wizard", media_kind="image"))
        self.assertEqual([h.title for h in wizard_hits], ["solo wizard"])
        ui_hits = tprov.search(AssetSearchQuery(query="ui button", media_kind="image"))
        self.assertEqual(len(ui_hits), 1)
        self.assertTrue(ui_hits[0].path_or_url.endswith("ui/ui-pack/Preview.png"))

  def test_install_important_local_packs_and_cli_flag(self):
    parser = build_arg_parser()
    args = parser.parse_args(["--install-packs"])
    self.assertTrue(args.install_packs)

    with tempfile.TemporaryDirectory() as tmpdir:
      packs_dir = os.path.join(tmpdir, "local_packs")
      store = StudioStore(db_path=os.path.join(tmpdir, "packs.db"))
      pm = PackManager(repo_dir=os.path.join(tmpdir, "repo"), packs_dir=packs_dir, store=store)
      # Point manifest loading to actual project manifest while generating/installing into temp dir
      real_manifest = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "assets", "repo", "manifest.json")
      os.makedirs(pm.repo_dir, exist_ok=True)
      with open(real_manifest, "r", encoding="utf-8") as src, open(os.path.join(pm.repo_dir, "manifest.json"), "w", encoding="utf-8") as dst:
        dst.write(src.read())

      # Fully offline fallback guarantees all important packs seed locally without internet
      with patch("assets.providers.kenney.requests.get", return_value=_FakeResponse(503)), \
           patch("assets.providers.tiddybub.requests.get", return_value=_FakeResponse(503)), \
           patch("assets.pack_manager.requests.get", return_value=_FakeResponse(503)):
        summary = pm.install_important_local_packs(timeout=1.0)

      self.assertGreaterEqual(summary["count"], 10)
      self.assertTrue(os.path.isdir(os.path.join(packs_dir, "kenney", "kenney_interface_sounds")))
      self.assertTrue(os.path.isdir(os.path.join(packs_dir, "tiddybub", "tiddybub_animal_pack")))
      self.assertGreater(len(store.search_catalog(provider="kenney")), 0)
      self.assertGreater(len(store.search_catalog(provider="tiddybub")), 0)


if __name__ == "__main__":
  unittest.main()
