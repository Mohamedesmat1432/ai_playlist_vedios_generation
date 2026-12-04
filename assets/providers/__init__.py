"""Unified Asset Providers Package."""

from assets.providers.base import LICENSE_POLICIES, AssetProvider, AssetSearchQuery, is_license_allowed
from assets.providers.hub import AssetHubService, get_default_license_policy
from assets.providers.kenney import KENNEY_CURATED_PACKS, KenneyProvider, resolve_kenney_zip_url
from assets.providers.openverse import OpenverseProvider
from assets.providers.polyhaven import PolyHavenProvider
from assets.providers.tiddybub import TiddybubProvider

__all__ = [
    "AssetHubService",
    "AssetProvider",
    "AssetSearchQuery",
    "KENNEY_CURATED_PACKS",
    "KenneyProvider",
    "LICENSE_POLICIES",
    "OpenverseProvider",
    "PolyHavenProvider",
    "TiddybubProvider",
    "get_default_license_policy",
    "is_license_allowed",
    "resolve_kenney_zip_url",
]
