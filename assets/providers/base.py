"""Shared provider contracts and CC0 / Commercial license policy filtering."""

from dataclasses import dataclass
import re
from typing import List, Protocol, Tuple

from assets.relevance import VisualCandidate

LICENSE_POLICIES = {
    "CC0 + Public Domain فقط (أمان تجاري كامل)": "cc0_only",
    "CC0 + CC-BY التجاري (مع ملف attribution.txt تلقائي)": "commercial_ok",
    "جميع التراخيص المفتوحة (تشمل غير التجارية NC)": "all",
}


def is_license_allowed(license_name: str, policy: str = "cc0_only") -> bool:
  """Check if a candidate license string satisfies the active license policy."""
  p = str(policy or "cc0_only").strip().lower()
  lic = str(license_name or "").strip().lower()
  if any(tok in lic for tok in ("copyrighted", "all rights reserved", "proprietary")):
    return False
  if p == "all":
    return True
  if not lic or lic == "unknown":
    return p != "cc0_only"
  is_cc0 = any(tok in lic for tok in ("cc0", "public domain", "pdm", "zero", "pddl"))
  if is_cc0:
    return True
  if p == "cc0_only":
    return False
  # commercial_ok: allow attribution/share-alike/code open licenses, block non-commercial (-nc)
  if re.search(r"(?:^|[^a-z])(nc|noncommercial|non-commercial)(?:$|[^a-z])", lic):
    return False
  return any(tok in lic for tok in ("by", "cc-by", "cc by", "mit", "apache", "gpl", "pexels", "pixabay"))


@dataclass(frozen=True)
class AssetSearchQuery:
  query: str
  media_kind: str = "image"  # image | video | audio | sfx | texture | hdri | model_3d | sprite | all
  license_policy: str = "cc0_only"
  target_aspect: Tuple[int, int] = (1280, 720)
  limit: int = 8


class AssetProvider(Protocol):
  name: str

  def search(self, query: AssetSearchQuery) -> List[VisualCandidate]:
    ...
