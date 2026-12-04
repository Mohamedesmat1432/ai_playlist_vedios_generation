"""Structure-aware episode and scene segmentation (zero AI required)."""

import math
import re
from typing import List

from ingest.document_parser import DocumentSection, ParsedDocument


def _split_single_section_into_scenes(sec: DocumentSection, target_scenes: int = 3) -> List[DocumentSection]:
  """Break a single large section into multiple scene units by paragraphs or sentences."""
  paras = [p.strip() for p in re.split(r"\n\s*\n", sec.content) if p.strip()]
  if len(paras) < target_scenes:
    paras = [s.strip() for s in re.split(r"(?<=[.!?؟])\s+", sec.content) if s.strip()]
  if len(paras) <= 1:
    return [sec]

  step = max(1, math.ceil(len(paras) / target_scenes))
  out: List[DocumentSection] = []
  for idx in range(0, len(paras), step):
    grp = paras[idx : idx + step]
    part_num = (idx // step) + 1
    out.append(
        DocumentSection(
            title=sec.title if part_num == 1 else f"{sec.title} ({part_num})",
            level=sec.level,
            content="\n\n".join(grp),
            page_start=sec.page_start,
            page_end=sec.page_end,
            bullets=sec.bullets if part_num == 1 else [],
            pro_tip=sec.pro_tip if part_num == 1 else "",
            visual_query=sec.visual_query,
            episode_group=sec.episode_group,
        )
    )
  return out


def segment_document(
    doc: ParsedDocument,
    target_episodes: int = 5,
    trial_mode: bool = False,
    min_slides_per_ep: int = 3,
    max_slides_per_ep: int = 5,
    single_video: bool = False,
    max_single_slides: int = 24,
) -> List[List[DocumentSection]]:
  """Group ParsedDocument sections into ordered episodes (or 1 unified episode when single_video=True)."""
  sections = [s for s in doc.sections if (s.content.strip() or s.bullets)]
  if not sections:
    return []

  if trial_mode:
    sample = sections[:4]
    if len(sample) == 1:
      sample = _split_single_section_into_scenes(sample[0], target_scenes=3)
    return [sample[:4]]

  if single_video:
    if len(sections) == 1:
      sections = _split_single_section_into_scenes(sections[0], target_scenes=max(min_slides_per_ep, 3))
    return [sections[: max(1, int(max_single_slides))]]

  if doc.has_explicit_episodes:
    grouped: List[List[DocumentSection]] = []
    buckets: dict[int, List[DocumentSection]] = {}
    order: List[int] = []
    for idx, sec in enumerate(sections):
      key = sec.episode_group if sec.episode_group is not None else (10000 + idx)
      if key not in buckets:
        buckets[key] = []
        order.append(key)
      buckets[key].append(sec)
    for k in order:
      grp = buckets[k]
      for i in range(0, len(grp), max_slides_per_ep):
        grouped.append(grp[i : i + max_slides_per_ep])
    return grouped

  # Expand if too few sections exist for a multi-slide episode
  if len(sections) == 1:
    sections = _split_single_section_into_scenes(sections[0], target_scenes=max(min_slides_per_ep, 3))

  ideal_per_ep = 4
  if target_episodes and target_episodes > 0:
    # Respect target_episodes as guidance while ensuring no episode exceeds max_slides_per_ep
    min_needed = math.ceil(len(sections) / max_slides_per_ep)
    est_eps = max(min_needed, min(target_episodes, max(1, math.ceil(len(sections) / min_slides_per_ep))))
  else:
    est_eps = max(1, math.ceil(len(sections) / ideal_per_ep))

  episodes: List[List[DocumentSection]] = []
  base_sz, rem = divmod(len(sections), est_eps)
  cursor = 0
  for ep_i in range(est_eps):
    sz = base_sz + (1 if ep_i < rem else 0)
    if sz <= 0:
      continue
    chunk = sections[cursor : cursor + sz]
    cursor += sz
    for i in range(0, len(chunk), max_slides_per_ep):
      episodes.append(chunk[i : i + max_slides_per_ep])
  return episodes
