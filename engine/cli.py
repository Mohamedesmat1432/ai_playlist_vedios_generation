"""Headless CLI for automated playlist planning and video production."""

import argparse
import asyncio
import json
import os
import sys

from config import OUTPUT_BASE_DIR, get_logger
from engine.events import ProgressEvent
from schemas.plan import resolve_content_mode

_LOGGER = get_logger("engine.cli")

_LANG_MAP = {
    "ar": "العربية (شرح عربي كامل)",
    "en": "English",
    "bilingual": "ثنائي اللغة: عربي + مصطلحات إنجليزية (منهج إنجليزي بشرح عربي)",
    "auto": "تلقائي (حسب لغة الملف الأصلي)",
}


def _cli_progress(event: ProgressEvent) -> None:
  pct = f" [{int(event.progress * 100):3d}%]" if event.progress is not None else ""
  print(f"[{event.stage.upper()}]{pct} {event.message}", flush=True)


def build_arg_parser() -> argparse.ArgumentParser:
  p = argparse.ArgumentParser(
      prog="python -m engine.cli",
      description="Automated Video Production Engine CLI (supports deterministic Rule-Based or Groq AI planning)",
  )
  p.add_argument("--input", "-i", help="Path to input .pdf, .md, or .txt file")
  p.add_argument("--idea", default="", help="Topic idea or instructions")
  p.add_argument("--title", default="", help="Optional playlist title override")
  p.add_argument("--planner", choices=("rule", "groq", "ollama", "openai"), default="rule", help="Planning backend (default: rule)")
  p.add_argument("--llm-model", default="", help="Optional LLM model name override for groq/ollama/openai")
  p.add_argument("--llm-base-url", default="", help="Optional OpenAI-compatible base URL (for ollama/openai)")
  p.add_argument("--mode", default="course", help="Content mode key or label (course, educational, cartoon, cinema, tips, shorts)")
  p.add_argument("--lang", choices=tuple(_LANG_MAP.keys()), default="auto", help="Output language mode")
  p.add_argument("--videos", type=int, default=5, help="Target number of episodes")
  p.add_argument("--single-video", action="store_true", help="Combine entire PDF / requirements into 1 unified video")
  p.add_argument("--trial", action="store_true", help="Generate a 1-episode trial preview")
  p.add_argument("--ocr-lang", default="ara+eng", help="Tesseract OCR languages")
  p.add_argument("--out", "-o", default="", help="Output directory (defaults under OUTPUT_BASE_DIR)")
  p.add_argument("--plan-only", action="store_true", help="Generate playlist_plan.json only without rendering video")
  p.add_argument("--voice", default="", help="Unified voice for both Arabic and English")
  p.add_argument("--ar-voice", default="ar-SA-ZariyahNeural")
  p.add_argument("--en-voice", default="", help="Optional separate English voice (defaults to unified voice)")
  p.add_argument("--tts-rate", default="+0%")
  p.add_argument("--tts-engine", choices=("edge", "piper", "kokoro"), default="edge")
  p.add_argument("--srt", action="store_true", help="Generate SRT subtitles")
  p.add_argument("--burn-captions", action="store_true", help="Burn styled ASS captions onto MP4 (great for Shorts)")
  p.add_argument("--karaoke", action="store_true", help="Enable word-by-word karaoke caption highlighting")
  p.add_argument("--template", default="auto", help="Studio template_id from assets/repo/templates")
  p.add_argument("--theme", default="auto", help="Studio theme_id from assets/repo/themes")
  p.add_argument("--no-sfx", action="store_true", help="Disable automated transition/pop SFX mixing")
  p.add_argument("--asset-license", choices=("cc0_only", "commercial_ok", "all"), default="cc0_only", help="License filter policy for external media assets")
  p.add_argument("--import-pack", default="", help="Path to a local ZIP archive or directory to import into the Studio Asset Hub")
  p.add_argument("--import-pack-id", default="", help="Optional pack_id when using --import-pack")
  p.add_argument("--install-packs", action="store_true", help="Pre-install core Kenney & curated Tiddybub packs locally for offline use")
  p.add_argument("--doctor", action="store_true", help="Run environment, FFmpeg filter, font, and DB diagnostics and exit")
  p.add_argument("--min-duration", type=int, default=0, help="Minimum duration per video in seconds (0 = auto)")
  p.add_argument("--max-duration", type=int, default=0, help="Maximum duration per video in seconds (0 = auto)")
  p.add_argument("--no-music", action="store_true", help="Disable background music")
  p.add_argument("--no-intro-outro", action="store_true", help="Disable intro/outro slides")
  p.add_argument("--no-images", action="store_true", help="Disable web illustration fetching")
  p.add_argument("--no-characters", action="store_true", help="Disable presenter characters")
  p.add_argument("--overwrite", action="store_true", help="Overwrite existing MP4 files")
  p.add_argument("--zip", action="store_true", help="Create Full_Course_Playlist.zip after rendering")
  return p


def main(argv=None) -> int:
  args = build_arg_parser().parse_args(argv)
  if args.doctor:
    from engine.doctor import format_doctor_report, run_doctor_checks

    rep = run_doctor_checks()
    print(format_doctor_report(rep), flush=True)
    return 0 if rep.get("ok") else 1

  if args.import_pack:
    from assets.pack_manager import PackManager
    from db.store import get_store

    pid = args.import_pack_id.strip() or os.path.splitext(os.path.basename(args.import_pack.rstrip("/")))[0]
    res = PackManager(store=get_store()).import_local_zip_or_dir(args.import_pack, pack_id=pid)
    print(f"Imported pack '{res['pack_id']}' ({res['indexed_count']} assets) -> {res['path']}", flush=True)
    if not args.input and not args.idea.strip() and not args.install_packs:
      return 0

  if args.install_packs:
    from assets.pack_manager import PackManager
    from config import BUNDLED_REPO_PACKS_DIR, REPO_PACKS_DIR, ensure_writable_dir
    from db.store import get_store

    target_packs = BUNDLED_REPO_PACKS_DIR
    try:
      ensure_writable_dir(target_packs, "ai_playlist_repo_packs")
      os.makedirs(target_packs, exist_ok=True)
    except OSError:
      target_packs = REPO_PACKS_DIR
    res = PackManager(packs_dir=target_packs, store=get_store()).install_important_local_packs()
    print(f"Installed {res['count']} offline packs -> {res['packs_dir']}", flush=True)
    if not args.input and not args.idea.strip():
      return 0

  if not args.input and not args.idea.strip():
    print("Error: provide --input <file> or --idea <text>.", file=sys.stderr)
    return 2

  from ingest.document_parser import parse_markdown_or_text, parse_pdf_bytes
  from ingest.pdf_ocr import extract_pdf_figures
  from planning import PlanRequest, RuleBasedPlanner

  c_mode, mode_cfg = resolve_content_mode(args.mode)
  out_lang = _LANG_MAP[args.lang]
  doc = None
  src_text = ""
  src_type = "idea"
  title = args.title.strip() or "AI_Playlist"

  if args.input:
    if not os.path.exists(args.input):
      print(f"Error: input file not found: {args.input}", file=sys.stderr)
      return 2
    base_title = os.path.splitext(os.path.basename(args.input))[0]
    if not args.title.strip():
      title = base_title
    ext = os.path.splitext(args.input)[1].lower()
    if ext == ".pdf":
      src_type = "pdf"
      with open(args.input, "rb") as fh:
        file_bytes = fh.read()
      doc, pages_cnt, ocr_cnt = parse_pdf_bytes(
          file_bytes,
          title=title,
          status_callback=lambda m: print(f"[INGEST] {m}", flush=True),
          ocr_lang=args.ocr_lang,
          max_pages=6 if args.trial else None,
      )
      src_text = doc.raw_text
      _LOGGER.info("Parsed PDF: %d pages (%d OCR), %d sections", pages_cnt, ocr_cnt, len(doc.sections))
    else:
      src_type = "markdown" if ext == ".md" else "text"
      with open(args.input, "r", encoding="utf-8") as fh:
        src_text = fh.read()
      doc = parse_markdown_or_text(src_text, title=title, source_type=src_type)
  elif args.idea.strip() and not args.title.strip():
    title = args.idea.strip()[:40]

  out_dir = args.out.strip() or os.path.join(OUTPUT_BASE_DIR, title.replace(" ", "_"))
  os.makedirs(out_dir, exist_ok=True)
  if args.input and args.input.lower().endswith(".pdf") and not args.plan_only:
    extract_pdf_figures(file_bytes, os.path.join(out_dir, "_pdf_figures"), max_pages=6 if args.trial else None)

  req = PlanRequest(
      source_text=src_text,
      document=doc,
      user_idea=args.idea,
      content_mode=c_mode,
      output_language=out_lang,
      target_videos=1 if args.single_video else args.videos,
      trial_mode=args.trial,
      title=title,
      tts_rate=args.tts_rate,
      source_type=src_type,
      min_duration_sec=args.min_duration if args.min_duration > 0 else None,
      max_duration_sec=args.max_duration if args.max_duration > 0 else None,
      single_video=bool(args.single_video),
  )

  if args.planner in ("groq", "ollama", "openai"):
    from llm.director import create_director_planner

    key_override = os.environ.get("GROQ_API_KEY", "").strip() if args.planner == "openai" and not os.environ.get("OPENAI_API_KEY", "").strip() else ""
    try:
      planner = create_director_planner(
          provider=args.planner,
          api_key=key_override,
          model_name=args.llm_model,
          base_url=args.llm_base_url,
      )
    except ValueError as err:
      print(f"Error: {err}", file=sys.stderr)
      return 2
  else:
    planner = RuleBasedPlanner()

  plan = planner.plan(req, on_progress=_cli_progress)
  plan_path = os.path.join(out_dir, "playlist_plan.json")
  with open(plan_path, "w", encoding="utf-8") as pf:
    json.dump(plan, pf, ensure_ascii=False, indent=4)
  print(f"Saved plan ({plan['total_lessons']} episodes) -> {plan_path}", flush=True)

  if args.plan_only:
    return 0

  from video.master import create_zip_archive
  from video.pipeline import render_playlist_turbo

  canvas_size = mode_cfg["default_aspect"]
  cli_ar_voice = args.voice.strip() or args.ar_voice
  cli_en_voice = args.voice.strip() or args.en_voice.strip() or cli_ar_voice
  cli_dual_voice = cli_ar_voice != cli_en_voice
  asyncio.run(
      render_playlist_turbo(
          plan,
          out_dir,
          cli_ar_voice,
          cli_en_voice,
          add_music=not args.no_music,
          use_intro_outro=not args.no_intro_outro,
          tts_rate=args.tts_rate,
          overwrite_videos=args.overwrite,
          generate_srt=args.srt,
          fetch_images=not args.no_images,
          canvas_size=canvas_size,
          content_mode=c_mode,
          enable_characters=not args.no_characters,
          dual_voice=cli_dual_voice,
          tts_engine=args.tts_engine,
          output_language=out_lang,
          on_progress=_cli_progress,
          burn_captions=args.burn_captions,
          template_id=args.template,
          theme_id=args.theme,
          enable_sfx=not args.no_sfx,
          karaoke_captions=True if args.karaoke else None,
          min_duration_sec=args.min_duration if args.min_duration > 0 else None,
          max_duration_sec=args.max_duration if args.max_duration > 0 else None,
          license_policy=args.asset_license,
      )
  )
  if args.zip:
    zip_path = create_zip_archive(out_dir, include_srt=args.srt)
    print(f"Created archive -> {zip_path}", flush=True)
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
