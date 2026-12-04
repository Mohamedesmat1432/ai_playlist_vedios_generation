"""Standalone SQLite job worker executing render_playlist and full_pipeline jobs."""

import argparse
import asyncio
import json
import os
import signal
import socket
import threading
import time
from typing import Any, Dict

from config import DB_PATH, get_logger
from db.store import StudioStore
from engine.cache import prune_disk_caches
from engine.events import ProgressEvent
from engine.jobs import JobCancelledError
from ingest.document_parser import parse_markdown_or_text, parse_pdf_bytes
from ingest.pdf_ocr import extract_pdf_figures
from planning import PlanRequest, RuleBasedPlanner
from video.master import create_zip_archive
from video.pipeline import render_playlist_turbo

_LOGGER = get_logger("engine.worker")


def _run_planning_stage(store: StudioStore, job_id: str, project_key: str, popts: Dict[str, Any], ropts: Dict[str, Any]) -> Dict[str, Any]:
  """Run PDF/text extraction + planning inside worker process (0% -> 25% progress)."""
  project_dir = ropts["project_dir"]
  os.makedirs(project_dir, exist_ok=True)
  plan_path = os.path.join(project_dir, "playlist_plan.json")
  extracted_txt_path = os.path.join(project_dir, "extracted_text.txt")

  raw_text = popts.get("cached_text") or ""
  pdf_path = popts.get("pdf_path")
  title = popts.get("title") or "AI_Playlist"
  ocr_lang = popts.get("ocr_lang") or "ara+eng"
  content_mode = ropts.get("content_mode", "كورس احترافي (Course)")
  output_language = ropts.get("output_language", "العربية (شرح عربي كامل)")
  canvas_size = tuple(ropts.get("canvas_size", (1280, 720)))
  doc_obj = None

  if pdf_path and os.path.exists(pdf_path):
    with open(pdf_path, "rb") as pf:
      file_bytes = pf.read()
    if not raw_text:
      store.update_job_progress(
          job_id,
          0.04,
          "⚡ جاري استخراج النص والقراءة الضوئية (OCR) من PDF...",
          details={"phase": "ingest_ocr", "stage": "ingest"},
      )
      doc_obj, pages_cnt, ocr_cnt = parse_pdf_bytes(
          file_bytes,
          title=title,
          status_callback=lambda m: store.update_job_progress(
              job_id, 0.10, m, details={"phase": "ingest_ocr", "stage": "ingest"}
          ),
          ocr_lang=ocr_lang,
      )
      raw_text = doc_obj.raw_text
      with open(extracted_txt_path, "w", encoding="utf-8") as tf:
        tf.write(raw_text)
      src_cache_key = popts.get("source_cache_key")
      if src_cache_key:
        store.upsert_project(src_cache_key, title, content_mode, output_language, canvas_size, extracted_text=raw_text)
      store.upsert_project(project_key, title, content_mode, output_language, canvas_size, extracted_text=raw_text)
      _LOGGER.info("Worker extracted %d pages (%d OCR)", pages_cnt, ocr_cnt)
    else:
      doc_obj = parse_markdown_or_text(raw_text, title=title, source_type="pdf")
    extract_pdf_figures(file_bytes, os.path.join(project_dir, "_pdf_figures"))

  if store.is_cancel_requested(job_id):
    raise JobCancelledError("Cancelled after extraction")

  req = PlanRequest(
      source_text=raw_text,
      document=doc_obj,
      user_idea=popts.get("user_idea", ""),
      content_mode=content_mode,
      output_language=output_language,
      target_videos=1 if popts.get("single_video") else int(popts.get("target_videos", 5)),
      trial_mode=False,
      title=title,
      tts_rate=ropts.get("tts_rate", "+0%"),
      source_type="pdf" if pdf_path else "idea",
      min_duration_sec=popts.get("min_duration_sec", ropts.get("min_duration_sec")),
      max_duration_sec=popts.get("max_duration_sec", ropts.get("max_duration_sec")),
      single_video=bool(popts.get("single_video", False)),
      canvas_size=canvas_size,
      enable_characters=bool(ropts.get("enable_characters", True)),
      avatar_override=ropts.get("avatar_override"),
  )

  def _on_plan_progress(ev: ProgressEvent):
    p = 0.12 + 0.13 * (ev.progress if ev.progress is not None else 0.5)
    det = dict(ev.details or {})
    det.setdefault("phase", "script_plan")
    det.setdefault("stage", ev.stage or "planning")
    if ev.total_lessons is not None:
      det.setdefault("total_lessons", ev.total_lessons)
    store.update_job_progress(job_id, p, ev.message, details=det)

  if popts.get("planner") in ("groq", "ollama", "openai"):
    from llm.director import create_director_planner

    planner = create_director_planner(
        provider=str(popts.get("planner")),
        api_key=popts.get("api_key", ""),
        model_name=popts.get("model_name", ""),
        base_url=popts.get("base_url", ""),
        fallback_models=popts.get("fallback_models"),
        store=store,
        project_key=project_key,
        regenerate_plan=bool(popts.get("regenerate_plan", False)),
    )
  else:
    planner = RuleBasedPlanner()

  plan = planner.plan(req, on_progress=_on_plan_progress)
  with open(plan_path, "w", encoding="utf-8") as jf:
    json.dump(plan, jf, ensure_ascii=False, indent=4)
  store.upsert_project(project_key, title, content_mode, output_language, canvas_size, plan=plan)
  return plan


def execute_render_job(store: StudioStore, job: Dict[str, Any]) -> Dict[str, Any]:
  """Execute a render_playlist or full_pipeline job with granular progress & cancellation."""
  job_id = job["job_id"]
  project_key = job["project_key"]
  job_type = job.get("job_type", "render_playlist")
  payload = job.get("payload") or {}
  opts = payload.get("render_options") or {}
  project_dir = opts["project_dir"]
  os.makedirs(project_dir, exist_ok=True)

  def _is_cancelled() -> bool:
    return store.is_cancel_requested(job_id)

  if _is_cancelled():
    raise JobCancelledError("Cancelled before start")

  if job_type == "full_pipeline":
    popts = payload.get("pipeline_options") or {}
    plan = _run_planning_stage(store, job_id, project_key, popts, opts)
    base_prog, span_prog = 0.25, 0.70
  else:
    plan = payload["plan"]
    base_prog, span_prog = 0.0, 0.95

  def _on_progress(ev: ProgressEvent) -> None:
    prog = ev.progress if ev.progress is not None else 0.0
    det = dict(ev.details or {})
    det.setdefault("stage", ev.stage)
    if ev.lesson_number is not None:
      det.setdefault("lesson_number", ev.lesson_number)
    if ev.total_lessons is not None:
      det.setdefault("total_lessons", ev.total_lessons)
    store.update_job_progress(job_id, base_prog + (prog * span_prog), ev.message, details=det)

  ar_voice = opts.get("voice") or opts.get("ar_voice") or "ar-SA-ZariyahNeural"
  en_voice = opts.get("voice") or opts.get("en_voice") or ar_voice
  dual_voice = bool(opts.get("dual_voice", ar_voice != en_voice))

  asyncio.run(
      render_playlist_turbo(
          plan=plan,
          project_dir=project_dir,
          ar_voice=ar_voice,
          en_voice=en_voice,
          add_music=bool(opts.get("add_music", True)),
          use_intro_outro=bool(opts.get("use_intro_outro", True)),
          tts_rate=opts.get("tts_rate", "+0%"),
          overwrite_videos=bool(opts.get("overwrite_videos", False)),
          generate_srt=bool(opts.get("generate_srt", False)),
          fetch_images=bool(opts.get("fetch_images", True)),
          quality_preset=opts.get("quality_preset", "متوازن (جودة عالية + سرعة ممتازة)"),
          canvas_size=tuple(opts.get("canvas_size", (1280, 720))),
          content_mode=opts.get("content_mode", plan.get("content_mode", "كورس احترافي (Course)")),
          enable_characters=bool(opts.get("enable_characters", True)),
          dual_voice=dual_voice,
          tts_engine=opts.get("tts_engine", "edge"),
          use_motion_pipe=bool(opts.get("use_motion_pipe", True)),
          store=store,
          project_key=project_key,
          output_language=opts.get("output_language"),
          on_progress=_on_progress,
          cancel_check=_is_cancelled,
          burn_captions=bool(opts.get("burn_captions", False)),
          avatar_override=opts.get("avatar_override"),
          template_id=opts.get("template_id"),
          theme_id=opts.get("theme_id"),
          enable_sfx=bool(opts.get("enable_sfx", True)),
          karaoke_captions=opts.get("karaoke_captions"),
          min_duration_sec=opts.get("min_duration_sec"),
          max_duration_sec=opts.get("max_duration_sec"),
          license_policy=opts.get("license_policy"),
          watermark_text=opts.get("watermark_text", ""),
      )
  )

  if _is_cancelled():
    raise JobCancelledError("Cancelled before packaging")

  store.update_job_progress(
      job_id,
      0.96,
      "📦 جاري تجهيز حزمة البلاي ليست النهائية (ZIP)...",
      details={"phase": "packaging", "stage": "package"},
  )
  zip_path = create_zip_archive(project_dir, include_srt=bool(opts.get("generate_srt", False)))
  return {
      "project_dir": project_dir,
      "zip_path": zip_path,
      "plan_path": os.path.join(project_dir, "playlist_plan.json"),
      "total_lessons": plan.get("total_lessons", len(plan.get("lessons", []))),
  }


def run_worker_loop(
    db_path: str = DB_PATH,
    once: bool = False,
    idle_timeout: float = 90.0,
    poll_interval: float = 0.5,
) -> int:
  """Poll SQLite queue with cross-container heartbeats, SIGTERM handling, and cache retention."""
  store = StudioStore(db_path=db_path)
  hostname = socket.gethostname()
  worker_id = f"{hostname}:{os.getpid()}"
  stop_event = threading.Event()
  active_job_ref = {"job_id": ""}

  def _handle_sig(_signum, _frame):
    _LOGGER.info("Worker %s received shutdown signal; finishing safely.", worker_id)
    stop_event.set()

  if threading.current_thread() is threading.main_thread():
    for sig in (signal.SIGTERM, signal.SIGINT):
      try:
        signal.signal(sig, _handle_sig)
      except (OSError, ValueError):
        pass

  def _heartbeat_loop():
    while not stop_event.wait(5.0):
      try:
        store.upsert_worker_heartbeat(worker_id, hostname=hostname, pid=os.getpid(), current_job_id=active_job_ref["job_id"])
      except Exception:
        pass

  hb_thread = threading.Thread(target=_heartbeat_loop, daemon=True)
  if not once:
    try:
      store.upsert_worker_heartbeat(worker_id, hostname=hostname, pid=os.getpid(), current_job_id="")
    except Exception:
      pass
    hb_thread.start()

  pid_file = os.path.join(os.path.dirname(db_path) or ".", ".worker.pid")
  try:
    with open(pid_file, "w", encoding="utf-8") as fh:
      fh.write(str(os.getpid()))
  except OSError:
    pid_file = ""

  processed = 0
  idle_since = time.monotonic()
  retention_days = max(1, int(os.environ.get("COURSE_JOB_RETENTION_DAYS", "30")))
  try:
    while not stop_event.is_set():
      job = store.claim_next_job()
      if job is None:
        if once or (idle_timeout > 0 and (time.monotonic() - idle_since) >= idle_timeout):
          break
        stop_event.wait(poll_interval)
        continue

      idle_since = time.monotonic()
      job_id = job["job_id"]
      active_job_ref["job_id"] = job_id
      try:
        result = execute_render_job(store, job)
        store.complete_job(job_id, result=result, message="🎉 اكتمل إنتاج البلاي ليست بنجاح!")
        processed += 1
      except JobCancelledError as cerr:
        _LOGGER.info("Job %s cancelled: %s", job_id, cerr)
        store.fail_job(job_id, str(cerr), cancelled=True)
      except Exception as err:
        _LOGGER.exception("Job %s failed: %s", job_id, err)
        store.fail_job(job_id, str(err), cancelled=False)
      finally:
        active_job_ref["job_id"] = ""
        try:
          prune_disk_caches(store=store)
          store.prune_old_jobs(max_age_days=retention_days)
        except Exception:
          pass

      if once:
        break
  finally:
    stop_event.set()
    try:
      store.remove_worker_heartbeat(worker_id)
    except Exception:
      pass
    if pid_file and os.path.exists(pid_file):
      try:
        os.remove(pid_file)
      except OSError:
        pass
  return processed


def main(argv=None) -> int:
  p = argparse.ArgumentParser(prog="python -m engine.worker", description="Background video render worker")
  p.add_argument("--db", default=DB_PATH, help="Path to studio.db")
  p.add_argument("--once", action="store_true", help="Process at most one queued job and exit")
  p.add_argument("--idle-timeout", type=float, default=90.0, help="Exit after N idle seconds (0 = run forever)")
  args = p.parse_args(argv)
  run_worker_loop(db_path=args.db, once=args.once, idle_timeout=args.idle_timeout)
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
