"""SQLite-backed background job manager, worker process supervisor, and log capture."""

import os
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional

from config import BASE_DIR, OUTPUT_BASE_DIR, get_logger
from db.store import StudioStore, get_store

_LOGGER = get_logger("engine.jobs")
_MAX_WORKER_LOG_BYTES = 2 * 1024 * 1024


class JobCancelledError(Exception):
  """Raised when a running render job is cancelled via SQLite flag."""


def _is_pid_alive(pid: int) -> bool:
  if pid <= 0:
    return False
  try:
    os.kill(pid, 0)
    return True
  except OSError:
    return False


class JobManager:
  """High-level interface for submitting, tracking, recovering, and cancelling background jobs."""

  def __init__(self, store: Optional[StudioStore] = None):
    self.store = store or get_store()

  @property
  def log_path(self) -> str:
    lock_dir = os.path.dirname(self.store.db_path) or OUTPUT_BASE_DIR
    return os.path.join(lock_dir, "worker.log")

  @property
  def pid_file(self) -> str:
    lock_dir = os.path.dirname(self.store.db_path) or OUTPUT_BASE_DIR
    return os.path.join(lock_dir, ".worker.pid")

  def is_worker_alive(self) -> bool:
    if hasattr(self.store, "count_active_workers") and self.store.count_active_workers(max_age_sec=20.0) > 0:
      return True
    if not os.path.exists(self.pid_file):
      return False
    try:
      with open(self.pid_file, "r", encoding="utf-8") as fh:
        pid = int(fh.read().strip() or "0")
      return _is_pid_alive(pid)
    except (OSError, ValueError):
      return False

  def get_worker_log_tail(self, max_lines: int = 30) -> str:
    if not os.path.exists(self.log_path):
      return ""
    try:
      with open(self.log_path, "r", encoding="utf-8", errors="replace") as fh:
        lines = fh.readlines()
      return "".join(lines[-max_lines:]).strip()
    except OSError:
      return ""

  def submit_render_job(
      self,
      project_key: str,
      plan: Dict[str, Any],
      render_options: Dict[str, Any],
      auto_start_worker: bool = True,
  ) -> str:
    payload = {
        "plan": plan,
        "render_options": render_options,
    }
    job_id = self.store.create_job(
        project_key=project_key,
        job_type="render_playlist",
        payload=payload,
        initial_step="⏳ في قائمة الانتظار...",
    )
    if auto_start_worker:
      self.ensure_background_worker(verify_startup=True, fail_job_id=job_id)
    return job_id

  def submit_full_pipeline_job(
      self,
      project_key: str,
      pipeline_options: Dict[str, Any],
      render_options: Dict[str, Any],
      auto_start_worker: bool = True,
  ) -> str:
    """Queue PDF/text ingestion + planning + video rendering inside the background worker."""
    payload = {
        "pipeline_options": pipeline_options,
        "render_options": render_options,
    }
    job_id = self.store.create_job(
        project_key=project_key,
        job_type="full_pipeline",
        payload=payload,
        initial_step="⏳ في قائمة الانتظار (التحليل والإنتاج)...",
    )
    if auto_start_worker:
      self.ensure_background_worker(verify_startup=True, fail_job_id=job_id)
    return job_id

  def get_job(self, job_id: str) -> Optional[Dict[str, Any]]:
    return self.store.get_job(job_id)

  def list_project_jobs(self, project_key: Optional[str] = None, limit: int = 20) -> List[Dict[str, Any]]:
    return self.store.list_jobs(project_key=project_key, limit=limit)

  def get_active_project_job(self, project_key: str) -> Optional[Dict[str, Any]]:
    return self.store.get_active_job_for_project(project_key)

  def cancel_job(self, job_id: str) -> None:
    self.store.request_cancel_job(job_id)

  def ensure_background_worker(
      self,
      idle_timeout: int = 90,
      verify_startup: bool = False,
      fail_job_id: Optional[str] = None,
  ) -> bool:
    """Spawn a detached engine.worker process if none is alive, logging output to worker.log."""
    if self.is_worker_alive():
      return False

    # Recover any orphaned 'running' jobs from a crashed worker before launching a new one
    recovered = self.store.recover_stale_running_jobs(requeue=True)
    if recovered:
      _LOGGER.warning("Recovered %d stale running job(s) back to queued.", recovered)

    os.makedirs(os.path.dirname(self.log_path) or ".", exist_ok=True)
    if os.path.exists(self.log_path) and os.path.getsize(self.log_path) > _MAX_WORKER_LOG_BYTES:
      try:
        os.remove(self.log_path)
      except OSError:
        pass

    cmd = [
        sys.executable, "-m", "engine.worker",
        "--db", self.store.db_path,
        "--idle-timeout", str(int(idle_timeout)),
    ]
    log_fh = open(self.log_path, "a", encoding="utf-8")
    try:
      proc = subprocess.Popen(
          cmd,
          cwd=BASE_DIR,
          stdout=log_fh,
          stderr=subprocess.STDOUT,
          start_new_session=True,
      )
    finally:
      log_fh.close()

    if verify_startup:
      time.sleep(0.25)
      rc = proc.poll()
      if rc is not None and rc != 0:
        tail = self.get_worker_log_tail(max_lines=15) or f"Worker exited with code {rc}"
        _LOGGER.error("Background worker failed on startup: %s", tail)
        if fail_job_id:
          self.store.fail_job(fail_job_id, f"Worker startup failed (code {rc}): {tail}", cancelled=False)
        return False

    _LOGGER.info("Spawned background worker PID %d for DB %s", proc.pid, self.store.db_path)
    return True
