"""SQLite persistence layer for projects, chunk recovery, and asset caching."""

import json
import sqlite3
import threading
import time
import uuid
from typing import Any, Dict, List, Optional

from config import DB_PATH


class StudioStore:
  """Thread-safe SQLite store (WAL mode) for projects, chunk recovery, jobs, and asset/segment caches."""

  def __init__(self, db_path: str = DB_PATH):
    self.db_path = db_path
    self._lock = threading.Lock()
    self._init_schema()

  def _connect(self) -> sqlite3.Connection:
    conn = sqlite3.connect(self.db_path, timeout=15.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA busy_timeout=15000;")
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA synchronous=NORMAL;")
    return conn

  def _init_schema(self) -> None:
    with self._lock, self._connect() as conn:
      conn.executescript(
          """
          CREATE TABLE IF NOT EXISTS projects (
              project_key TEXT PRIMARY KEY,
              title TEXT NOT NULL,
              content_mode TEXT NOT NULL,
              output_language TEXT NOT NULL,
              canvas_w INTEGER NOT NULL,
              canvas_h INTEGER NOT NULL,
              extracted_text TEXT,
              plan_json TEXT,
              updated_at REAL NOT NULL
          );
          CREATE TABLE IF NOT EXISTS chunk_progress (
              project_key TEXT NOT NULL,
              num_chunks INTEGER NOT NULL,
              chunk_idx INTEGER NOT NULL,
              lessons_json TEXT NOT NULL,
              updated_at REAL NOT NULL,
              PRIMARY KEY (project_key, num_chunks, chunk_idx)
          );
          CREATE TABLE IF NOT EXISTS asset_cache (
              cache_key TEXT PRIMARY KEY,
              asset_type TEXT NOT NULL,
              file_path TEXT NOT NULL,
              query_text TEXT,
              last_used_at REAL NOT NULL
          );
          CREATE TABLE IF NOT EXISTS render_cache (
              cache_key TEXT PRIMARY KEY,
              project_key TEXT,
              episode_num INTEGER,
              file_path TEXT NOT NULL,
              duration_sec REAL NOT NULL,
              updated_at REAL NOT NULL
          );
          CREATE TABLE IF NOT EXISTS jobs (
              job_id TEXT PRIMARY KEY,
              project_key TEXT NOT NULL,
              job_type TEXT NOT NULL,
              status TEXT NOT NULL,
              progress REAL NOT NULL,
              current_step TEXT NOT NULL,
              payload_json TEXT NOT NULL,
              result_json TEXT,
              error_msg TEXT,
              cancel_requested INTEGER NOT NULL DEFAULT 0,
              created_at REAL NOT NULL,
              updated_at REAL NOT NULL
          );
          CREATE INDEX IF NOT EXISTS idx_jobs_status_created ON jobs(status, created_at);
          CREATE INDEX IF NOT EXISTS idx_jobs_project ON jobs(project_key, created_at);
          """
      )

  def upsert_project(
      self,
      project_key: str,
      title: str,
      content_mode: str,
      output_language: str,
      canvas_size,
      extracted_text: Optional[str] = None,
      plan: Optional[Dict[str, Any]] = None,
  ) -> None:
    now = time.time()
    w, h = int(canvas_size[0]), int(canvas_size[1])
    plan_str = json.dumps(plan, ensure_ascii=False) if plan is not None else None
    with self._lock, self._connect() as conn:
      existing = conn.execute(
          "SELECT extracted_text, plan_json FROM projects WHERE project_key = ?",
          (project_key,),
      ).fetchone()
      if existing:
        final_txt = extracted_text if extracted_text is not None else existing["extracted_text"]
        final_plan = plan_str if plan_str is not None else existing["plan_json"]
        conn.execute(
            """
            UPDATE projects
            SET title=?, content_mode=?, output_language=?, canvas_w=?, canvas_h=?,
                extracted_text=?, plan_json=?, updated_at=?
            WHERE project_key=?
            """,
            (title, content_mode, output_language, w, h, final_txt, final_plan, now, project_key),
        )
      else:
        conn.execute(
            """
            INSERT INTO projects
            (project_key, title, content_mode, output_language, canvas_w, canvas_h, extracted_text, plan_json, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (project_key, title, content_mode, output_language, w, h, extracted_text, plan_str, now),
        )

  def get_project(self, project_key: str) -> Optional[Dict[str, Any]]:
    with self._lock, self._connect() as conn:
      row = conn.execute(
          "SELECT * FROM projects WHERE project_key = ?", (project_key,)
      ).fetchone()
      if not row:
        return None
      d = dict(row)
      if d.get("plan_json"):
        try:
          d["plan"] = json.loads(d["plan_json"])
        except Exception:
          d["plan"] = None
      else:
        d["plan"] = None
      return d

  def save_chunk(self, project_key: str, num_chunks: int, chunk_idx: int, lessons: Any) -> None:
    now = time.time()
    with self._lock, self._connect() as conn:
      conn.execute(
          """
          INSERT OR REPLACE INTO chunk_progress (project_key, num_chunks, chunk_idx, lessons_json, updated_at)
          VALUES (?, ?, ?, ?, ?)
          """,
          (project_key, int(num_chunks), int(chunk_idx), json.dumps(lessons, ensure_ascii=False), now),
      )

  def load_completed_chunks(self, project_key: str, num_chunks: int) -> Dict[int, Any]:
    with self._lock, self._connect() as conn:
      rows = conn.execute(
          "SELECT chunk_idx, lessons_json FROM chunk_progress WHERE project_key=? AND num_chunks=?",
          (project_key, int(num_chunks)),
      ).fetchall()
      out: Dict[int, Any] = {}
      for r in rows:
        try:
          out[int(r["chunk_idx"])] = json.loads(r["lessons_json"])
        except Exception:
          continue
      return out

  def clear_chunks(self, project_key: str) -> None:
    with self._lock, self._connect() as conn:
      conn.execute("DELETE FROM chunk_progress WHERE project_key=?", (project_key,))

  def record_asset(self, cache_key: str, asset_type: str, file_path: str, query_text: str = "") -> None:
    now = time.time()
    with self._lock, self._connect() as conn:
      conn.execute(
          """
          INSERT OR REPLACE INTO asset_cache (cache_key, asset_type, file_path, query_text, last_used_at)
          VALUES (?, ?, ?, ?, ?)
          """,
          (cache_key, asset_type, file_path, query_text, now),
      )

  def get_asset_path(self, cache_key: str) -> Optional[str]:
    now = time.time()
    with self._lock, self._connect() as conn:
      row = conn.execute(
          "SELECT file_path FROM asset_cache WHERE cache_key=?", (cache_key,)
      ).fetchone()
      if not row:
        return None
      conn.execute("UPDATE asset_cache SET last_used_at=? WHERE cache_key=?", (now, cache_key))
      return row["file_path"]

  def list_assets_oldest_first(self) -> List[Dict[str, Any]]:
    with self._lock, self._connect() as conn:
      rows = conn.execute(
          "SELECT cache_key, asset_type, file_path, last_used_at FROM asset_cache ORDER BY last_used_at ASC"
      ).fetchall()
      return [dict(r) for r in rows]

  def delete_asset_record(self, cache_key: str) -> None:
    with self._lock, self._connect() as conn:
      conn.execute("DELETE FROM asset_cache WHERE cache_key=?", (cache_key,))

  # --- Segment Render Cache ---
  def record_segment_cache(
      self, cache_key: str, project_key: str, episode_num: int, file_path: str, duration_sec: float
  ) -> None:
    now = time.time()
    with self._lock, self._connect() as conn:
      conn.execute(
          """
          INSERT OR REPLACE INTO render_cache
          (cache_key, project_key, episode_num, file_path, duration_sec, updated_at)
          VALUES (?, ?, ?, ?, ?, ?)
          """,
          (cache_key, project_key or "", int(episode_num), file_path, float(duration_sec), now),
      )

  def get_segment_cache(self, cache_key: str) -> Optional[Dict[str, Any]]:
    with self._lock, self._connect() as conn:
      row = conn.execute(
          "SELECT file_path, duration_sec, updated_at FROM render_cache WHERE cache_key=?",
          (cache_key,),
      ).fetchone()
      return dict(row) if row else None

  # --- Persistent Background Jobs ---
  def create_job(
      self,
      project_key: str,
      job_type: str,
      payload: Dict[str, Any],
      initial_step: str = "Queued",
  ) -> str:
    job_id = uuid.uuid4().hex[:16]
    now = time.time()
    with self._lock, self._connect() as conn:
      conn.execute(
          """
          INSERT INTO jobs
          (job_id, project_key, job_type, status, progress, current_step, payload_json, cancel_requested, created_at, updated_at)
          VALUES (?, ?, ?, 'queued', 0.0, ?, ?, 0, ?, ?)
          """,
          (job_id, project_key, job_type, initial_step, json.dumps(payload, ensure_ascii=False), now, now),
      )
    return job_id

  def claim_next_job(self) -> Optional[Dict[str, Any]]:
    """Atomically claim the oldest queued job for execution."""
    now = time.time()
    with self._lock, self._connect() as conn:
      conn.isolation_level = None
      conn.execute("BEGIN IMMEDIATE;")
      try:
        row = conn.execute(
            "SELECT * FROM jobs WHERE status='queued' ORDER BY created_at ASC LIMIT 1"
        ).fetchone()
        if not row:
          conn.execute("COMMIT;")
          return None
        conn.execute(
            "UPDATE jobs SET status='running', updated_at=? WHERE job_id=? AND status='queued'",
            (now, row["job_id"]),
        )
        conn.execute("COMMIT;")
      except Exception:
        conn.execute("ROLLBACK;")
        raise
      d = dict(row)
      d["status"] = "running"
      d["payload"] = json.loads(d["payload_json"]) if d.get("payload_json") else {}
      return d

  def update_job_progress(self, job_id: str, progress: float, current_step: str) -> None:
    now = time.time()
    with self._lock, self._connect() as conn:
      conn.execute(
          "UPDATE jobs SET progress=?, current_step=?, updated_at=? WHERE job_id=?",
          (max(0.0, min(1.0, float(progress))), current_step, now, job_id),
      )

  def complete_job(self, job_id: str, result: Optional[Dict[str, Any]] = None, message: str = "Completed") -> None:
    now = time.time()
    res_str = json.dumps(result, ensure_ascii=False) if result is not None else None
    with self._lock, self._connect() as conn:
      conn.execute(
          "UPDATE jobs SET status='completed', progress=1.0, current_step=?, result_json=?, updated_at=? WHERE job_id=?",
          (message, res_str, now, job_id),
      )

  def fail_job(self, job_id: str, error_msg: str, cancelled: bool = False) -> None:
    now = time.time()
    status = "cancelled" if cancelled else "failed"
    with self._lock, self._connect() as conn:
      conn.execute(
          "UPDATE jobs SET status=?, error_msg=?, current_step=?, updated_at=? WHERE job_id=?",
          (status, error_msg, status.capitalize(), now, job_id),
      )

  def request_cancel_job(self, job_id: str) -> None:
    now = time.time()
    with self._lock, self._connect() as conn:
      conn.execute(
          """
          UPDATE jobs
          SET cancel_requested=1,
              status=CASE WHEN status='queued' THEN 'cancelled' ELSE status END,
              updated_at=?
          WHERE job_id=?
          """,
          (now, job_id),
      )

  def is_cancel_requested(self, job_id: str) -> bool:
    with self._lock, self._connect() as conn:
      row = conn.execute(
          "SELECT cancel_requested, status FROM jobs WHERE job_id=?", (job_id,)
      ).fetchone()
      if not row:
        return False
      return bool(row["cancel_requested"]) or row["status"] == "cancelled"

  def get_job(self, job_id: str) -> Optional[Dict[str, Any]]:
    with self._lock, self._connect() as conn:
      row = conn.execute("SELECT * FROM jobs WHERE job_id=?", (job_id,)).fetchone()
      if not row:
        return None
      d = dict(row)
      d["payload"] = json.loads(d["payload_json"]) if d.get("payload_json") else {}
      d["result"] = json.loads(d["result_json"]) if d.get("result_json") else None
      return d

  def list_jobs(self, project_key: Optional[str] = None, limit: int = 20) -> List[Dict[str, Any]]:
    with self._lock, self._connect() as conn:
      if project_key:
        rows = conn.execute(
            "SELECT * FROM jobs WHERE project_key=? ORDER BY created_at DESC LIMIT ?",
            (project_key, int(limit)),
        ).fetchall()
      else:
        rows = conn.execute(
            "SELECT * FROM jobs ORDER BY created_at DESC LIMIT ?", (int(limit),)
        ).fetchall()
      out = []
      for row in rows:
        d = dict(row)
        d["payload"] = json.loads(d["payload_json"]) if d.get("payload_json") else {}
        d["result"] = json.loads(d["result_json"]) if d.get("result_json") else None
        out.append(d)
      return out

  def recover_stale_running_jobs(self, requeue: bool = True) -> int:
    """Reset orphaned 'running' jobs when no active worker owns them."""
    now = time.time()
    new_status = "queued" if requeue else "failed"
    step_msg = "⏳ تم استئناف المهمة في قائمة الانتظار..." if requeue else "Worker process terminated unexpectedly"
    err_msg = None if requeue else "Worker process terminated unexpectedly"
    with self._lock, self._connect() as conn:
      cur = conn.execute(
          """
          UPDATE jobs
          SET status=?, current_step=?, error_msg=COALESCE(error_msg, ?), updated_at=?
          WHERE status='running' AND cancel_requested=0
          """,
          (new_status, step_msg, err_msg, now),
      )
      return int(cur.rowcount or 0)


_DEFAULT_STORE: Optional[StudioStore] = None


def get_store() -> StudioStore:
  global _DEFAULT_STORE
  if _DEFAULT_STORE is None:
    _DEFAULT_STORE = StudioStore()
  return _DEFAULT_STORE
