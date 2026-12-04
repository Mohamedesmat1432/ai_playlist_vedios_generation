"""SQLite persistence layer for projects, chunk recovery, and asset caching."""

import json
import os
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
              telemetry_json TEXT,
              created_at REAL NOT NULL,
              updated_at REAL NOT NULL
          );
          CREATE INDEX IF NOT EXISTS idx_jobs_status_created ON jobs(status, created_at);
          CREATE INDEX IF NOT EXISTS idx_jobs_project ON jobs(project_key, created_at);
          CREATE TABLE IF NOT EXISTS repo_packs (
              pack_id TEXT PRIMARY KEY,
              kind TEXT NOT NULL,
              version TEXT NOT NULL,
              local_path TEXT NOT NULL,
              sha256 TEXT,
              installed_at REAL NOT NULL
          );
          CREATE TABLE IF NOT EXISTS asset_catalog (
              asset_id TEXT PRIMARY KEY,
              source_provider TEXT NOT NULL,
              media_kind TEXT NOT NULL,
              category TEXT NOT NULL,
              title TEXT NOT NULL,
              tags TEXT,
              license_name TEXT NOT NULL,
              author TEXT,
              source_url TEXT,
              local_path TEXT NOT NULL,
              width INTEGER DEFAULT 0,
              height INTEGER DEFAULT 0,
              duration_sec REAL DEFAULT 0.0,
              created_at REAL NOT NULL
          );
          CREATE INDEX IF NOT EXISTS idx_catalog_kind_cat ON asset_catalog(media_kind, category);
          CREATE INDEX IF NOT EXISTS idx_catalog_provider ON asset_catalog(source_provider);
          CREATE TABLE IF NOT EXISTS brand_kits (
              kit_id TEXT PRIMARY KEY,
              name TEXT NOT NULL,
              watermark_text TEXT DEFAULT '',
              content_mode TEXT DEFAULT '',
              aspect_choice TEXT DEFAULT '',
              video_quality TEXT DEFAULT '',
              template_id TEXT DEFAULT 'auto',
              theme_id TEXT DEFAULT 'auto',
              voice_label TEXT DEFAULT '',
              tts_rate TEXT DEFAULT '+0%',
              burn_captions INTEGER DEFAULT 0,
              karaoke_captions INTEGER DEFAULT 1,
              enable_sfx INTEGER DEFAULT 1,
              updated_at REAL NOT NULL
          );
          CREATE TABLE IF NOT EXISTS worker_heartbeats (
              worker_id TEXT PRIMARY KEY,
              hostname TEXT DEFAULT '',
              pid INTEGER DEFAULT 0,
              current_job_id TEXT DEFAULT '',
              last_seen_at REAL NOT NULL
          );
          """
      )
      cols = {r["name"] for r in conn.execute("PRAGMA table_info(jobs)").fetchall()}
      if "telemetry_json" not in cols:
        conn.execute("ALTER TABLE jobs ADD COLUMN telemetry_json TEXT")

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

  def list_projects(self, limit: int = 25) -> List[Dict[str, Any]]:
    """Return most recently updated projects (excluding internal source cache entries)."""
    with self._lock, self._connect() as conn:
      rows = conn.execute(
          """
          SELECT project_key, title, content_mode, output_language, canvas_w, canvas_h, updated_at, plan_json
          FROM projects
          WHERE project_key NOT LIKE 'src_%'
          ORDER BY updated_at DESC
          LIMIT ?
          """,
          (max(1, int(limit)),),
      ).fetchall()
    out: List[Dict[str, Any]] = []
    for r in rows:
      d = dict(r)
      d["has_plan"] = bool(d.pop("plan_json", None))
      out.append(d)
    return out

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

  @staticmethod
  def _merge_telemetry(
      prev_raw: Optional[str],
      progress: float,
      current_step: str,
      details: Optional[Dict[str, Any]],
      now: float,
  ) -> str:
    try:
      tele = json.loads(prev_raw) if prev_raw else {}
    except Exception:
      tele = {}
    if not isinstance(tele, dict):
      tele = {}
    tele.setdefault("started_at", now)
    tele["updated_at"] = now
    tele["progress"] = max(0.0, min(1.0, float(progress)))
    episodes = tele.setdefault("episodes", {})
    stats = tele.setdefault("stats", {})
    recent = tele.setdefault("recent_events", [])

    det = details if isinstance(details, dict) else {}
    if det.get("phase"):
      tele["phase"] = str(det["phase"])
    if det.get("stage"):
      tele["stage"] = str(det["stage"])
    for sk in (
        "total_lessons",
        "completed_lessons",
        "tts_engine",
        "voice",
        "canvas",
        "content_mode",
        "encoder",
    ):
      if det.get(sk) is not None:
        stats[sk] = det[sk]

    l_num = det.get("lesson_number")
    if l_num is not None:
      l_key = str(int(l_num))
      ep = dict(episodes.get(l_key) or {"lesson_number": int(l_num)})
      if det.get("lesson_title"):
        ep["title"] = str(det["lesson_title"])
      if det.get("lesson_progress") is not None:
        ep["progress"] = max(float(ep.get("progress") or 0.0), min(1.0, float(det["lesson_progress"])))
      if det.get("lesson_status"):
        ep["status"] = str(det["lesson_status"])
      if det.get("phase"):
        ep["phase"] = str(det["phase"])
      if det.get("total_slides") is not None:
        ep["total_slides"] = int(det["total_slides"])
      if det.get("slide_index") is not None:
        ep["slide_index"] = int(det["slide_index"])
      if det.get("cache_hits") is not None:
        ep["cache_hits"] = int(det["cache_hits"])
      if det.get("matched_assets") is not None:
        ep["matched_assets"] = int(det["matched_assets"])
      if det.get("broll_count") is not None:
        ep["broll_count"] = int(det["broll_count"])
      if det.get("duration_sec") is not None:
        ep["duration_sec"] = int(det["duration_sec"])
      ep["step"] = str(current_step)
      ep["updated_at"] = now
      episodes[l_key] = ep

    # Recompute global slide / cache totals cleanly across known episodes
    ep_vals = list(episodes.values())
    if ep_vals:
      stats["completed_lessons"] = sum(1 for e in ep_vals if e.get("status") in ("done", "cached"))
      tot_sl = sum(int(e.get("total_slides") or 0) for e in ep_vals)
      tot_ch = sum(int(e.get("cache_hits") or 0) for e in ep_vals)
      if tot_sl > 0:
        stats["total_slides"] = tot_sl
        stats["cache_hits"] = tot_ch
    elif det.get("total_slides") is not None:
      stats["total_slides"] = int(det["total_slides"])

    msg_clean = str(current_step or "").strip()
    if msg_clean:
      prev_evt = recent[-1] if recent else None
      if not (
          prev_evt
          and prev_evt.get("message") == msg_clean
          and prev_evt.get("lesson_number") == l_num
      ):
        recent.append({
            "ts": round(now, 2),
            "progress": round(float(progress), 3),
            "phase": str(det.get("phase") or tele.get("phase") or ""),
            "lesson_number": l_num,
            "message": msg_clean,
        })
        if len(recent) > 20:
          del recent[:-20]
    return json.dumps(tele, ensure_ascii=False)

  def update_job_progress(
      self,
      job_id: str,
      progress: float,
      current_step: str,
      details: Optional[Dict[str, Any]] = None,
  ) -> None:
    now = time.time()
    clamped = max(0.0, min(1.0, float(progress)))
    with self._lock, self._connect() as conn:
      row = conn.execute("SELECT telemetry_json FROM jobs WHERE job_id=?", (job_id,)).fetchone()
      prev_raw = row["telemetry_json"] if row else None
      tele_str = self._merge_telemetry(prev_raw, clamped, current_step, details, now)
      conn.execute(
          "UPDATE jobs SET progress=?, current_step=?, telemetry_json=?, updated_at=? WHERE job_id=?",
          (clamped, current_step, tele_str, now, job_id),
      )

  def complete_job(self, job_id: str, result: Optional[Dict[str, Any]] = None, message: str = "Completed") -> None:
    now = time.time()
    res_str = json.dumps(result, ensure_ascii=False) if result is not None else None
    with self._lock, self._connect() as conn:
      row = conn.execute("SELECT telemetry_json FROM jobs WHERE job_id=?", (job_id,)).fetchone()
      prev_raw = row["telemetry_json"] if row else None
      tele_str = self._merge_telemetry(prev_raw, 1.0, message, {"phase": "packaging", "stage": "complete"}, now)
      conn.execute(
          "UPDATE jobs SET status='completed', progress=1.0, current_step=?, result_json=?, telemetry_json=?, updated_at=? WHERE job_id=?",
          (message, res_str, tele_str, now, job_id),
      )

  def upsert_worker_heartbeat(
      self,
      worker_id: str,
      hostname: str = "",
      pid: int = 0,
      current_job_id: str = "",
  ) -> None:
    now = time.time()
    with self._lock, self._connect() as conn:
      conn.execute(
          """
          INSERT INTO worker_heartbeats (worker_id, hostname, pid, current_job_id, last_seen_at)
          VALUES (?, ?, ?, ?, ?)
          ON CONFLICT(worker_id) DO UPDATE SET
              hostname=excluded.hostname,
              pid=excluded.pid,
              current_job_id=excluded.current_job_id,
              last_seen_at=excluded.last_seen_at
          """,
          (worker_id, hostname, int(pid), current_job_id or "", now),
      )

  def remove_worker_heartbeat(self, worker_id: str) -> None:
    with self._lock, self._connect() as conn:
      conn.execute("DELETE FROM worker_heartbeats WHERE worker_id=?", (worker_id,))

  def count_active_workers(self, max_age_sec: float = 20.0) -> int:
    cutoff = time.time() - max(1.0, float(max_age_sec))
    with self._lock, self._connect() as conn:
      row = conn.execute(
          "SELECT COUNT(*) AS cnt FROM worker_heartbeats WHERE last_seen_at >= ?",
          (cutoff,),
      ).fetchone()
      return int(row["cnt"] if row else 0)

  def prune_old_jobs(self, max_age_days: int = 30) -> int:
    """Remove terminal (completed/failed/cancelled) jobs older than max_age_days."""
    cutoff = time.time() - max(1, int(max_age_days)) * 86400.0
    with self._lock, self._connect() as conn:
      cur = conn.execute(
          "DELETE FROM jobs WHERE status IN ('completed', 'failed', 'cancelled') AND updated_at < ?",
          (cutoff,),
      )
      return int(cur.rowcount or 0)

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
      d["telemetry"] = json.loads(d["telemetry_json"]) if d.get("telemetry_json") else {}
      return d

  def get_active_job_for_project(self, project_key: str) -> Optional[Dict[str, Any]]:
    """Return the latest queued or running job for a project, if one exists."""
    with self._lock, self._connect() as conn:
      row = conn.execute(
          "SELECT * FROM jobs WHERE project_key=? AND status IN ('queued', 'running') ORDER BY created_at DESC LIMIT 1",
          (project_key,),
      ).fetchone()
      if not row:
        return None
      d = dict(row)
      d["payload"] = json.loads(d["payload_json"]) if d.get("payload_json") else {}
      d["result"] = json.loads(d["result_json"]) if d.get("result_json") else None
      d["telemetry"] = json.loads(d["telemetry_json"]) if d.get("telemetry_json") else {}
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
        d["telemetry"] = json.loads(d["telemetry_json"]) if d.get("telemetry_json") else {}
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

  def upsert_repo_pack(
      self,
      pack_id: str,
      kind: str,
      version: str,
      local_path: str,
      sha256: Optional[str] = None,
  ) -> None:
    now = time.time()
    with self._lock, self._connect() as conn:
      conn.execute(
          """
          INSERT INTO repo_packs(pack_id, kind, version, local_path, sha256, installed_at)
          VALUES(?, ?, ?, ?, ?, ?)
          ON CONFLICT(pack_id) DO UPDATE SET
              kind=excluded.kind,
              version=excluded.version,
              local_path=excluded.local_path,
              sha256=excluded.sha256,
              installed_at=excluded.installed_at
          """,
          (pack_id, kind, version, local_path, sha256, now),
      )

  def get_repo_pack(self, pack_id: str) -> Optional[Dict[str, Any]]:
    with self._lock, self._connect() as conn:
      row = conn.execute("SELECT * FROM repo_packs WHERE pack_id=?", (pack_id,)).fetchone()
      return dict(row) if row else None

  def list_repo_packs(self, kind: Optional[str] = None) -> List[Dict[str, Any]]:
    with self._lock, self._connect() as conn:
      if kind:
        rows = conn.execute(
            "SELECT * FROM repo_packs WHERE kind=? ORDER BY installed_at DESC", (kind,)
        ).fetchall()
      else:
        rows = conn.execute("SELECT * FROM repo_packs ORDER BY installed_at DESC").fetchall()
      return [dict(r) for r in rows]

  _CATALOG_UPSERT_SQL = """
      INSERT INTO asset_catalog(
          asset_id, source_provider, media_kind, category, title, tags,
          license_name, author, source_url, local_path, width, height, duration_sec, created_at
      )
      VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
      ON CONFLICT(asset_id) DO UPDATE SET
          source_provider=excluded.source_provider,
          media_kind=excluded.media_kind,
          category=excluded.category,
          title=excluded.title,
          tags=excluded.tags,
          license_name=excluded.license_name,
          author=excluded.author,
          source_url=excluded.source_url,
          local_path=excluded.local_path,
          width=excluded.width,
          height=excluded.height,
          duration_sec=excluded.duration_sec
  """

  def upsert_catalog_item(
      self,
      asset_id: str,
      source_provider: str,
      media_kind: str,
      category: str,
      title: str,
      local_path: str,
      tags: str = "",
      license_name: str = "CC0",
      author: str = "",
      source_url: str = "",
      width: int = 0,
      height: int = 0,
      duration_sec: float = 0.0,
  ) -> None:
    self.upsert_catalog_items_batch([(
        asset_id, source_provider, media_kind, category, title, tags,
        license_name, author, source_url, local_path, int(width), int(height), float(duration_sec),
    )])

  def upsert_catalog_items_batch(self, items) -> int:
    """Insert or update many asset_catalog entries in a single WAL transaction."""
    now = time.time()
    rows = [(*row[:13], now) for row in (items or [])]
    if not rows:
      return 0
    with self._lock, self._connect() as conn:
      conn.executemany(self._CATALOG_UPSERT_SQL, rows)
    return len(rows)

  def search_catalog(
      self,
      query: str = "",
      media_kind: Optional[str] = None,
      provider: Optional[str] = None,
      cc0_only: bool = False,
      limit: int = 50,
  ) -> List[Dict[str, Any]]:
    clauses = ["1=1"]
    params: List[Any] = []
    if media_kind and media_kind != "all":
      clauses.append("media_kind=?")
      params.append(media_kind)
    if provider and provider != "all":
      clauses.append("source_provider=?")
      params.append(provider)
    if cc0_only:
      clauses.append("(LOWER(license_name) LIKE '%cc0%' OR LOWER(license_name) LIKE '%public domain%' OR LOWER(license_name) LIKE '%pdm%')")
    q = (query or "").strip().lower()
    if q:
      clauses.append("(LOWER(title) LIKE ? OR LOWER(tags) LIKE ? OR LOWER(category) LIKE ?)")
      like_q = f"%{q}%"
      params.extend([like_q, like_q, like_q])
    params.append(max(1, int(limit)))
    sql = f"SELECT * FROM asset_catalog WHERE {' AND '.join(clauses)} ORDER BY created_at DESC LIMIT ?"
    with self._lock, self._connect() as conn:
      rows = conn.execute(sql, params).fetchall()
      return [dict(r) for r in rows]

  def build_attributions_text(self, local_paths: Optional[List[str]] = None) -> str:
    """Format attribution lines for any cataloged CC-BY assets used in a project."""
    if local_paths is not None and not local_paths:
      return ""
    with self._lock, self._connect() as conn:
      if local_paths is None:
        rows = conn.execute(
            "SELECT title, source_provider, license_name, author, source_url FROM asset_catalog ORDER BY created_at DESC"
        ).fetchall()
      else:
        norm_paths = [os.path.abspath(p) for p in local_paths if p]
        if not norm_paths:
          return ""
        placeholders = ",".join("?" for _ in norm_paths)
        rows = conn.execute(
            f"SELECT title, source_provider, license_name, author, source_url FROM asset_catalog WHERE local_path IN ({placeholders})",
            norm_paths,
        ).fetchall()
    lines: List[str] = []
    seen = set()
    for r in rows:
      lic = str(r["license_name"] or "")
      low = lic.lower()
      if "cc0" in low or "public domain" in low or "pdm" in low:
        continue
      entry = f"- {r['title']} by {r['author'] or 'Unknown'} ({lic}) via {r['source_provider']} — {r['source_url'] or ''}".strip()
      if entry not in seen:
        seen.add(entry)
        lines.append(entry)
    return "\n".join(lines)

  def upsert_brand_kit(
      self,
      kit_id: str,
      name: str,
      watermark_text: str = "",
      content_mode: str = "",
      aspect_choice: str = "",
      video_quality: str = "",
      template_id: str = "auto",
      theme_id: str = "auto",
      voice_label: str = "",
      tts_rate: str = "+0%",
      burn_captions: bool = False,
      karaoke_captions: bool = True,
      enable_sfx: bool = True,
  ) -> Dict[str, Any]:
    """Create or update a saved local Brand Kit preset."""
    now = time.time()
    clean_id = str(kit_id or "").strip() or uuid.uuid4().hex[:8]
    with self._lock, self._connect() as conn:
      conn.execute(
          """
          INSERT INTO brand_kits
          (kit_id, name, watermark_text, content_mode, aspect_choice, video_quality,
           template_id, theme_id, voice_label, tts_rate, burn_captions, karaoke_captions, enable_sfx, updated_at)
          VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
          ON CONFLICT(kit_id) DO UPDATE SET
            name=excluded.name,
            watermark_text=excluded.watermark_text,
            content_mode=excluded.content_mode,
            aspect_choice=excluded.aspect_choice,
            video_quality=excluded.video_quality,
            template_id=excluded.template_id,
            theme_id=excluded.theme_id,
            voice_label=excluded.voice_label,
            tts_rate=excluded.tts_rate,
            burn_captions=excluded.burn_captions,
            karaoke_captions=excluded.karaoke_captions,
            enable_sfx=excluded.enable_sfx,
            updated_at=excluded.updated_at
          """,
          (
              clean_id,
              str(name or clean_id).strip(),
              str(watermark_text or "").strip(),
              str(content_mode or ""),
              str(aspect_choice or ""),
              str(video_quality or ""),
              str(template_id or "auto"),
              str(theme_id or "auto"),
              str(voice_label or ""),
              str(tts_rate or "+0%"),
              int(bool(burn_captions)),
              int(bool(karaoke_captions)),
              int(bool(enable_sfx)),
              now,
          ),
      )
      row = conn.execute("SELECT * FROM brand_kits WHERE kit_id=?", (clean_id,)).fetchone()
      return dict(row) if row else {"kit_id": clean_id, "name": name}

  def get_brand_kit(self, kit_id: str) -> Optional[Dict[str, Any]]:
    with self._lock, self._connect() as conn:
      row = conn.execute("SELECT * FROM brand_kits WHERE kit_id=?", (kit_id,)).fetchone()
      return dict(row) if row else None

  def list_brand_kits(self) -> List[Dict[str, Any]]:
    with self._lock, self._connect() as conn:
      rows = conn.execute("SELECT * FROM brand_kits ORDER BY updated_at DESC").fetchall()
      return [dict(r) for r in rows]

  def delete_brand_kit(self, kit_id: str) -> bool:
    with self._lock, self._connect() as conn:
      cur = conn.execute("DELETE FROM brand_kits WHERE kit_id=?", (kit_id,))
      return cur.rowcount > 0


_DEFAULT_STORE: Optional[StudioStore] = None


def get_store() -> StudioStore:
  global _DEFAULT_STORE
  if _DEFAULT_STORE is None:
    _DEFAULT_STORE = StudioStore()
  return _DEFAULT_STORE
