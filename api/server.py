"""Headless StudioService and optional FastAPI REST wrapper over the production engine."""

from dataclasses import asdict
import hmac
import os
import re
import tempfile
import threading
import time
from typing import Any, Dict, List, Optional

from assets.pack_manager import PackManager
from assets.providers.hub import AssetHubService, get_default_license_policy
from assets.repo import StudioRepository
from config import ASSETS_DIR, BASE_DIR, DB_PATH, OUTPUT_BASE_DIR
from db.store import StudioStore
from engine.jobs import JobManager
from planning import PlanRequest, RuleBasedPlanner
from schemas.plan import resolve_content_mode
from ui.studio_panels import compute_cache_stats

_SAFE_ARTIFACT_EXTS = (".mp4", ".srt", ".ass", ".jpg", ".png", ".json", ".txt", ".zip")
_SAFE_KEY_RE = re.compile(r"[^a-zA-Z0-9_\-\u0600-\u06FF]")


def _allowed_import_roots() -> List[str]:
  roots = [os.path.abspath(ASSETS_DIR), os.path.abspath(OUTPUT_BASE_DIR), os.path.abspath(BASE_DIR)]
  extra = os.environ.get("COURSE_IMPORT_ALLOW_DIRS", "").strip()
  if extra:
    for item in extra.split(os.pathsep):
      if item.strip():
        roots.append(os.path.abspath(item.strip()))
  return roots


def _validate_import_source_path(source_path: str) -> str:
  raw = str(source_path or "").strip()
  if not raw:
    raise ValueError("source_path is required.")
  abs_src = os.path.abspath(raw)
  for root in _allowed_import_roots():
    try:
      if os.path.commonpath([root, abs_src]) == root:
        return abs_src
    except ValueError:
      continue
  raise PermissionError(
      f"Import path '{source_path}' is outside allowed workspace/import directories."
  )


def _resolve_safe_project_dir(
    project_key: str,
    requested_dir: Optional[str] = None,
    strict_output_root: bool = False,
) -> str:
  """Resolve and enforce project_dir containment inside OUTPUT_BASE_DIR (or temp dir for local tests)."""
  safe_key = _SAFE_KEY_RE.sub("_", str(project_key or "").strip()).strip("_")[:64] or "api_project"
  out_root = os.path.abspath(OUTPUT_BASE_DIR)
  allowed_roots = [out_root]
  if not strict_output_root:
    allowed_roots.append(os.path.abspath(tempfile.gettempdir()))
  target = os.path.abspath(str(requested_dir).strip()) if requested_dir else os.path.join(out_root, safe_key)
  for root in allowed_roots:
    try:
      if os.path.commonpath([root, target]) == root:
        return target
    except ValueError:
      continue
  raise PermissionError("render_options.project_dir must reside inside OUTPUT_BASE_DIR.")


class StudioService:
  """Framework-agnostic application service powering CLI, Streamlit, and REST API."""

  def __init__(self, db_path: str = DB_PATH):
    self.store = StudioStore(db_path=db_path)
    self.jobs = JobManager(store=self.store)

  def health(self) -> Dict[str, Any]:
    return {"status": "ok", "db_path": self.store.db_path}

  def create_plan(
      self,
      source_text: str = "",
      user_idea: str = "",
      content_mode: str = "course",
      output_language: str = "English",
      target_videos: int = 3,
      title: str = "API_Playlist",
      planner_name: str = "rule",
      min_duration_sec: Optional[int] = None,
      max_duration_sec: Optional[int] = None,
      single_video: bool = False,
      llm_model: Optional[str] = None,
      llm_base_url: Optional[str] = None,
  ) -> Dict[str, Any]:
    c_mode, _ = resolve_content_mode(content_mode)
    req = PlanRequest(
        source_text=source_text,
        user_idea=user_idea,
        content_mode=c_mode,
        output_language=output_language,
        target_videos=1 if single_video else target_videos,
        title=title,
        min_duration_sec=min_duration_sec,
        max_duration_sec=max_duration_sec,
        single_video=single_video,
    )
    pname = str(planner_name or "rule").strip().lower()
    if pname in ("groq", "ollama", "openai"):
      from llm.director import create_director_planner

      planner = create_director_planner(
          provider=pname,
          model_name=llm_model or "",
          base_url=llm_base_url or "",
      )
    else:
      planner = RuleBasedPlanner()
    return planner.plan(req)

  def submit_job(
      self,
      project_key: str,
      plan: Dict[str, Any],
      render_options: Optional[Dict[str, Any]] = None,
      auto_start_worker: bool = True,
      strict_output_root: bool = False,
      force_new: bool = False,
  ) -> Dict[str, Any]:
    if not force_new:
      existing = self.jobs.get_active_project_job(project_key)
      if existing:
        raise FileExistsError(f"Active job '{existing['job_id']}' already exists for project '{project_key}'.")
    opts = dict(render_options or {})
    opts["project_dir"] = _resolve_safe_project_dir(
        project_key,
        opts.get("project_dir"),
        strict_output_root=strict_output_root,
    )
    job_id = self.jobs.submit_render_job(
        project_key=project_key,
        plan=plan,
        render_options=opts,
        auto_start_worker=auto_start_worker,
    )
    return {"job_id": job_id, "status": "queued"}

  def get_job(self, job_id: str) -> Optional[Dict[str, Any]]:
    return self.jobs.get_job(job_id)

  def cancel_job(self, job_id: str) -> Dict[str, Any]:
    self.jobs.cancel_job(job_id)
    return {"job_id": job_id, "cancel_requested": True}

  def list_jobs(self, project_key: Optional[str] = None, limit: int = 20) -> List[Dict[str, Any]]:
    return self.jobs.list_project_jobs(project_key=project_key, limit=limit)

  def list_templates(self, mode_key: Optional[str] = None) -> List[Dict[str, Any]]:
    return [t.to_dict() for t in StudioRepository().list_templates(mode_key=mode_key)]

  def list_themes(self) -> List[Dict[str, Any]]:
    return [t.to_dict() for t in StudioRepository().list_themes()]

  def list_characters(self) -> List[Dict[str, Any]]:
    return [c.to_dict() for c in StudioRepository().list_characters()]

  def list_packs(self) -> List[Dict[str, Any]]:
    return PackManager(store=self.store).list_packs()

  def install_pack(self, pack_id: str) -> Dict[str, Any]:
    path = PackManager(store=self.store).install_pack(pack_id)
    return {"pack_id": pack_id, "installed_path": path}

  def import_pack(
      self,
      source_path: str,
      pack_id: str,
      kind: str = "custom",
      license_name: str = "CC0 1.0",
      provider: str = "local",
      strip_top_dir: bool = False,
  ) -> Dict[str, Any]:
    safe_src = _validate_import_source_path(source_path)
    return PackManager(store=self.store).import_local_zip_or_dir(
        source_path=safe_src,
        pack_id=pack_id,
        kind=kind,
        license_name=license_name,
        provider=provider,
        strip_top_dir=strip_top_dir,
    )

  def _job_project_dir(self, job_id: str) -> str:
    job = self.get_job(job_id)
    if not job:
      raise KeyError(f"Job not found: {job_id}")
    res = job.get("result") or {}
    payload = job.get("payload") or {}
    opts = payload.get("render_options") or {}
    proj_dir = str(res.get("project_dir") or opts.get("project_dir") or "").strip()
    safe_dir = _resolve_safe_project_dir(job.get("project_key", "job"), proj_dir, strict_output_root=False)
    if not os.path.isdir(safe_dir):
      raise FileNotFoundError(f"Project output directory not ready for job: {job_id}")
    return safe_dir

  def list_job_artifacts(self, job_id: str) -> Dict[str, Any]:
    proj_dir = self._job_project_dir(job_id)
    items: List[Dict[str, Any]] = []
    for fname in sorted(os.listdir(proj_dir)):
      fp = os.path.join(proj_dir, fname)
      if os.path.isfile(fp) and fname.lower().endswith(_SAFE_ARTIFACT_EXTS):
        items.append({"filename": fname, "size_bytes": os.path.getsize(fp)})
    return {"job_id": job_id, "project_dir": proj_dir, "artifacts": items}

  def resolve_job_artifact_path(self, job_id: str, filename: str) -> str:
    proj_dir = self._job_project_dir(job_id)
    clean_name = os.path.basename(str(filename or "").strip())
    if not clean_name or clean_name != str(filename or "").strip() or ".." in clean_name:
      raise ValueError("Invalid artifact filename.")
    target = os.path.abspath(os.path.join(proj_dir, clean_name))
    if os.path.commonpath([proj_dir, target]) != proj_dir or not os.path.isfile(target):
      raise FileNotFoundError(f"Artifact not found: {clean_name}")
    return target

  def doctor(self) -> Dict[str, Any]:
    from engine.doctor import run_doctor_checks

    return run_doctor_checks(db_path=self.store.db_path)

  def metrics(self) -> Dict[str, Any]:
    """Return lightweight operational metrics (queue depths, active workers, cache footprint)."""
    all_jobs = self.store.list_jobs(limit=500)
    counts = {"queued": 0, "running": 0, "completed": 0, "failed": 0, "cancelled": 0}
    for j in all_jobs:
      st_s = str(j.get("status") or "")
      counts[st_s] = counts.get(st_s, 0) + 1
    active_workers = self.store.count_active_workers() if hasattr(self.store, "count_active_workers") else 0
    return {
        "jobs": counts,
        "active_workers": active_workers,
        "cache": compute_cache_stats(),
    }

  def search_assets(
      self,
      q: str,
      provider: str = "all",
      media_kind: str = "image",
      license_policy: Optional[str] = None,
      limit: int = 12,
  ) -> List[Dict[str, Any]]:
    hub = AssetHubService(store=self.store)
    pol = license_policy or get_default_license_policy()
    return [asdict(c) for c in hub.search(q, provider=provider, media_kind=media_kind, license_policy=pol, limit=limit)]


def create_app(db_path: str = DB_PATH):
  """Build FastAPI app with fail-closed auth, strict Pydantic inputs, rate limits, and path containment."""
  try:
    from fastapi import APIRouter, Depends, FastAPI, Header, HTTPException, Request
    from fastapi.responses import FileResponse
    from pydantic import BaseModel, Field
  except ImportError as err:
    raise ImportError("Install optional [api] dependencies: pip install fastapi uvicorn") from err

  svc = StudioService(db_path=db_path)
  rate_lock = threading.Lock()
  rate_hits: Dict[str, List[float]] = {}
  rate_rpm = max(10, int(os.environ.get("COURSE_API_RATE_LIMIT_RPM", "120")))

  def _require_api_auth(request: Request, authorization: Optional[str] = Header(default=None)):
    # Sliding-window per-client rate guard
    client_ip = (request.client.host if request.client else "unknown") or "unknown"
    now = time.monotonic()
    with rate_lock:
      hist = [ts for ts in rate_hits.get(client_ip, []) if (now - ts) < 60.0]
      if len(hist) >= rate_rpm:
        raise HTTPException(status_code=429, detail="Rate limit exceeded; retry shortly.")
      hist.append(now)
      rate_hits[client_ip] = hist

    expected = os.environ.get("COURSE_API_KEY", "").strip()
    if not expected:
      if os.environ.get("COURSE_API_ALLOW_INSECURE_LOCAL", "0").strip() == "1":
        return
      raise HTTPException(
          status_code=503,
          detail="API authentication is not configured. Set COURSE_API_KEY (or COURSE_API_ALLOW_INSECURE_LOCAL=1 for local dev).",
      )
    token = ""
    if authorization and authorization.lower().startswith("bearer "):
      token = authorization[7:].strip()
    if not token or not hmac.compare_digest(token, expected):
      raise HTTPException(status_code=401, detail="Unauthorized: invalid or missing Bearer token")

  class CreatePlanBody(BaseModel):
    source_text: str = Field(default="", max_length=500_000)
    user_idea: str = Field(default="", max_length=20_000)
    content_mode: str = Field(default="course", max_length=120)
    output_language: str = Field(default="English", max_length=120)
    target_videos: int = Field(default=3, ge=1, le=20)
    title: str = Field(default="API_Playlist", max_length=160)
    planner_name: str = Field(default="rule", max_length=32)
    min_duration_sec: Optional[int] = Field(default=None, ge=10, le=3600)
    max_duration_sec: Optional[int] = Field(default=None, ge=15, le=3600)
    single_video: bool = False
    llm_model: Optional[str] = Field(default=None, max_length=120)
    llm_base_url: Optional[str] = Field(default=None, max_length=260)

  class SubmitJobBody(BaseModel):
    project_key: str = Field(..., min_length=1, max_length=80)
    plan: Dict[str, Any]
    render_options: Optional[Dict[str, Any]] = None
    auto_start_worker: bool = True
    force_new: bool = False

  class ImportPackBody(BaseModel):
    source_path: str = Field(..., min_length=1, max_length=512)
    pack_id: str = Field(default="custom_pack", min_length=1, max_length=80)
    kind: str = Field(default="custom", max_length=40)
    license_name: str = Field(default="CC0 1.0", max_length=60)
    provider: str = Field(default="local", max_length=40)
    strip_top_dir: bool = False

  app = FastAPI(title="Automated Video Production Engine API", version="0.2.0")

  @app.get("/health")
  def health():
    return svc.health()

  protected = APIRouter(dependencies=[Depends(_require_api_auth)])

  @protected.get("/doctor")
  def doctor():
    return svc.doctor()

  @protected.get("/metrics")
  def metrics():
    return svc.metrics()

  @protected.post("/plans")
  def create_plan(body: CreatePlanBody):
    try:
      return svc.create_plan(**body.model_dump())
    except Exception as err:
      raise HTTPException(status_code=400, detail=str(err)) from err

  @protected.post("/jobs")
  def submit_job(body: SubmitJobBody):
    try:
      return svc.submit_job(
          project_key=body.project_key,
          plan=body.plan,
          render_options=body.render_options,
          auto_start_worker=body.auto_start_worker,
          strict_output_root=True,
          force_new=body.force_new,
      )
    except PermissionError as err:
      raise HTTPException(status_code=403, detail=str(err)) from err
    except FileExistsError as err:
      raise HTTPException(status_code=409, detail=str(err)) from err
    except Exception as err:
      raise HTTPException(status_code=400, detail=str(err)) from err

  @protected.get("/jobs/{job_id}")
  def get_job(job_id: str):
    job = svc.get_job(job_id)
    if not job:
      raise HTTPException(status_code=404, detail="Job not found")
    return job

  @protected.post("/jobs/{job_id}/cancel")
  def cancel_job(job_id: str):
    return svc.cancel_job(job_id)

  @protected.get("/jobs/{job_id}/artifacts")
  def job_artifacts(job_id: str):
    try:
      return svc.list_job_artifacts(job_id)
    except KeyError as err:
      raise HTTPException(status_code=404, detail=str(err)) from err
    except PermissionError as err:
      raise HTTPException(status_code=403, detail=str(err)) from err
    except FileNotFoundError as err:
      raise HTTPException(status_code=409, detail=str(err)) from err

  @protected.get("/jobs/{job_id}/download/{filename}")
  def job_download(job_id: str, filename: str):
    try:
      path = svc.resolve_job_artifact_path(job_id, filename)
      return FileResponse(path, filename=os.path.basename(path))
    except (KeyError, FileNotFoundError) as err:
      raise HTTPException(status_code=404, detail=str(err)) from err
    except PermissionError as err:
      raise HTTPException(status_code=403, detail=str(err)) from err
    except ValueError as err:
      raise HTTPException(status_code=400, detail=str(err)) from err

  @protected.get("/repo/templates")
  def repo_templates(mode_key: Optional[str] = None):
    return svc.list_templates(mode_key=mode_key)

  @protected.get("/repo/themes")
  def repo_themes():
    return svc.list_themes()

  @protected.get("/repo/characters")
  def repo_characters():
    return svc.list_characters()

  @protected.get("/repo/packs")
  def repo_packs():
    return svc.list_packs()

  @protected.post("/repo/packs/{pack_id}/install")
  def repo_install_pack(pack_id: str):
    try:
      return svc.install_pack(pack_id)
    except Exception as err:
      raise HTTPException(status_code=400, detail=str(err)) from err

  @protected.get("/repo/search")
  def repo_search(
      q: str = "",
      provider: str = "all",
      media_kind: str = "image",
      license_policy: Optional[str] = None,
      limit: int = 12,
  ):
    safe_limit = max(1, min(100, int(limit)))
    return svc.search_assets(
        q=q, provider=provider, media_kind=media_kind, license_policy=license_policy, limit=safe_limit
    )

  @protected.post("/repo/import-pack")
  def repo_import_pack(body: ImportPackBody):
    try:
      return svc.import_pack(
          source_path=body.source_path,
          pack_id=body.pack_id,
          kind=body.kind,
          license_name=body.license_name,
          provider=body.provider,
          strip_top_dir=body.strip_top_dir,
      )
    except PermissionError as err:
      raise HTTPException(status_code=403, detail=str(err)) from err
    except Exception as err:
      raise HTTPException(status_code=400, detail=str(err)) from err

  app.include_router(protected)
  return app
