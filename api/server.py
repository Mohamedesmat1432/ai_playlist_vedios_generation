"""Headless StudioService and optional FastAPI REST wrapper over the production engine."""

import os
from typing import Any, Dict, List, Optional

from config import DB_PATH, OUTPUT_BASE_DIR
from db.store import StudioStore
from engine.jobs import JobManager
from planning import PlanRequest, RuleBasedPlanner
from schemas.plan import resolve_content_mode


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
  ) -> Dict[str, Any]:
    c_mode, _ = resolve_content_mode(content_mode)
    req = PlanRequest(
        source_text=source_text,
        user_idea=user_idea,
        content_mode=c_mode,
        output_language=output_language,
        target_videos=target_videos,
        title=title,
    )
    if planner_name == "groq":
      api_key = os.environ.get("GROQ_API_KEY", "").strip()
      if not api_key:
        raise ValueError("GROQ_API_KEY is required for planner='groq'.")
      from llm.director import DEFAULT_GROQ_MODELS, GroqDirectorPlanner
      planner = GroqDirectorPlanner(api_key=api_key, model_name=DEFAULT_GROQ_MODELS[0])
    else:
      planner = RuleBasedPlanner()
    return planner.plan(req)

  def submit_job(
      self,
      project_key: str,
      plan: Dict[str, Any],
      render_options: Optional[Dict[str, Any]] = None,
      auto_start_worker: bool = True,
  ) -> Dict[str, Any]:
    opts = dict(render_options or {})
    opts.setdefault("project_dir", os.path.join(OUTPUT_BASE_DIR, project_key))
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


def create_app(db_path: str = DB_PATH):
  """Build FastAPI app if fastapi is installed; raises ImportError with install hint otherwise."""
  try:
    from fastapi import FastAPI, HTTPException
  except ImportError as err:
    raise ImportError("Install optional [api] dependencies: pip install fastapi uvicorn") from err

  svc = StudioService(db_path=db_path)
  app = FastAPI(title="Automated Video Production Engine API", version="0.2.0")

  @app.get("/health")
  def health():
    return svc.health()

  @app.post("/plans")
  def create_plan(body: Dict[str, Any]):
    try:
      return svc.create_plan(**body)
    except Exception as err:
      raise HTTPException(status_code=400, detail=str(err)) from err

  @app.post("/jobs")
  def submit_job(body: Dict[str, Any]):
    try:
      return svc.submit_job(
          project_key=body["project_key"],
          plan=body["plan"],
          render_options=body.get("render_options"),
          auto_start_worker=bool(body.get("auto_start_worker", True)),
      )
    except Exception as err:
      raise HTTPException(status_code=400, detail=str(err)) from err

  @app.get("/jobs/{job_id}")
  def get_job(job_id: str):
    job = svc.get_job(job_id)
    if not job:
      raise HTTPException(status_code=404, detail="Job not found")
    return job

  @app.post("/jobs/{job_id}/cancel")
  def cancel_job(job_id: str):
    return svc.cancel_job(job_id)

  return app
