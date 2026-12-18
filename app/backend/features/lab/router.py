from fastapi import APIRouter, HTTPException, Request

from ...core import jobs
from ...core.artifacts import artifact_status
from ...core.config import load_config

router = APIRouter()


def _reload_hook(request: Request, job_id: str):
    targets = {s["id"]: s.get("reloads", []) for s in load_config().get("jobs", [])}.get(job_id, [])

    def reload():
        for item in request.app.state.features:
            if item.id in targets and item.reset:
                item.reset()

    return reload


@router.get("/jobs")
def list_jobs():
    return jobs.list_jobs()


@router.get("/jobs/{job_id}")
def job(job_id: str):
    result = jobs.get_job(job_id)
    if result is None:
        raise HTTPException(status_code=404, detail="Unknown job")
    return result


@router.post("/jobs/{job_id}/run", status_code=202)
def run(job_id: str, request: Request):
    result = jobs.start_job(job_id, on_success=_reload_hook(request, job_id))
    if result is None:
        raise HTTPException(status_code=404, detail="Unknown job")
    return result


@router.get("/artifacts")
def artifacts():
    return artifact_status()
