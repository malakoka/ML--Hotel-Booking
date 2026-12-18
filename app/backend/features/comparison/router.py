from fastapi import APIRouter, HTTPException

from . import sources

router = APIRouter()


@router.get("/tasks")
def tasks():
    return [{"id": key, "title": title} for key, (title, _) in sources.TASKS.items()]


@router.get("/{task}")
def comparison(task: str):
    if task not in sources.TASKS:
        raise HTTPException(status_code=404, detail=f"Unknown task: {task}")
    return sources.TASKS[task][1]()
