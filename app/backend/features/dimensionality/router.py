from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse

from . import service

router = APIRouter()


@router.get("/summary")
def summary():
    return service.summary()


@router.get("/figure/{name}")
def figure(name: str):
    path = service.figure_path(name)
    if path is None:
        raise HTTPException(status_code=404, detail="Unknown figure")
    return FileResponse(path, media_type="image/png")
