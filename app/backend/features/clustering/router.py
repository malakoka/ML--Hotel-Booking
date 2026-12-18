from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

from ...core import booking
from . import service

router = APIRouter()


class SegmentRequest(BaseModel):
    booking: dict


@router.get("/summary")
def summary():
    return service.summary()


@router.get("/scatter")
def scatter():
    return service.scatter()


@router.get("/k-selection")
def k_selection():
    return service.k_selection()


@router.get("/figures")
def figures():
    return service.figures()


@router.get("/figure/{name}")
def figure(name: str):
    path = service.figure_path(name)
    if path is None:
        raise HTTPException(status_code=404, detail="Unknown figure")
    return FileResponse(path, media_type="image/png")


@router.get("/schema")
def schema():
    return booking.schema()


@router.post("/segment")
def segment(request: SegmentRequest):
    try:
        clean = booking.validate(request.booking)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    return service.segment(clean)
