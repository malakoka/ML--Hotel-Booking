from fastapi import APIRouter, HTTPException

from . import service

router = APIRouter()


@router.get("/columns")
def columns():
    return service.columns()


@router.get("/column/{name}")
def column(name: str):
    result = service.column(name)
    if result is None:
        raise HTTPException(status_code=404, detail=f"Unknown column: {name}")
    return result
