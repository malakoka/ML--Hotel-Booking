from fastapi import APIRouter

from . import service

router = APIRouter()


@router.get("/audit")
def audit():
    return service.audit()
