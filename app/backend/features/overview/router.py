from fastapi import APIRouter

from ...core.artifacts import artifact_status
from . import service

router = APIRouter()


@router.get("/dataset")
def dataset():
    return service.dataset_summary()


@router.get("/artifacts")
def artifacts():
    return artifact_status()


@router.get("/selected")
def selected():
    return service.selected_models()
