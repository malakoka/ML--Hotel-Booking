from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from ...core import booking
from . import service

router = APIRouter()


class PredictRequest(BaseModel):
    booking: dict
    model: str | None = None


@router.get("/schema")
def schema():
    return booking.schema()


@router.get("/models")
def models():
    return service.models()


@router.get("/model")
def model(id: str | None = None):
    try:
        return service.model_info(id)
    except ValueError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error


@router.post("/predict")
def predict(request: PredictRequest):
    try:
        clean = booking.validate(request.booking)
        return service.predict(clean, request.model)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
