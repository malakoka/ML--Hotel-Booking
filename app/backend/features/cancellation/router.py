from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from ...core import booking
from . import service

router = APIRouter()


class PredictRequest(BaseModel):
    booking: dict


@router.get("/schema")
def schema():
    return booking.schema()


@router.get("/model")
def model():
    return service.model_info()


@router.post("/predict")
def predict(request: PredictRequest):
    try:
        clean = booking.validate(request.booking)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    return service.predict(clean)
