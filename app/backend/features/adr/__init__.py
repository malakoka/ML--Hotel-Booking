from ...core.registry import Feature
from .router import router
from .service import reset

feature = Feature(
    id="adr",
    title="ADR Predictor",
    icon="Banknote",
    group="Predict",
    order=20,
    accent="cyan",
    description="Estimate the average daily rate of a booking",
    router=router,
    reset=reset,
)
