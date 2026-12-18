from ...core.registry import Feature
from .router import router
from .service import reset

feature = Feature(
    id="cancellation",
    title="Cancellation Predictor",
    icon="CalendarX2",
    group="Predict",
    order=30,
    accent="rose",
    description="Estimate whether a booking will be canceled",
    router=router,
    reset=reset,
)
