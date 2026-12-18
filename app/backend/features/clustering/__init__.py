from ...core.registry import Feature
from .router import router
from .service import reset

feature = Feature(
    id="clustering",
    title="Clustering Studio",
    icon="Orbit",
    group="Analyze",
    order=50,
    accent="emerald",
    description="Booking segments, profiles and a segment finder",
    router=router,
    reset=reset,
)
