from ...core.registry import Feature
from .router import router

feature = Feature(
    id="lab",
    title="Model Lab",
    icon="FlaskConical",
    group="System",
    order=90,
    accent="sky",
    description="Train models and check local artifacts",
    router=router,
)
