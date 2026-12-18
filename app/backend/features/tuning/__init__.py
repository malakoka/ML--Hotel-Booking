from ...core.registry import Feature
from .router import router

feature = Feature(
    id="tuning",
    title="Hyperparameter Tuning",
    icon="SlidersHorizontal",
    group="Analyze",
    order=45,
    accent="amber",
    description="Search spaces, trials and best configurations",
    router=router,
)
