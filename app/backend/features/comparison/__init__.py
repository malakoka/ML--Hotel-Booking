from ...core.registry import Feature
from .router import router

feature = Feature(
    id="comparison",
    title="Model Comparison",
    icon="ChartNoAxesCombined",
    group="Analyze",
    order=40,
    accent="amber",
    description="Baseline versus tuned results for every task",
    router=router,
)
