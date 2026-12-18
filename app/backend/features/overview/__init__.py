from ...core.registry import Feature
from .router import router

feature = Feature(
    id="overview",
    title="Overview",
    icon="LayoutDashboard",
    group="Explore",
    order=10,
    accent="violet",
    description="Dataset facts and artifact health",
    router=router,
)
