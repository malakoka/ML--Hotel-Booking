from ...core.registry import Feature
from .router import router

feature = Feature(
    id="explorer",
    title="Data Explorer",
    icon="ChartColumnBig",
    group="Explore",
    order=15,
    accent="violet",
    description="Distributions, cancellation and ADR by column",
    router=router,
)
