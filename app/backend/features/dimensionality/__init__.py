from ...core.registry import Feature
from .router import router

feature = Feature(
    id="dimensionality",
    title="PCA and LDA",
    icon="Layers",
    group="Analyze",
    order=55,
    accent="sky",
    description="Variance, projections and original vs reduced features",
    router=router,
)
