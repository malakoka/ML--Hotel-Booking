from ...core.registry import Feature
from .router import router

feature = Feature(
    id="leakage",
    title="Leakage Audit",
    icon="ShieldCheck",
    group="Analyze",
    order=60,
    accent="rose",
    description="Which columns each task may use, and why",
    router=router,
)
