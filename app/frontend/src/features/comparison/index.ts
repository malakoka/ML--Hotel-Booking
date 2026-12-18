import type { FeatureModule } from "../../core/types";

export default { id: "comparison", page: () => import("./ComparisonPage") } satisfies FeatureModule;
