import type { FeatureModule } from "../../core/types";

export default { id: "dimensionality", page: () => import("./DimensionalityPage") } satisfies FeatureModule;
