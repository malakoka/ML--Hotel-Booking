import type { FeatureModule } from "../../core/types";

export default { id: "clustering", page: () => import("./ClusteringPage") } satisfies FeatureModule;
