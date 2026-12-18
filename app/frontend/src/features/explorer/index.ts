import type { FeatureModule } from "../../core/types";

export default { id: "explorer", page: () => import("./ExplorerPage") } satisfies FeatureModule;
