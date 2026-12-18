import type { FeatureModule } from "../../core/types";

export default { id: "leakage", page: () => import("./LeakagePage") } satisfies FeatureModule;
